"""Find the songs a hummed recording sounds like, with the BMAT Music API.

BMAT has no "search by melody" endpoint: `/v1/match` identifies the work in the audio and lists
every indexed recording that matched it (covers, live and alternative versions). We rank all
those recordings by the matcher's confidence and turn it into a 0-100 similarity.
"""
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import bmat, youtube

SR = 22050
WINDOW_S = 60     # BMAT analyzes 60 s per call
MIN_WINDOW_S = 30  # hendu needs ~30 s; a shorter tail window isn't worth a call
MAX_WINDOWS = 3
TOP_N = 5
PRESETS = ("hendu", "attune")  # hendu recognizes the work (covers, hums); attune as a fallback
# Confidence of a clear match per preset (llms.txt: hendu ~60-180, attune ~5-8) -> similarity 100
STRONG_CONFIDENCE = {"hendu": 150.0, "attune": 8.0}


def _decode(path: Path) -> np.ndarray:
    """Mono float samples at SR of any audio format ffmpeg reads."""
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                           "-f", "f32le", "-"], capture_output=True, timeout=120)
    if proc.returncode:
        raise ValueError(f"Could not read the recording: {proc.stderr.decode(errors='replace')[-300:]}")
    y = np.frombuffer(proc.stdout, np.float32)
    if not len(y):
        raise ValueError("The recording has no audio")
    return y


def window_starts(seconds: float) -> list[int]:
    """Start of each 60 s window to analyze: the first always, later ones only if long enough."""
    return [s for s in range(0, math.ceil(seconds), WINDOW_S)
            if s == 0 or seconds - s >= MIN_WINDOW_S][:MAX_WINDOWS]


def prepare(path: Path, out: Path) -> dict:
    """Write the recording as a wav ready for BMAT: hums shorter than 60 s are repeated to fill
    the window (the matcher rarely recognizes a short hum, but does once it is looped)."""
    y = _decode(path)
    seconds = len(y) / SR
    looped = seconds < WINDOW_S
    if looped:
        y = np.tile(y, math.ceil(WINDOW_S * SR / len(y)))[:WINDOW_S * SR]
    y = y[:MAX_WINDOWS * WINDOW_S * SR]
    sf.write(out, y, SR, subtype="PCM_16")
    return {"seconds": seconds, "looped": looped, "starts": window_starts(len(y) / SR)}


def _norm(s: str | None) -> str:
    return " ".join((s or "").lower().split())


def similarity(confidence: float, preset: str) -> float:
    return round(100 * min(1.0, confidence / STRONG_CONFIDENCE[preset]), 1)


def rank(results: list[dict], preset: str, n: int = TOP_N) -> list[dict]:
    """Top `n` distinct recordings across `/v1/match` results, most similar first."""
    best: dict[tuple, dict] = {}
    for res in results:
        for m in res["matches"]:
            work, top, closest = m["work"] or {}, m["top_recording"] or {}, m["closest_recording"]
            song = {"title": top.get("title") or closest["title"],
                    "artist": top.get("artist") or closest["artist"],
                    "iswc": work.get("iswc"), "writers": work.get("writers") or []}
            recordings = [{"title": closest["title"], "artist": closest["artist"],
                           "confidence": m["confidence"]}, *(m.get("other_matches") or [])]
            for r in recordings:
                key = (_norm(r["title"]), _norm(r["artist"]))
                if key in best and best[key]["confidence"] >= r["confidence"]:
                    continue
                best[key] = {"title": r["title"], "artist": r["artist"],
                             "confidence": r["confidence"],
                             "similarity": similarity(r["confidence"], preset),
                             "song": song, "heard_at": (m["start"], m["end"])}
    return sorted(best.values(), key=lambda r: -r["confidence"])[:n]


def _search(call, starts: list[int], n: int, known: dict | None = None) -> tuple[list[dict], str]:
    """Match every window with each preset in turn until one finds something.

    `call(preset, start)` runs one `/v1/match`; `known` holds results already fetched,
    keyed by (preset, start).
    """
    known = known or {}
    for preset in PRESETS:
        with ThreadPoolExecutor(max_workers=len(starts)) as pool:
            results = list(pool.map(lambda s: known.get((preset, s)) or call(preset, s), starts))
        songs = rank(results, preset, n)
        if songs:
            return songs, preset
    return [], preset


def find_songs(recording: str | Path, n: int = TOP_N) -> dict:
    """The `n` recordings in BMAT's index most similar to a hummed / sung recording."""
    recording = Path(recording).expanduser()
    if not recording.is_file():
        raise FileNotFoundError(f"Recording not found: {recording}")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "hum.wav"
        info = prepare(recording, wav)
        songs, preset = _search(lambda p, s: bmat.match(wav, p, start=s, other_matches=True),
                                info["starts"], n)
    return {"source": "file", "songs": songs, "preset": preset,
            "hum_seconds": round(info["seconds"], 1), "looped": info["looped"],
            "windows": len(info["starts"])}


def find_songs_youtube(url: str, n: int = TOP_N) -> dict:
    """The `n` recordings most similar to a YouTube video (e.g. a cover). BMAT reads the video
    itself, so nothing is downloaded here; the first call tells us how long it is."""
    vid = youtube.video_id(url)
    call = lambda p, s: bmat.match_youtube(vid, p, start=s, other_matches=True)  # noqa: E731
    first = call(PRESETS[0], 0)
    duration = first["audio"].get("duration") or WINDOW_S
    starts = window_starts(duration)
    songs, preset = _search(call, starts, n, known={(PRESETS[0], 0): first})
    return {"source": "youtube", "video_id": vid, "songs": songs, "preset": preset,
            "hum_seconds": round(duration, 1), "looped": False, "windows": len(starts)}
