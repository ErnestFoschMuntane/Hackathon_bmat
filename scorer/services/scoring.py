"""Score how well a hummed recording ("tarareo") reproduces a YouTube song."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import librosa
import numpy as np
from django.conf import settings

from . import bmat, melody, youtube

MAX_SONG_S = 8 * 60
WINDOW_S = 60  # BMAT analyzes 60 s per call
MELODY_WEIGHT = 0.7


def _song_contour(song: Path) -> tuple[np.ndarray, np.ndarray]:
    """Melody contour of the song's vocals, cached next to the audio (Demucs + pYIN are slow)."""
    cache = song.with_suffix(".contour.npz")
    if cache.exists():
        c = np.load(cache)
        return c["values"], c["times"]
    vocals = song.with_suffix(".vocals.wav")
    if not vocals.exists():
        melody.isolate_vocals(song, vocals, max_duration=MAX_SONG_S)
    values, times = melody.contour(*melody.pitch_track(vocals, fmin=80, fmax=1000))
    np.savez(cache, values=values, times=times)
    return values, times


def _hum_contour(hum: Path) -> tuple[np.ndarray, np.ndarray]:
    return melody.contour(*melody.pitch_track(hum, fmin=65, fmax=1000))


def _work(match_result: dict) -> dict | None:
    """Work + top recording of the strongest match, or None."""
    if not match_result["matches"]:
        return None
    m = max(match_result["matches"], key=lambda m: m["confidence"])
    work, top = m["work"] or {}, m["top_recording"] or {}
    return {"iswc": work.get("iswc"), "writers": work.get("writers"),
            "title": top.get("title") or m["closest_recording"]["title"],
            "artist": top.get("artist") or m["closest_recording"]["artist"],
            "confidence": m["confidence"]}


def _same_work(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    if a["iswc"] and b["iswc"]:
        return a["iswc"] == b["iswc"]
    return (a["title"] or "").lower() == (b["title"] or "").lower()


def _embedding_similarity(hum_emb: dict, song_embs: list[dict]) -> float | None:
    """Mean over hum vectors of the best cosine similarity against any song vector."""
    h = np.array([e["v"] for e in hum_emb["embeddings"]])
    s = np.array([e["v"] for se in song_embs for e in se["embeddings"]])
    if not len(h) or not len(s):
        return None
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    return float((h @ s.T).max(axis=1).mean())


def _result(future):
    """(result, None) or (None, error message): each BMAT signal is optional."""
    try:
        return future.result(), None
    except Exception as e:
        return None, str(e)


def _bmat_signals(hum: Path, song: Path, song_start: float) -> dict:
    """Ask BMAT whether the hum is recognized as the song and how close their embeddings are."""
    duration = librosa.get_duration(path=song)
    windows = range(0, int(min(duration, MAX_SONG_S)), WINDOW_S)
    # identify the song on the passage the hum aligned with
    song_match_start = max(0.0, min(song_start, duration - WINDOW_S))
    with ThreadPoolExecutor(max_workers=4) as pool:
        hum_match = pool.submit(bmat.match, hum)
        song_match = pool.submit(bmat.match, song, start=song_match_start)
        hum_emb = pool.submit(bmat.embeddings, hum)
        song_embs = [pool.submit(bmat.embeddings, song, start=w) for w in windows]
        (hum_res, e1), (song_res, e2) = _result(hum_match), _result(song_match)
        embs = [_result(f) for f in [hum_emb, *song_embs]]
    errors = [e for e in (e1, e2, *(e for _, e in embs)) if e]
    emb_error = next((e for _, e in embs if e), None)
    hum_work = _work(hum_res) if hum_res else None
    song_work = _work(song_res) if song_res else None
    similarity = None if emb_error else _embedding_similarity(embs[0][0], [r for r, _ in embs[1:]])
    return {"song_work": song_work, "hum_work": hum_work,
            "recognized": _same_work(hum_work, song_work),
            "embedding_similarity": similarity,
            "errors": sorted(set(errors))}


def _bmat_score(signals: dict) -> float | None:
    """100 if BMAT recognizes the hum as the song, else embedding similarity if available.

    Humming is rarely recognized, so "not recognized" alone doesn't count against the hum.
    """
    if signals["recognized"]:
        return 100.0
    sim = signals["embedding_similarity"]
    return None if sim is None else round(100 * float(np.clip(sim, 0, 1)), 1)


def score(youtube_url: str, hum_path: str) -> dict:
    hum = Path(hum_path).expanduser()
    if not hum.is_file():
        raise FileNotFoundError(f"Recording not found: {hum}")
    song = youtube.download_audio(youtube_url)
    mel = melody.match_melody(_hum_contour(hum), _song_contour(song))

    signals = _bmat_signals(hum, song, mel.song_start)
    bmat_score = _bmat_score(signals)
    total = mel.score if bmat_score is None else (
        MELODY_WEIGHT * mel.score + (1 - MELODY_WEIGHT) * bmat_score)
    return {"score": round(total, 1), "melody": asdict(mel), "bmat": signals,
            "bmat_score": bmat_score,
            "video_id": youtube.video_id(youtube_url), "hum_path": str(hum),
            "song_path": str(song.relative_to(settings.BASE_DIR))}
