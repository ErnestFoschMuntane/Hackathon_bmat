"""Melody and harmony similarity between the query (a hum or a YouTube video) and a found song,
for the similarity map.

BMAT gives the found songs' titles but not their audio, so each one is looked up on YouTube.

- Melody: `melody.match_melody` (vocals pitch contour, key and tempo invariant), 0-100.
- Harmony: chroma (how much of each of the 12 pitch classes sounds, twice a second), aligned with
  subsequence DTW once per key rotation, so key and tempo don't matter either. Like the melody
  score, the cost is compared with a null baseline (the query reversed in time and with its pitch
  classes scrambled: same "sound", no harmonic progression).
"""
from pathlib import Path

import librosa
import numpy as np

from . import melody, scoring, youtube

CHROMA_SR = 22050
CHROMA_HOP = 512
CHROMA_RATE = 2  # chroma frames per second
# Removing this share of the baseline's cost scores 100. Calibrated on a "Yesterday" cover
# (40 s): other versions of Yesterday 0.47, a bossa nova re-harmonization 0.13, unrelated songs
# 0.00-0.24. A hum has no chords: 0.25 against its own song, 0.04-0.07 against others.
HARMONY_GOOD_GAIN = 0.45
STEPS = np.array([[1, 1], [1, 2], [2, 1]])
# fixed scrambles of the 12 pitch classes for the null baseline (not rotations: those are free)
_SCRAMBLES = [np.random.default_rng(seed).permutation(12) for seed in (1, 2)]


def chroma(audio: Path, start: float = 0, end: float | None = None) -> np.ndarray:
    """(12, T) unit-norm chroma at CHROMA_RATE Hz of `audio` between `start` and `end` seconds.

    The whole file's chroma is cached next to it as .chroma.npy.
    """
    cache = audio.with_suffix(".chroma.npy")
    if cache.exists():
        c = np.load(cache)
    else:
        y, _ = librosa.load(audio, sr=CHROMA_SR, mono=True, duration=scoring.MAX_SONG_S)
        c = librosa.feature.chroma_cqt(y=y, sr=CHROMA_SR, hop_length=CHROMA_HOP)
        block = round(CHROMA_SR / CHROMA_HOP / CHROMA_RATE)
        n = c.shape[1] // block
        c = c[:, :n * block].reshape(12, n, block).mean(axis=2)
        c = c / np.maximum(np.linalg.norm(c, axis=0, keepdims=True), 1e-6)
        np.save(cache, c)
    i0 = int(start * CHROMA_RATE)
    i1 = None if end is None else int(end * CHROMA_RATE)
    return c[:, i0:i1]


def _harmony_cost(q: np.ndarray, r: np.ndarray) -> float:
    """Mean cosine distance of `q` aligned inside `r`, at the best key rotation."""
    best = np.inf
    for k in range(12):
        C = 1 - np.roll(q, k, axis=0).T @ r
        D, wp = librosa.sequence.dtw(C=C, subseq=True, step_sizes_sigma=STEPS)
        best = min(best, float(D[-1, wp[0, 1]] / q.shape[1]))
    return best


def harmony_similarity(q: np.ndarray, r: np.ndarray) -> float:
    """0-100: how well the query's pitch-class progression follows some passage of `r`."""
    if q.shape[1] < 5 * CHROMA_RATE or r.shape[1] < q.shape[1] // 2:
        raise ValueError("Too little audio to compare harmony")
    cost = _harmony_cost(q, r)
    null = float(np.mean([_harmony_cost(q[:, ::-1], r),
                          *(_harmony_cost(q[p], r) for p in _SCRAMBLES)]))
    gain = (null - cost) / null if null > 0 else 1.0
    return round(100 * float(np.clip(gain / HARMONY_GOOD_GAIN, 0, 1)), 1)


def _cached_hum_contour(hum: Path) -> tuple[np.ndarray, np.ndarray]:
    cache = hum.with_suffix(".contour.npz")
    if cache.exists():
        c = np.load(cache)
        return c["values"], c["times"]
    values, times = scoring._hum_contour(hum)
    np.savez(cache, values=values, times=times)
    return values, times


def query_features(query: dict) -> dict:
    """Melody contour and chroma of the query.

    `query` is {"kind": "file", "path": ...} or {"kind": "youtube", "video_id": ..., "start", "end"}:
    for a video only the passage BMAT recognized is used (like a hum, a fragment of the song).
    """
    if query["kind"] == "file":
        path = Path(query["path"])
        return {"melody": _cached_hum_contour(path), "chroma": chroma(path)}
    song = youtube.download_audio(query["video_id"])
    start, end = query["start"], query["end"]
    values, times = scoring._song_contour(song)
    keep = (times >= start) & (times < end)
    return {"melody": (values[keep], times[keep]), "chroma": chroma(song, start, end)}


def compare(query: dict, title: str, artist: str) -> dict:
    """Find `title` by `artist` on YouTube and score its melody and harmony against the query."""
    q = query_features(query)
    video = youtube.search(title, artist)
    song = youtube.download_audio(video["id"])
    out = {"video_id": video["id"], "video_title": video["title"], "melody": None, "harmony": None,
           "errors": []}
    try:
        out["melody"] = melody.match_melody(q["melody"], scoring._song_contour(song)).score
    except ValueError as e:
        out["errors"].append(f"melody: {e}")
    try:
        out["harmony"] = harmony_similarity(q["chroma"], chroma(song))
    except ValueError as e:
        out["errors"].append(f"harmony: {e}")
    return out
