"""Melody and harmony similarity between the query (a hum or a YouTube video) and a found song,
for the similarity map.

BMAT gives the found songs' titles but not their audio, so each one is looked up on YouTube.

- Melody: `melody.match_melody` (vocals pitch contour, key and tempo invariant), 0-100.
- Harmony: chroma (how much of each of the 12 pitch classes sounds, twice a second), aligned with
  subsequence DTW once per key rotation, so key and tempo don't matter either. Like the melody
  score, the cost is compared with a null baseline (the query reversed in time and with its pitch
  classes scrambled: same "sound", no harmonic progression).
"""
from dataclasses import asdict
from pathlib import Path

import librosa
import numpy as np

from . import melody, scoring, spectrogram, youtube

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


def rating(mel: melody.MelodyMatch, notes: melody.NoteRating) -> dict:
    """Hum score 0-100: half "is it the right melody" (contour similarity), half "is it in tune"
    (share of sung note time within 50 cents of the song's note, in the singer's key)."""
    return {"score": round((mel.score + notes.pitch_accuracy) / 2, 1),
            "melody": mel.score, "pitch_accuracy": notes.pitch_accuracy,
            "song_start": mel.song_start, "song_end": mel.song_end,
            "notes": [asdict(n) for n in notes.notes]}


SPECTROGRAM_MARGIN_S = 1.0  # song context shown before and after the matched passage


def spectrograms(query: dict, song: Path, rating: dict) -> dict:
    """Spectrogram of the query (whole recording, or the recognized passage of a video) and of
    the song's separated vocals around the passage the query matched."""
    if query["kind"] == "file":
        hum = spectrogram.cqt_image(Path(query["path"]))
    else:
        hum = spectrogram.cqt_image(youtube.download_audio(query["video_id"]),
                                    query["start"], query["end"])
    vocals = song.with_suffix(".vocals.wav")  # written by Demucs for the melody contour
    start = max(0.0, rating["song_start"] - SPECTROGRAM_MARGIN_S)
    song_img = spectrogram.cqt_image(vocals if vocals.exists() else song,
                                     start, rating["song_end"] + SPECTROGRAM_MARGIN_S)
    song_img["vocals"] = vocals.exists()
    return {"hum": hum, "song": song_img}


def compare(query: dict, title: str, artist: str, with_spectrograms: bool = False) -> dict:
    """Find `title` by `artist` on YouTube and score its melody and harmony against the query.

    With `with_spectrograms` (the most similar song), also the two spectrograms to draw the
    note feedback on.
    """
    q = query_features(query)
    video = youtube.search(title, artist)
    song = youtube.download_audio(video["id"])
    out = {"video_id": video["id"], "video_title": video["title"], "melody": None, "harmony": None,
           "rating": None, "spectrograms": None, "errors": []}
    try:
        song_contour = scoring._song_contour(song)
        mel = melody.match_melody(q["melody"], song_contour)
        out["melody"] = mel.score
        out["rating"] = rating(mel, melody.rate_notes(q["melody"], song_contour, mel.transposition))
    except ValueError as e:
        out["errors"].append(f"melody: {e}")
    try:
        out["harmony"] = harmony_similarity(q["chroma"], chroma(song))
    except ValueError as e:
        out["errors"].append(f"harmony: {e}")
    if with_spectrograms and out["rating"]:
        try:
            out["spectrograms"] = spectrograms(query, song, out["rating"])
        except Exception as e:  # a picture is optional: never lose the scores over it
            out["errors"].append(f"spectrograms: {e}")
    return out
