"""Melody extraction and key-invariant melody matching.

Each melody is reduced to a pitch contour (semitones, 10 values per second of
singing, silences dropped). The hum is usually a fragment of the song, sung in
another key and tempo, so it is aligned inside the song's contour with subsequence
DTW, once per transposition (pitch-class distance, so octaves don't matter either).
The best transposition is the key offset between hum and song; what's left is how
well the hum follows the song's relative pitch movements.

Comparing note intervals was tried first, but note segmentation of real singing
(glides, vibrato, split notes) was too unstable for it.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

SR = 16000
HOP = 256  # 16 ms
FRAME = 1024


def isolate_vocals(audio: Path, out: Path, max_duration: float | None = None) -> Path:
    """Write the vocal stem of `audio` (Demucs htdemucs) to `out` as 16 kHz mono wav."""
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    y, _ = librosa.load(audio, sr=model.samplerate, mono=False, duration=max_duration)
    y = np.atleast_2d(y)
    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    wav = torch.from_numpy(y).float()
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / ref.std()
    # MPS (Apple GPU) aborts the whole process on some macOS/torch combinations
    # (MPSNDArray arrayViewWithShape on macOS 14), so it is opt-in: HUM_DEVICE=mps
    device = os.environ.get("HUM_DEVICE", "cpu")
    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device, split=True, overlap=0.1)[0]
    vocals = sources[model.sources.index("vocals")].mean(0).numpy()
    sf.write(out, librosa.resample(vocals, orig_sr=model.samplerate, target_sr=SR), SR)
    return out


def pitch_track(audio: Path, fmin: float, fmax: float,
                max_duration: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Frame-level pitch in MIDI semitones (NaN when unvoiced) and frame times."""
    y, _ = librosa.load(audio, sr=SR, mono=True, duration=max_duration)
    f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=SR,
                                 frame_length=FRAME, hop_length=HOP)
    midi = np.where(voiced, librosa.hz_to_midi(f0), np.nan)
    times = librosa.times_like(midi, sr=SR, hop_length=HOP)
    return midi, times



CONTOUR_RATE = 10  # contour values per second
COST_CAP = 3.0  # semitones: a wrong note costs at most this much
GOOD_GAIN = 0.6  # a hum removing 60% of a random hum's cost scores 100
STEPS = np.array([[1, 1], [1, 2], [2, 1]])  # tempo may differ up to 2x


def contour(midi: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Downsample a pitch track to CONTOUR_RATE Hz, keeping only mostly-voiced windows."""
    step = int(SR / HOP / CONTOUR_RATE)
    values, at = [], []
    for i in range(0, len(midi) - step + 1, step):
        w = midi[i:i + step]
        w = w[~np.isnan(w)]
        if len(w) > step // 2:
            values.append(float(np.median(w)))
            at.append(float(times[i]))
    return np.array(values), np.array(at)


def _align(q: np.ndarray, r: np.ndarray) -> tuple[float, float, int, int]:
    """Best (cost per hum frame, transposition, song start/end index) of `q` inside `r`."""
    best = None
    for shift in np.arange(0, 12, 0.5):
        d = np.abs(q[:, None] + shift - r[None, :]) % 12
        C = np.minimum(np.minimum(d, 12 - d), COST_CAP)
        D, wp = librosa.sequence.dtw(C=C, subseq=True, step_sizes_sigma=STEPS)
        # with subseq=True the path is backtracked from the cheapest end, reversed
        cost = float(D[-1, wp[0, 1]] / len(q))
        if best is None or cost < best[0]:
            best = (cost, float(shift), int(wp[-1, 1]), int(wp[0, 1]))
    return best


@dataclass
class MelodyMatch:
    score: float  # 0-100
    cost: float  # mean pitch error along the alignment (semitones, capped)
    null_cost: float  # same for "wrong" hums: the hum reversed / upside down
    transposition: float  # semitones to add to the hum to reach the song's key (mod 12)
    song_start: float  # passage of the song the hum aligned with (seconds)
    song_end: float
    hum_seconds: float  # seconds of voiced humming analyzed


def match_melody(hum: tuple[np.ndarray, np.ndarray],
                 song: tuple[np.ndarray, np.ndarray]) -> MelodyMatch:
    """Score how well the hum's contour follows some passage of the song's.

    Subsequence DTW always finds a passage that fits somewhat, so the cost is compared
    with a null baseline: the same hum reversed, inverted, and both. They keep the
    hum's range, smoothness and length but not its melody. Equal to the baseline
    scores 0; GOOD_GAIN below it or better scores 100.
    """
    (q, _), (r, r_times) = hum, song
    if len(q) < 3 * CONTOUR_RATE:
        raise ValueError(f"Too little humming detected ({len(q) / CONTOUR_RATE:.1f} s, need 3 s)")
    if len(r) < len(q) // 2:
        raise ValueError("Too little singing detected in the song")
    cost, shift, j0, j1 = _align(q, r)
    null = float(np.mean([_align(v, r)[0] for v in (q[::-1], -q, -q[::-1])]))
    gain = (null - cost) / null if null > 0 else 1.0
    score = 100 * float(np.clip(gain / GOOD_GAIN, 0, 1))
    return MelodyMatch(score=round(score, 1), cost=round(cost, 3), null_cost=round(null, 3),
                       transposition=shift, song_start=round(float(r_times[j0]), 1),
                       song_end=round(float(r_times[j1]) + 1 / CONTOUR_RATE, 1),
                       hum_seconds=round(len(q) / CONTOUR_RATE, 1))
