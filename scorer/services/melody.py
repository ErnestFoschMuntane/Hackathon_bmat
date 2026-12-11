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


def _cost(q: np.ndarray, r: np.ndarray, shift: float) -> np.ndarray:
    """Pitch-class distance (semitones, capped) between every hum and song value."""
    d = np.abs(q[:, None] + shift - r[None, :]) % 12
    return np.minimum(np.minimum(d, 12 - d), COST_CAP)


def _align(q: np.ndarray, r: np.ndarray) -> tuple[float, float, int, int]:
    """Best (cost per hum frame, transposition, song start/end index) of `q` inside `r`."""
    best = None
    for shift in np.arange(0, 12, 0.5):
        C = _cost(q, r, shift)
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


# --- Note-by-note feedback ------------------------------------------------------------------
# A semitone is 100 cents. Thresholds are on the error after removing the singer's own key.
IN_TUNE = 0.5      # semitones (50 cents): closer than this to the song's note is in tune
WRONG_NOTE = 1.5   # semitones: further than this it's another note, not just out of tune
NOTE_SPLIT = 0.7   # semitones: a jump this big from the current note starts a new note
MIN_NOTE_S = 0.2   # shorter fragments are glides or ornaments, not notes


@dataclass
class NoteFeedback:
    start: float        # seconds in the recording
    end: float
    sung: str           # note name you sang, e.g. "A3"
    target: str         # the song's note, in your key
    error_cents: int    # + sharp (too high), - flat (too low)
    verdict: str        # "in tune" | "sharp" | "flat" | "wrong note"
    sung_midi: float    # exact pitches in MIDI semitones (60 = C4), for drawing
    target_midi: float
    song_start: float   # where the song sings this note (seconds in the song)
    song_end: float
    song_midi: float    # the song's pitch there, in the song's own key
    song_note: str


@dataclass
class NoteRating:
    pitch_accuracy: float      # 0-100: share of sung note time that is in tune
    notes: list[NoteFeedback]


def _wrap(d: np.ndarray) -> np.ndarray:
    """Pitch-class difference in [-6, 6) semitones: an octave error counts as no error."""
    return (d + 6) % 12 - 6


def segment_notes(values: np.ndarray, times: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [i0, i1) of the steady notes in a contour.

    A note ends at a silence (gap in the contour times) or when the pitch moves more than
    NOTE_SPLIT away from the note's median so far.
    """
    notes, i0 = [], 0
    for i in range(1, len(values) + 1):
        ends = (i == len(values)                                    # end of the recording
                or times[i] - times[i - 1] > 1.5 / CONTOUR_RATE     # a silence in between
                or abs(values[i] - np.median(values[i0:i])) > NOTE_SPLIT)  # pitch jumped
        if ends:
            if i - i0 >= MIN_NOTE_S * CONTOUR_RATE:   # keep only notes long enough
                notes.append((i0, i))
            i0 = i
    return notes


def _verdict(err: float) -> str:
    if abs(err) < IN_TUNE:
        return "in tune"
    if abs(err) > WRONG_NOTE:
        return "wrong note"
    return "sharp" if err > 0 else "flat"


def rate_notes(hum: tuple[np.ndarray, np.ndarray], song: tuple[np.ndarray, np.ndarray],
               transposition: float) -> NoteRating:
    """Compare every sung note with the song's note at the same moment of the alignment.

    `transposition` is MelodyMatch.transposition (the hum's key offset to the song).
    """
    (q, q_t), (r, r_t) = hum, song
    # 1. Align again at the best transposition and keep the path: pairs (hum i, song j)
    _, wp = librosa.sequence.dtw(C=_cost(q, r, transposition), subseq=True,
                                 step_sizes_sigma=STEPS)
    # 2. Residual of each hum value: how far it is from the song value(s) it was aligned with
    residual = np.full(len(q), np.nan)
    matched = [wp[wp[:, 0] == i, 1] for i in range(len(q))]  # song frames matched to hum frame i
    for i, js in enumerate(matched):
        if len(js):
            residual[i] = np.median(_wrap(q[i] + transposition - r[js]))
    # the (2, 1) step jumps over a hum frame: fill those from their neighbours
    known = ~np.isnan(residual)
    residual = np.interp(np.arange(len(q)), np.flatnonzero(known), residual[known])
    # 3. Your key: the median residual of the frames that are roughly on the right note.
    #    The 0.5-semitone transposition grid leaves up to ±25 cents; this removes it.
    close = np.abs(residual) < WRONG_NOTE
    center = float(np.median(residual[close])) if close.any() else 0.0
    error = residual - center                            # per-frame error in your key
    # 4. One verdict per note: the median error over the note's frames
    notes, in_tune_frames, note_frames = [], 0, 0
    for i0, i1 in segment_notes(q, q_t):
        sung = float(np.median(q[i0:i1]))
        err = float(np.median(error[i0:i1]))
        # the song frames this note was aligned with (every note has some: the path skips
        # at most every other hum frame, and notes are at least 2 frames long)
        js = np.concatenate(matched[i0:i1])
        song_pitch = float(np.median(r[js]))
        notes.append(NoteFeedback(
            start=round(float(q_t[i0]), 1), end=round(float(q_t[i1 - 1]) + 1 / CONTOUR_RATE, 1),
            sung=librosa.midi_to_note(round(sung), unicode=False),
            target=librosa.midi_to_note(round(sung - err), unicode=False),
            error_cents=int(round(100 * err)), verdict=_verdict(err),
            sung_midi=round(sung, 2), target_midi=round(sung - err, 2),
            song_start=round(float(r_t[js.min()]), 1),
            song_end=round(float(r_t[js.max()]) + 1 / CONTOUR_RATE, 1),
            song_midi=round(song_pitch, 2),
            song_note=librosa.midi_to_note(round(song_pitch), unicode=False)))
        note_frames += i1 - i0
        in_tune_frames += i1 - i0 if abs(err) < IN_TUNE else 0
    accuracy = 100 * in_tune_frames / note_frames if note_frames else 0.0
    return NoteRating(pitch_accuracy=round(accuracy, 1), notes=notes)
