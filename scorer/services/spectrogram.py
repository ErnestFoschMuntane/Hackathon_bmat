"""Constant-Q spectrograms to draw on the page, with the sung notes on top.

A constant-Q transform (CQT) spaces its frequency bins logarithmically: every semitone gets the
same number of rows, so a note's pitch is a fixed height whatever the octave, and a pitch error
is a vertical distance you can read off the note axis. (An STFT spaces bins evenly in Hz,
squeezing the low notes into a few rows.)
"""
import base64
from pathlib import Path

import librosa
import numpy as np

SR = 16000
HOP = 512                 # 32 ms: ~31 columns per second
MIDI_LO = 36              # C2, the lowest row
SEMITONES = 60            # 5 octaves: C2-C7 (65-2093 Hz), voices and their first harmonics
BINS_PER_SEMITONE = 2     # 50 cents per row: enough to see a note sung 50+ cents off
FLOOR_DB = -70.0          # quieter than this (vs the loudest bin) is drawn black


def cqt_image(audio: Path, start: float = 0.0, end: float | None = None) -> dict:
    """Spectrogram of `audio` between `start` and `end` seconds, as a grayscale image.

    `data` is base64 of uint8 rows (row 0 = MIDI_LO, the lowest pitch), `width` columns each;
    0 is silence (FLOOR_DB) and 255 the loudest bin.
    """
    duration = None if end is None else max(end - start, 0.5)
    y, _ = librosa.load(audio, sr=SR, mono=True, offset=start, duration=duration)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(MIDI_LO),
                           n_bins=SEMITONES * BINS_PER_SEMITONE,
                           bins_per_octave=12 * BINS_PER_SEMITONE))
    db = librosa.amplitude_to_db(C, ref=np.max)             # decibels, 0 = the loudest bin
    img = np.clip(1 - db / FLOOR_DB, 0, 1) * 255            # FLOOR_DB..0 dB -> 0..255
    return {"start": round(start, 2), "fps": SR / HOP, "midi_lo": MIDI_LO,
            "bins_per_semitone": BINS_PER_SEMITONE, "height": img.shape[0], "width": img.shape[1],
            "data": base64.b64encode(img.astype(np.uint8).tobytes()).decode()}
