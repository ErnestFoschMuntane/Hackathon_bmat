"""Synthesize hummed test recordings into data/test_hums/.

yesterday_hum.wav: opening of "Yesterday", transposed and slightly out of tune (should score high)
twinkle_hum.wav: "Twinkle Twinkle Little Star" (should score low against "Yesterday")
"""
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
OUT = Path(__file__).resolve().parent.parent / "data" / "test_hums"

# (MIDI pitch, beats) in the original key (F major)
YESTERDAY = [
    (67, 1), (65, 0.5), (65, 2.5),                                    # Yes-ter-day
    (69, 0.5), (71, 0.5), (73, 0.5), (74, 0.5), (76, 0.5), (77, 0.5),  # all my trou-bles seemed
    (76, 0.75), (74, 0.25), (74, 2),                                   # so far a-way
    (74, 0.5), (74, 0.5), (72, 0.5), (70, 0.5), (69, 0.5), (67, 0.5),  # now it looks as though they're
    (70, 0.75), (69, 0.25), (69, 2),                                   # here to stay
    (67, 0.5), (65, 0.5), (69, 0.5), (67, 1), (62, 0.5), (65, 0.5), (69, 0.5), (69, 2),  # oh I believe in yesterday
]
TWINKLE = [(60, 1), (60, 1), (67, 1), (67, 1), (69, 1), (69, 1), (67, 2),
           (65, 1), (65, 1), (64, 1), (64, 1), (62, 1), (62, 1), (60, 2),
           (67, 1), (67, 1), (65, 1), (65, 1), (64, 1), (64, 1), (62, 2)]


def hum(notes, transpose=0, bpm=90, detune=0.25, seed=0):
    """A breathy hum: harmonics, vibrato, glides between notes, random detune per note."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    f0 = np.concatenate([
        np.full(int(b * beat * rng.uniform(0.85, 1.15) * SR), p + transpose + rng.normal(0, detune))
        for p, b in notes])
    f0 = np.convolve(f0, np.ones(800) / 800, mode="same")  # ~50 ms glides
    t = np.arange(len(f0)) / SR
    hz = 440 * 2 ** ((f0 - 69) / 12) * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(hz) / SR
    y = sum(np.sin(k * phase) / k ** 1.5 for k in range(1, 6))
    y += 0.02 * rng.normal(size=len(y))
    y = np.concatenate([np.zeros(SR // 2), y, np.zeros(SR // 2)])
    return 0.3 * y / np.abs(y).max()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / "yesterday_hum.wav", hum(YESTERDAY, transpose=-5, bpm=50), SR)
    sf.write(OUT / "twinkle_hum.wav", hum(TWINKLE, transpose=-2, bpm=70), SR)
    print("written to", OUT)
