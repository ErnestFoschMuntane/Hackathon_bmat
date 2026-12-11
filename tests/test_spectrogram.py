import base64

import numpy as np
import soundfile as sf

from scorer.services import spectrogram as spec


def test_a_440_hz_tone_is_brightest_on_the_a4_row(tmp_path):
    sr = spec.SR
    t = np.arange(2 * sr) / sr
    path = tmp_path / "a4.wav"
    sf.write(path, 0.5 * np.sin(2 * np.pi * 440 * t), sr)
    img = spec.cqt_image(path, start=0.5, end=1.5)
    data = np.frombuffer(base64.b64decode(img["data"]), np.uint8).reshape(img["height"], img["width"])
    assert img["height"] == spec.SEMITONES * spec.BINS_PER_SEMITONE
    assert abs(img["width"] - img["fps"]) <= 2  # 1 s of columns
    a4_row = (69 - spec.MIDI_LO) * spec.BINS_PER_SEMITONE
    assert np.argmax(data.mean(axis=1)) == a4_row
