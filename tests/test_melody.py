import numpy as np

from scorer.services import melody

RATE = melody.CONTOUR_RATE


def _contour(notes, seconds_per_note=0.5, offset=0.0, start=0.0):
    """Step contour (values, times) of MIDI notes."""
    values = np.repeat(np.array(notes, float), int(seconds_per_note * RATE)) + offset
    return values, start + np.arange(len(values)) / RATE


SONG_NOTES = [60, 62, 64, 65, 67, 65, 64, 62, 60, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60] * 2
PHRASE = [67, 65, 64, 62, 60, 67, 69, 71, 72, 71]  # notes 4-13 of the song


def test_transposed_slower_hum_of_a_passage_scores_high():
    song = _contour(SONG_NOTES)
    hum = _contour(PHRASE, seconds_per_note=0.7, offset=-5.3)  # other key, slower, a bit flat
    m = melody.match_melody(hum, song)
    assert m.score > 80
    assert abs(m.song_start - 4 * 0.5) <= 0.5


def test_unrelated_melody_scores_low():
    rng = np.random.default_rng(1)
    song = _contour(SONG_NOTES)
    hum = _contour(rng.integers(55, 75, size=10))
    assert melody.match_melody(hum, song).score < 30


def test_contour_drops_unvoiced_windows():
    frames_per_window = int(melody.SR / melody.HOP / RATE)
    midi = np.array([60.0] * frames_per_window + [np.nan] * frames_per_window + [62.0] * frames_per_window)
    values, _ = melody.contour(midi, np.arange(len(midi)) * melody.HOP / melody.SR)
    assert list(values) == [60.0, 62.0]
