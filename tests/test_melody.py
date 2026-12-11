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


def test_rate_notes_flags_the_flat_and_the_wrong_note():
    song = _contour(SONG_NOTES)
    notes = list(map(float, PHRASE))
    notes[3] -= 0.8   # 80 cents flat
    notes[8] = 68     # a wrong note (the song has 72 there)
    hum = _contour(notes, seconds_per_note=0.7, offset=-5.3)  # other key, slower
    m = melody.match_melody(hum, song)
    r = melody.rate_notes(hum, song, m.transposition)
    assert len(r.notes) == len(PHRASE)
    flagged = {k: n for k, n in enumerate(r.notes) if n.verdict != "in tune"}
    assert set(flagged) == {3, 8}
    assert flagged[3].verdict == "flat" and abs(flagged[3].error_cents + 80) <= 10
    assert flagged[8].verdict == "wrong note"
    assert r.pitch_accuracy == 80.0


def test_segment_notes_splits_on_pitch_jumps_and_silences():
    values = np.array([60, 60.1, 59.9, 62, 62, 62, 62, 62.1], float)
    times = np.array([0, .1, .2, .3, .4, .5, 1.0, 1.1])  # silence between 0.5 and 1.0
    assert melody.segment_notes(values, times) == [(0, 3), (3, 6), (6, 8)]
