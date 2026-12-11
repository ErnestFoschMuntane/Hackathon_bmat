import json

import numpy as np
import pytest

from scorer.services import compare

RATE = compare.CHROMA_RATE


def _chroma(chords, seconds_per_chord=2.0, noise=0.05, seed=0):
    """(12, T) unit-norm chroma of triads given as root pitch classes (major triads)."""
    rng = np.random.default_rng(seed)
    cols = []
    for root in chords:
        v = np.full(12, noise)
        v[[root % 12, (root + 4) % 12, (root + 7) % 12]] = 1.0
        cols += [v + rng.uniform(0, noise, 12) for _ in range(int(seconds_per_chord * RATE))]
    c = np.array(cols).T
    return c / np.linalg.norm(c, axis=0, keepdims=True)


SONG = [0, 9, 5, 7, 0, 4, 9, 2, 7, 0, 5, 10, 3, 8, 7, 0] * 2  # a varied 32-chord progression


def test_same_progression_in_another_key_and_tempo_scores_high():
    q = _chroma([(c + 3) % 12 for c in SONG[4:14]], seconds_per_chord=2.6, seed=1)
    assert compare.harmony_similarity(q, _chroma(SONG)) > 80


def test_unrelated_progression_scores_low():
    rng = np.random.default_rng(7)
    q = _chroma(rng.integers(0, 12, size=10), seed=2)
    assert compare.harmony_similarity(q, _chroma(SONG)) < 40


def test_too_short_query_is_rejected():
    with pytest.raises(ValueError):
        compare.harmony_similarity(_chroma([0]), _chroma(SONG))


@pytest.mark.django_db(databases=[])
def test_compare_endpoint(client, monkeypatch, settings, tmp_path):
    from scorer import views
    monkeypatch.setattr(views, "JOBS_DIR", tmp_path)
    (tmp_path / "abc123.json").write_text(json.dumps(
        {"query": {"kind": "file", "path": "/x.wav"}, "songs": [{"title": "Yesterday", "artist": "B"}]}))
    monkeypatch.setattr(views.compare, "compare",
                        lambda q, t, a, **kw: {"melody": 80.0, "harmony": 55.0, "video_id": "x" * 11,
                                         "video_title": t, "errors": []})
    r = client.get("/compare/abc123/0")
    assert r.status_code == 200 and r.json()["melody"] == 80.0
    assert client.get("/compare/abc123/5").status_code == 404
    assert client.get("/compare/nope/0").status_code == 404


def test_rating_averages_melody_and_pitch_accuracy():
    from scorer.services import melody
    mel = melody.MelodyMatch(score=90.0, cost=0.3, null_cost=1.5, transposition=2.0,
                             song_start=10.0, song_end=20.0, hum_seconds=8.0)
    note = melody.NoteFeedback(start=1.0, end=1.5, sung="A3", target="B3", error_cents=-200,
                               verdict="wrong note", sung_midi=57.0, target_midi=59.0,
                               song_start=12.0, song_end=12.5, song_midi=62.0, song_note="D4")
    r = compare.rating(mel, melody.NoteRating(pitch_accuracy=70.0, notes=[note]))
    assert r["score"] == 80.0
    assert r["notes"][0]["target"] == "B3"
