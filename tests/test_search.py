from scorer.services import search


def _match(conf, title, artist, others=(), start=10, end=50):
    return {"start": start, "end": end, "confidence": conf,
            "work": {"iswc": "T1", "writers": ["W"]},
            "top_recording": {"title": title, "artist": "Original"},
            "closest_recording": {"title": title, "artist": artist},
            "other_matches": [{"title": t, "artist": a, "confidence": c, "hits": 1} for t, a, c in others]}


def test_rank_dedupes_sorts_and_limits():
    results = [
        {"matches": [_match(51, "Yesterday", "A", [("Yesterday", "B", 44), ("Yesterday", "C", 40),
                                                  ("Yesterday", "D", 38), ("Yesterday", "E", 30)])]},
        {"matches": [_match(60, "Yesterday", "b ", [("Yesterday", "A", 20)])]},  # B again, stronger
    ]
    top = search.rank(results, "hendu", n=5)
    assert [(s["artist"], s["confidence"]) for s in top] == [
        ("b ", 60), ("A", 51), ("C", 40), ("D", 38), ("E", 30)]
    assert top[0]["song"] == {"title": "Yesterday", "artist": "Original", "iswc": "T1", "writers": ["W"]}


def test_similarity_is_scaled_per_preset_and_capped():
    assert search.similarity(75, "hendu") == 50.0
    assert search.similarity(400, "hendu") == 100.0
    assert search.similarity(4, "attune") == 50.0


def test_no_matches_gives_empty_list():
    assert search.rank([{"matches": []}], "hendu") == []


def test_window_starts():
    assert search.window_starts(60) == [0]
    assert search.window_starts(100) == [0, 60]   # 40 s tail is worth a call
    assert search.window_starts(80) == [0]        # 20 s tail is not
    assert search.window_starts(600) == [0, 60, 120]


def test_short_hum_is_looped_to_a_full_window(tmp_path):
    import numpy as np, soundfile as sf
    src = tmp_path / "hum.wav"
    sf.write(src, np.sin(np.arange(10 * search.SR) / 10).astype(np.float32), search.SR)
    info = search.prepare(src, tmp_path / "out.wav")
    assert info["looped"] and round(info["seconds"]) == 10 and info["starts"] == [0]
    assert round(sf.info(tmp_path / "out.wav").duration) == 60


def test_youtube_search_scans_windows_and_reuses_first_call(monkeypatch):
    calls = []

    def fake(vid, preset, start, other_matches):
        calls.append((vid, preset, start))
        return {"audio": {"duration": 231.6},
                "matches": [_match(100 + start, "Yesterday", f"A{start}")] if preset == "hendu" else []}

    monkeypatch.setattr(search.bmat, "match_youtube", fake)
    r = search.find_songs_youtube("https://youtu.be/1oyOVUyNisQ?si=x")
    assert sorted(calls) == [("1oyOVUyNisQ", "hendu", s) for s in (0, 60, 120)]  # no repeat of start 0
    assert r["video_id"] == "1oyOVUyNisQ" and r["preset"] == "hendu" and r["windows"] == 3
    assert [s["artist"] for s in r["songs"]] == ["A120", "A60", "A0"]
