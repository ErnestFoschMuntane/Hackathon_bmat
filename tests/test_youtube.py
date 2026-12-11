import pytest

from scorer.services.youtube import video_id


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=1oyOVUyNisQ",
    "https://www.youtube.com/watch?list=x&v=1oyOVUyNisQ&t=10",
    "https://youtu.be/1oyOVUyNisQ?si=abc",
    "https://www.youtube.com/shorts/1oyOVUyNisQ",
    "1oyOVUyNisQ",
])
def test_video_id(url):
    assert video_id(url) == "1oyOVUyNisQ"


def test_video_id_rejects_other_urls():
    with pytest.raises(ValueError):
        video_id("https://example.com/song.mp3")


@pytest.mark.parametrize("title, core", [
    ("Yesterday (Remastered 2015)", "yesterday"),
    ("YESTERDAY", "yesterday"),
    ("Después de la Playa - Live", "despues de la playa"),
    ("(Intro)", "intro"),
])
def test_song_title_core(title, core):
    from scorer.services.youtube import song_title_core
    assert song_title_core(title) == core
