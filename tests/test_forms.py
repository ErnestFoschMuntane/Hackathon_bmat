from django.core.files.uploadedfile import SimpleUploadedFile

from scorer.forms import HumForm

URL = "https://www.youtube.com/watch?v=1oyOVUyNisQ"


def _file():
    return {"recording": SimpleUploadedFile("hum.wav", b"RIFF....")}


def test_file_alone_is_valid():
    assert HumForm({}, _file()).is_valid()


def test_youtube_link_alone_is_valid():
    assert HumForm({"youtube_url": URL}, {}).is_valid()


def test_needs_exactly_one_source():
    assert not HumForm({}, {}).is_valid()
    assert not HumForm({"youtube_url": URL}, _file()).is_valid()


def test_rejects_non_youtube_link():
    f = HumForm({"youtube_url": "https://example.com/x"}, {})
    assert not f.is_valid() and "youtube_url" in f.errors
