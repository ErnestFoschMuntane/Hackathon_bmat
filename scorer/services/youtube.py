"""Download the audio of a YouTube video with yt-dlp (cached by video id)."""
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

from django.conf import settings

from . import bmat

_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")


def video_id(url: str) -> str:
    """Return the 11-char video id of a YouTube URL (or of a bare id)."""
    url = url.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    m = _ID_RE.search(url)
    if not m:
        raise ValueError(f"Not a YouTube URL: {url}")
    return m.group(1)


def _yt_dlp() -> str:
    """Prefer the venv's yt-dlp (kept up to date with pip) over the system one."""
    venv_bin = Path(sys.executable).parent / "yt-dlp"
    return str(venv_bin) if venv_bin.exists() else shutil.which("yt-dlp") or "yt-dlp"


MAX_SEARCH_DURATION_S = 10 * 60  # skip hour-long compilations when searching for a song


def _words(s: str) -> str:
    """Lowercase, accents and punctuation removed: for comparing titles."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def song_title_core(title: str) -> str:
    """'Yesterday (Remastered 2015)' -> 'yesterday': the part a video title must contain."""
    return _words(re.split(r"[(\[]| - ", title)[0]) or _words(title)


def search(title: str, artist: str) -> dict:
    """First YouTube result for a song whose title contains the song's title and that isn't
    an hour-long compilation: {id, title, duration}. Raises if none of the top 5 fits.

    Cached in DATA_DIR/youtube/search.json (a search costs ~3 s).
    """
    cache_file = Path(settings.DATA_DIR) / "youtube" / "search.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    query = f"{title} {artist}"
    key = "v2 " + _words(query)
    if key in cache:
        return cache[key]
    proc = subprocess.run([_yt_dlp(), "--no-warnings", "--flat-playlist",
                           "--print", "%(id)s\t%(duration)s\t%(title)s", f"ytsearch5:{query}"],
                          capture_output=True, text=True, timeout=60)
    core, found = song_title_core(title), None
    for line in proc.stdout.splitlines():
        vid, duration, video_title = (line.split("\t", 2) + ["", ""])[:3]
        seconds = float(duration) if duration.replace(".", "", 1).isdigit() else None
        if (re.fullmatch(r"[A-Za-z0-9_-]{11}", vid)
                and (seconds is None or seconds <= MAX_SEARCH_DURATION_S)
                and f" {core} " in f" {_words(video_title)} "):
            found = {"id": vid, "title": video_title, "duration": seconds}
            break
    if not found:
        raise RuntimeError(f"not found on YouTube (no video titled “{title}” for “{query}”)")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache[key] = found
    cache_file.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return found


def download_audio(url: str) -> Path:
    """Download the video's audio as mp3 into DATA_DIR/youtube/<id>.mp3.

    Uses yt-dlp, falling back to the BMAT API's YouTube download if it fails.
    """
    vid = video_id(url)
    out_dir = Path(settings.DATA_DIR) / "youtube"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp3 = out_dir / f"{vid}.mp3"
    if mp3.exists():
        return mp3
    cmd = [_yt_dlp(), "--no-playlist", "-x", "--audio-format", "mp3", "--audio-quality", "5",
           "-o", str(out_dir / f"{vid}.%(ext)s"), f"https://www.youtube.com/watch?v={vid}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not mp3.exists():
        try:
            mp3.write_bytes(bmat.youtube_audio(vid))
        except Exception as e:
            raise RuntimeError(f"yt-dlp failed: {proc.stderr.strip()[-300:]}; BMAT fallback: {e}")
    return mp3
