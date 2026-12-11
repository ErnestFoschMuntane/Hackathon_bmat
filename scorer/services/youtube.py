"""Download the audio of a YouTube video with yt-dlp (cached by video id)."""
import re
import shutil
import subprocess
import sys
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
