"""Minimal client for the BMAT hackathon Music API (https://hackathon-api.bmat.me/llms.txt)."""
import os
import time
from pathlib import Path

import requests

API = "https://hackathon-api.bmat.me"


def _call(method: str, path: str, retries: int = 5, **kw) -> requests.Response:
    """Request with backoff on 429/503 (and one retry on 502/504); raises on other errors."""
    headers = {"Authorization": f"Bearer {os.environ['HACKATHON_TOKEN']}"}
    for attempt in range(retries):
        r = requests.request(method, API + path, headers=headers, timeout=400, **kw)
        retry = r.status_code in (429, 503) or (r.status_code in (502, 504) and attempt == 0)
        if retry and attempt < retries - 1:
            time.sleep(int(r.headers.get("Retry-After", 2 ** attempt * 5)))
            continue
        if not r.ok:
            raise RuntimeError(f"BMAT {path} {r.status_code}: {r.text[:300]}")
        return r


def match(audio: Path, preset: str = "hendu", start: float = 0, other_matches: bool = False) -> dict:
    """Identify the music in 60 s of `audio` starting at `start`."""
    # bytes, not a file handle: a retry would re-send an exhausted handle as an empty file
    return _call("POST", "/v1/match", files={"file": (audio.name, audio.read_bytes())},
                 data={"preset": preset, "start": start,
                       "other_matches": str(other_matches).lower()}).json()


def match_youtube(video_id: str, preset: str = "hendu", start: float = 0,
                  other_matches: bool = False) -> dict:
    """Identify the music in 60 s of a YouTube video (BMAT downloads it, ~20-30 s)."""
    return _call("POST", "/v1/match",
                 data={"youtube_id": video_id, "preset": preset, "start": start,
                       "other_matches": str(other_matches).lower()}).json()


def embeddings(audio: Path, preset: str = "hendu", start: float = 0) -> dict:
    """Embeddings of 60 s of `audio` starting at `start`."""
    return _call("POST", "/v1/embeddings", files={"file": (audio.name, audio.read_bytes())},
                 data={"preset": preset, "start": start, "format": "json"}).json()


def youtube_audio(video_id: str) -> bytes:
    """Whole audio of a YouTube video as mp3 (can take up to ~3 min)."""
    return _call("GET", f"/v1/youtube/{video_id}").content
