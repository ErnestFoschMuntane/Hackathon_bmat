# Hum Scorer · BMAT hackathon

Django app that scores how well a hummed recording ("tarareo") reproduces a song from YouTube.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Needs `ffmpeg` (Homebrew). `yt-dlp` is installed in the venv because YouTube blocks old versions:
`pip install -U yt-dlp` if downloads start failing with 403.

`.env` (not committed) holds the keys:

```
HACKATHON_TOKEN=hk_...        # BMAT Music API (https://hackathon-api.bmat.me/llms.txt)
ANTHROPIC_API_KEY=sk-ant-...  # Claude, not used by the app yet
```

## Run

```bash
python manage.py runserver        # http://localhost:8000
python manage.py score_hum "https://youtu.be/1oyOVUyNisQ" ~/hum.m4a   # same, as JSON
python scripts/make_test_hums.py  # synthetic test hums in data/test_hums/
pytest
```

## How it scores

1. **Download** the song's audio with yt-dlp (BMAT `/v1/youtube` as fallback), cached in `data/youtube/`.
2. **Melody of the song**: Demucs isolates the vocals, pYIN tracks their pitch (cached; ~1 min per new song).
   **Melody of the hum**: pYIN directly.
3. **Match** (`scorer/services/melody.py`): both pitch tracks become 10 Hz contours (silences dropped).
   The hum is aligned inside the song with subsequence DTW (it is usually a fragment, at another tempo),
   once per transposition in half-semitone steps on a pitch-class scale, so key and octave don't matter.
   The cost is compared with the same hum reversed / inverted (a "random hum" baseline): equal to the
   baseline scores 0, removing 60% of its error scores 100.
4. **BMAT signals**: identify the song on the aligned passage, try to recognize the hum as the same
   work (`/v1/match`, a 100 bonus if it is), and embedding similarity (`/v1/embeddings`).
   Final score = 70% melody + 30% BMAT, or melody alone when BMAT gives nothing usable.
