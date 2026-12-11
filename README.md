# Hum Scorer · BMAT hackathon

Django app: upload a hummed or sung recording ("tarareo"), or paste a YouTube link (a cover, a live
version...), and get the 5 most similar songs, with a similarity score each, from the BMAT Music API.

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
python manage.py runserver        # http://localhost:8000 (upload a recording)
python manage.py find_song ~/hum.m4a                             # same, as JSON
python manage.py find_song "https://youtu.be/1oyOVUyNisQ"        # a YouTube video
python manage.py score_hum "https://youtu.be/1oyOVUyNisQ" ~/hum.m4a   # older flow: score a hum against one song
python scripts/make_test_hums.py  # synthetic test hums in data/test_hums/
pytest
```

## How it finds songs (`scorer/services/search.py`)

1. The recording is decoded with ffmpeg. A hum shorter than 60 s is repeated to fill the 60 s window
   BMAT analyzes: the matcher rarely recognizes a short hum, but does once it is looped. Longer
   recordings are scanned in 60 s windows (up to 3).
   A YouTube link is not downloaded: its id goes straight to `/v1/match` (`youtube_id`), which
   BMAT downloads itself (~20-30 s); the first call gives the duration for the other windows.
2. `/v1/match` with the `hendu` preset (recognizes the musical work: covers, new performances);
   `attune` as a fallback when `hendu` finds nothing.
3. Every recording that matched (the closest one plus `other_matches`) is de-duplicated and ranked by
   confidence. Similarity = confidence scaled so a clear match is 100% (`hendu` 150, `attune` 8).
   BMAT recognizes one work per passage, so the top 5 are usually versions/covers of that song.

## Similarity map (`scorer/services/compare.py`)

Under the list, each found song is placed on a map: x = melody similarity, y = harmony similarity
(0-100), your song at (100, 100), so the closer, the more similar. The page fills it in one song at a
time (`/compare/<job>/<i>`), because each new song takes ~1 min; results are cached in `data/`.

- **Audio**: BMAT only gives titles, so each song is searched on YouTube (yt-dlp, first of 5 results
  whose title contains the song title) and downloaded. A YouTube query is compared on the passage
  BMAT recognized.
- **Melody**: the same key/tempo-invariant contour matcher as the scorer below (Demucs vocals + pYIN).
- **Harmony**: chroma at 2 Hz aligned with subsequence DTW at the best of 12 key rotations, compared
  with a null baseline (query reversed / pitch classes scrambled). A hum has no chords, so its harmony
  similarity stays moderate even for the right song.

Demucs runs on CPU: MPS aborts the process on macOS 14 with this torch. `HUM_DEVICE=mps` to try it.

## How the older hum-vs-song scorer works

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
