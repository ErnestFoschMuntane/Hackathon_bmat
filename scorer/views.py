import json
import uuid
from pathlib import Path

from django.conf import settings
from django.http import Http404, JsonResponse
from django.shortcuts import render

from .forms import HumForm
from .services import compare, search

JOBS_DIR = Path(settings.DATA_DIR) / "jobs"
UPLOADS_DIR = Path(settings.DATA_DIR) / "uploads"


def _save_upload(upload, job: str) -> Path:
    """Keep the upload (in data/, git-ignored): the map analyzes it after the page is shown."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOADS_DIR / f"{job}{Path(upload.name).suffix.lower()}"
    with path.open("wb") as f:
        for chunk in upload.chunks():
            f.write(chunk)
    return path


def _save_job(job: str, result: dict, query: dict) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    songs = [{"title": s["title"], "artist": s["artist"]} for s in result["songs"]]
    (JOBS_DIR / f"{job}.json").write_text(json.dumps({"query": query, "songs": songs}))


def index(request):
    form = HumForm(request.POST or None, request.FILES or None)
    result = error = None
    if request.method == "POST" and form.is_valid():
        job = uuid.uuid4().hex
        try:
            upload = form.cleaned_data["recording"]
            if upload:
                path = _save_upload(upload, job)
                result = search.find_songs(path)
                result["filename"] = upload.name
                query = {"kind": "file", "path": str(path)}
            else:
                result = search.find_songs_youtube(form.cleaned_data["youtube_url"])
                # compare only the passage BMAT recognized, like a hummed fragment
                start, end = result["songs"][0]["heard_at"] if result["songs"] else (0, 60)
                query = {"kind": "youtube", "video_id": result["video_id"], "start": start, "end": end}
            if result["songs"]:
                _save_job(job, result, query)
                result["job"] = job
        except Exception as e:
            error = str(e)
    return render(request, "scorer/index.html", {"form": form, "result": result, "error": error})


def compare_song(request, job: str, index: int):
    """Melody and harmony similarity of found song `index` to the query, for the map."""
    path = JOBS_DIR / f"{job}.json"
    if not path.is_file():
        raise Http404("Unknown search")
    data = json.loads(path.read_text())
    if not 0 <= index < len(data["songs"]):
        raise Http404("Unknown song")
    song = data["songs"][index]
    try:
        # song 0 is the most similar: the page draws the note feedback on its spectrograms
        return JsonResponse(compare.compare(data["query"], song["title"], song["artist"],
                                            with_spectrograms=index == 0))
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=502)
