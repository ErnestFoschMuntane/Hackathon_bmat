from django.shortcuts import render

from .forms import ScoreForm
from .services import scoring


def index(request):
    form = ScoreForm(request.POST or None)
    result = error = None
    if request.method == "POST" and form.is_valid():
        try:
            result = scoring.score(form.cleaned_data["youtube_url"], form.cleaned_data["hum_path"])
        except Exception as e:
            error = str(e)
    return render(request, "scorer/index.html", {"form": form, "result": result, "error": error})
