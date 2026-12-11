from pathlib import Path

from django import forms

from .services import youtube

MAX_UPLOAD_MB = 50


class HumForm(forms.Form):
    """A recording to upload or a YouTube link (e.g. a cover): exactly one of them."""
    recording = forms.FileField(label="Upload a hummed or sung recording", required=False,
                                widget=forms.ClearableFileInput(attrs={"accept": "audio/*,video/*"}))
    youtube_url = forms.CharField(label="…or paste a YouTube link (a cover, a live version…)",
                                  required=False, max_length=300,
                                  widget=forms.TextInput(attrs={"placeholder": "https://www.youtube.com/watch?v=…"}))

    def clean_recording(self):
        f = self.cleaned_data["recording"]
        if f and f.size > MAX_UPLOAD_MB * 1024 * 1024:
            raise forms.ValidationError(f"The recording is larger than {MAX_UPLOAD_MB} MB")
        return f

    def clean_youtube_url(self):
        url = self.cleaned_data["youtube_url"].strip()
        if url:
            try:
                youtube.video_id(url)
            except ValueError as e:
                raise forms.ValidationError(str(e))
        return url

    def clean(self):
        data = super().clean()
        has_file, has_url = bool(data.get("recording")), bool(data.get("youtube_url"))
        if not self.errors and has_file == has_url:
            raise forms.ValidationError("Upload a recording or paste a YouTube link (just one of them).")
        return data


class ScoreForm(forms.Form):
    youtube_url = forms.CharField(label="YouTube URL", max_length=300,
                                  widget=forms.TextInput(attrs={"placeholder": "https://www.youtube.com/watch?v=…"}))
    hum_path = forms.CharField(label="Hummed recording (local file path)", max_length=1000,
                               widget=forms.TextInput(attrs={"placeholder": "/Users/me/Desktop/hum.m4a"}))

    def clean_youtube_url(self):
        url = self.cleaned_data["youtube_url"]
        try:
            youtube.video_id(url)
        except ValueError as e:
            raise forms.ValidationError(str(e))
        return url

    def clean_hum_path(self):
        path = Path(self.cleaned_data["hum_path"].strip().strip("'\"")).expanduser()
        if not path.is_file():
            raise forms.ValidationError(f"File not found: {path}")
        return str(path)
