from pathlib import Path

from django import forms

from .services import youtube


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
