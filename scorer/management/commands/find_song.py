import json
from pathlib import Path

from django.core.management.base import BaseCommand

from scorer.services import search, youtube


class Command(BaseCommand):
    help = "List the songs most similar to a recording or a YouTube video (BMAT Music API)"

    def add_arguments(self, parser):
        parser.add_argument("source", help="audio file path, or YouTube URL / video id")
        parser.add_argument("-n", type=int, default=search.TOP_N, help="how many songs to list")

    def handle(self, source, n, **options):
        if Path(source).expanduser().exists():
            result = search.find_songs(source, n)
        else:
            youtube.video_id(source)  # raises "Not a YouTube URL" for anything else
            result = search.find_songs_youtube(source, n)
        self.stdout.write(json.dumps(result, indent=2, ensure_ascii=False))
