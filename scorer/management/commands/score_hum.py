import json

from django.core.management.base import BaseCommand

from scorer.services import scoring


class Command(BaseCommand):
    help = "Score a hummed recording against a YouTube song"

    def add_arguments(self, parser):
        parser.add_argument("youtube_url")
        parser.add_argument("hum_path")

    def handle(self, youtube_url, hum_path, **options):
        self.stdout.write(json.dumps(scoring.score(youtube_url, hum_path), indent=2))
