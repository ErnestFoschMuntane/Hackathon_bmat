"""Smoke test for the BMAT hackathon API token and the Claude API key."""
import os

import anthropic
import requests
from dotenv import load_dotenv

load_dotenv()

API = "https://hackathon-api.bmat.me"
H = {"Authorization": f"Bearer {os.environ['HACKATHON_TOKEN']}"}


def test_bmat():
    print("health:", requests.get(f"{API}/health", timeout=30).json())

    r = requests.get(f"{API}/v1/presets", headers=H, timeout=30)
    r.raise_for_status()
    print("presets:", r.json())

    audio = requests.get(f"{API}/audio_example", headers=H, timeout=60)
    audio.raise_for_status()
    r = requests.post(f"{API}/v1/match", headers=H, timeout=400,
                      files={"file": ("example.mp3", audio.content, "audio/mpeg")},
                      data={"preset": "hendu", "other_matches": "false"})
    r.raise_for_status()
    res = r.json()
    for m in res["matches"]:
        w, top, near = m["work"] or {}, m["top_recording"] or {}, m["closest_recording"]
        print(f'match {m["start"]}-{m["end"]}s conf {m["confidence"]}: '
              f'"{top.get("title")}" by {top.get("artist")} | ISWC {w.get("iswc")} '
              f'writers {w.get("writers")} | closest "{near["title"]}" by {near["artist"]}')
    return res


def test_claude():
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    msg = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Say hi to a BMAT hackathon team in one sentence."}],
    )
    # content may start with a thinking block; keep only the text
    print("claude:", "".join(b.text for b in msg.content if b.type == "text"))
    print("usage:", msg.usage.input_tokens, "in /", msg.usage.output_tokens, "out")


if __name__ == "__main__":
    test_bmat()
    test_claude()
