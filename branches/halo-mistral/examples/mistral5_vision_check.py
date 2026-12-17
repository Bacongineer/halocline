#!/usr/bin/env python3
"""Known-answer image check for a running Mistral 5 Nano Halocline server (standard library only).

    python3 branches/halo-mistral/examples/mistral5_vision_check.py http://127.0.0.1:8100

The server must be started with `--vision dynamic` (which modelfile turns into `--vision` on the engine).
Sends the two PNGs in ./vision/ as base64 data URLs and prints the raw reply and the finish reason.
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = [
    ("red_square.png", "What is the main color of this image? Answer with one word.", "red"),
    ("three_bars.png", "How many black vertical bars are in this image? Answer with one number.", "3"),
]


def ask(base: str, image: Path, prompt: str, max_tokens: int = 64) -> dict:
    data = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode("ascii")
    body = {
        "model": "mistral5",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data}},
        ]}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8100"
    ok = True
    for name, prompt, want in CASES:
        try:
            reply = ask(base, HERE / "vision" / name, prompt)
            msg = reply["choices"][0]["message"]
            text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
            got = (msg.get("content") or "").strip()
            print(f"{name}: content={got!r} answer={want!r} ok={want.lower() in got.lower()}")
            ok = ok and want.lower() in got.lower()
        except Exception as e:
            print(f"{name}: ERROR {e}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
