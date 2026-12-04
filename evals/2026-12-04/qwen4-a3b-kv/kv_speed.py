#!/usr/bin/env python3
"""One deep-context speed probe against a running server: a prompt of N copies of the bench document, then M greedy
tokens. Prints the server's own line for the request (`pp=... tg=... hit=... pcie=...`) and a JSON row with the
client clock as a cross-check.

    python3 kv_speed.py --url http://127.0.0.1:8200 --copies 30 --tokens 256 --out speed-int8-500k.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PROMPTS = json.load(open(os.path.join(REPO, "local_bench", "bench_prompts.json")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--model", default=None)
    ap.add_argument("--copies", type=int, default=30)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.model:
        with urllib.request.urlopen(a.url.rstrip("/") + "/v1/models", timeout=30) as r:
            a.model = (json.loads(r.read().decode()).get("data") or [{}])[0].get("id")
    p = PROMPTS["prefill"]
    prompt = p["head"] + "\n" + p["body"] * a.copies + p["tail"]
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.tokens,
            "temperature": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read().decode())
    wall = time.time() - t0
    ch = (d.get("choices") or [{}])[0]
    row = {"label": a.label, "copies": a.copies, "wall_s": wall, "usage": d.get("usage"),
           "timings": d.get("timings"), "finish": ch.get("finish_reason")}
    with open(a.out, "w") as f:
        json.dump(row, f, indent=1)
    print(json.dumps(row, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
