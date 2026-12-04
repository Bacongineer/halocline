#!/usr/bin/env python3
"""Prefill and decode at depth against an already running Halocline server, for the A3B prompt-kernel work.

The community-1 prefill arms of local_bench/engine_bench.py (the same document, the same random prefix so no prompt
cache matches), plus one decode arm at 36K so a prompt-kernel change is measured next to its decode cost.

    python3 bench_prefill.py --url http://127.0.0.1:8099 --out a3b-before.json --label "A3B MMQ prefill"

Each arm runs once by default; --repeat runs every arm again in the same session (ABBA is the caller's job: alternate
--out files, two builds).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "local_bench"))

from engine_bench import PREFILL_COPIES, Server, fits  # noqa: E402

PROMPTS = json.load(open(os.path.join(REPO, "local_bench", "bench_prompts.json")))


def nonce() -> str:
    return " ".join(f"{random.randrange(16 ** 6):06x}" for _ in range(4))


def prefill_arm(srv: Server, copies: int, max_tokens: int = 1) -> dict:
    p = PROMPTS["prefill"]
    prompt = p["head"] + nonce() + "\n" + p["body"] * copies + p["tail"]
    t0 = time.perf_counter()
    r = srv.chat(prompt, max_tokens, 0.0)
    r["wall_s"] = time.perf_counter() - t0
    return r


def decode_arm(srv: Server, copies: int, max_tokens: int = 256) -> dict:
    p = PROMPTS["prefill"]
    prompt = p["head"] + nonce() + "\n" + p["body"] * copies + p["tail"]
    return srv.chat(prompt, max_tokens, 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--decode-copies", type=int, default=2, help="2 x 16,647 = about 33K prompt tokens")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()

    srv = Server(a.url, a.model, a.seed, a.timeout)
    print(f"server {srv.base} model {srv.model} context {srv.ctx} service {srv.service}")
    res = {"label": a.label, "url": srv.base, "model": srv.model, "context": srv.ctx,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "arms": []}
    for rep in range(a.repeat):
        for depth, copies in PREFILL_COPIES.items():
            approx = PROMPTS["prefill"]["body_tokens"] * copies + 40
            if not fits(srv, approx, 1):
                print(f"prefill {depth}: skipped (about {approx} tokens, context {srv.ctx})")
                continue
            r = prefill_arm(srv, copies)
            r.update({"arm": f"prefill-{depth}", "repeat": rep})
            res["arms"].append(r)
            if "error" in r:
                print(f"prefill {depth}: ERROR {r['error']}")
            else:
                print(f"prefill {depth}: {r['prompt_tokens']} tokens  {r['pp_tps'] or 0:8.1f} tok/s  "
                      f"(TTFT {r['ttft_s']:.2f} s)")
        approx = PROMPTS["prefill"]["body_tokens"] * a.decode_copies + 40
        if fits(srv, approx, 256):
            r = decode_arm(srv, a.decode_copies)
            r.update({"arm": f"decode-{a.decode_copies * 16}k", "repeat": rep})
            res["arms"].append(r)
            if "error" in r:
                print(f"decode {a.decode_copies}x: ERROR {r['error']}")
            else:
                print(f"decode {a.decode_copies}x ({r['prompt_tokens']} prompt tokens): {r['out_tokens']} tokens  "
                      f"{r['tg_tps'] or 0:8.1f} tok/s")
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
