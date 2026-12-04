#!/usr/bin/env python3
"""KV-cache quality against the most precise cache, through the server's logprobs.

Runs one prompt at a depth once per server (the KV type is a start flag), records every generated token's
logprob and its top-k alternatives, then compares each run with a reference run (fp16 KV):

  - the tokens: identical up to the first divergence (greedy, so any difference is the cache's)
  - the chosen token's logprob delta, mean and max, over the positions both runs generated
  - a top-k KL: for the union of the two runs' top-k tokens, the reference's and the variant's probabilities
    (exp of the logprobs, renormalised over the union) and KL(ref || variant); truncated at top-k, so a lower
    bound on the true KL, which is what a KV comparison needs

    python3 kv_quality.py run --url URL --label fp16 --depth 3 --out fp16.json
    python3 kv_quality.py compare --ref fp16.json --var int8.json [--var k8v4.json ...]

`--depth` repeats local_bench/bench_prompts.json's prefill body (16,647 tokens a copy).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PROMPTS = json.load(open(os.path.join(REPO, "local_bench", "bench_prompts.json")))
TOP = 20


def post(url: str, body: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def build_prompt(depth: int) -> str:
    p = PROMPTS["prefill"]
    return (p["head"] + "\n" + p["body"] * depth + p["tail"] +
            "\n\nThen answer in one short paragraph: what are the three main points of the document above?")


def first_model(url: str) -> str:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30) as r:
        d = json.loads(r.read().decode()).get("data") or []
    if not d:
        raise SystemExit(f"{url} lists no model")
    return d[0]["id"]


def run(args) -> int:
    if not args.model:
        args.model = first_model(args.url)
    prompt = build_prompt(args.depth)
    t0 = time.time()
    r = post(args.url, {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": args.tokens, "temperature": 0, "seed": 1,
                        "logprobs": True, "top_logprobs": TOP,
                        "chat_template_kwargs": {"enable_thinking": False}})
    wall = time.time() - t0
    ch = (r.get("choices") or [{}])[0]
    lp = (ch.get("logprobs") or {})
    rows = lp.get("content") or lp.get("reasoning_content") or []
    out = {"label": args.label, "url": args.url, "model": r.get("model"), "depth_copies": args.depth,
           "wall_s": wall, "usage": r.get("usage"), "timings": r.get("timings"),
           "text": ch.get("message", {}).get("content"), "tokens": []}
    for row in rows:
        out["tokens"].append({"tok": row.get("token"), "logp": row.get("logprob"),
                              "top": [{"tok": t.get("token"), "logp": t.get("logprob")}
                                      for t in (row.get("top_logprobs") or [])]})
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{args.label}: {len(out['tokens'])} tokens, prompt {out['usage'] and out['usage'].get('prompt_tokens')}, "
          f"wall {wall:.1f} s -> {args.out}")
    return 0


def topk_map(row: dict) -> dict:
    m = {}
    for t in row.get("top") or []:
        m[t["tok"]] = float(t["logp"])
    m.setdefault(row["tok"], float(row["logp"]))
    return m


def compare(args) -> int:
    ref = json.load(open(args.ref))
    print(f"reference {ref['label']}: {len(ref['tokens'])} tokens at {ref['usage'] and ref['usage'].get('prompt_tokens')}"
          f" prompt tokens")
    for path in args.var:
        var = json.load(open(path))
        n = min(len(ref["tokens"]), len(var["tokens"]))
        same = 0
        dlog = []
        kls = []
        for i in range(n):
            a, b = ref["tokens"][i], var["tokens"][i]
            if a["tok"] == b["tok"]:
                same += 1
                dlog.append(abs(float(a["logp"]) - float(b["logp"])))
            ma, mb = topk_map(a), topk_map(b)
            keys = set(ma) | set(mb)
            la = {k: ma.get(k, min(ma.values()) - 20.0) for k in keys}
            lb = {k: mb.get(k, min(mb.values()) - 20.0) for k in keys}
            za = sum(math.exp(v) for v in la.values())
            zb = sum(math.exp(v) for v in lb.values())
            kl = 0.0
            for k in keys:
                p = math.exp(la[k]) / za
                q = math.exp(lb[k]) / zb
                if p > 1e-12:
                    kl += p * math.log(p / max(q, 1e-12))
            kls.append(kl)
        div = next((i for i in range(n) if ref["tokens"][i]["tok"] != var["tokens"][i]["tok"]), None)
        # the drift that matters: how far the variant's logprob of the REFERENCE's token moved, and the KL over
        # the tokens both runs scored (renormalised), with the mass that comparison covers
        drift, cover, kl2 = [], [], []
        for i in range(n):
            a, b = ref["tokens"][i], var["tokens"][i]
            mb = topk_map(b)
            ref_tok = a["tok"]
            if ref_tok in mb:
                drift.append(abs(float(a["logp"]) - float(mb[ref_tok])))
            keep = sorted((t for t in set(topk_map(a)) & set(mb)), key=lambda t: -float(a["logp"]))
            if not keep:
                continue
            ma = topk_map(a)
            za = sum(math.exp(float(ma[k])) for k in keep)
            zb = sum(math.exp(float(mb[k])) for k in keep)
            ca = za / sum(math.exp(v) for v in ma.values())
            cb = zb / sum(math.exp(v) for v in mb.values())
            kl = sum((math.exp(float(ma[k])) / za) * (float(ma[k]) - float(mb[k])) for k in keep)
            kl2.append(kl)
            cover.append(min(ca, cb))
        print(f"{var['label']:>6}: top-1 agreement {same}/{n} ({100.0 * same / max(n, 1):.1f}%), "
              f"first divergence at {div}; |dlogp| of the ref token mean {sum(drift) / max(len(drift), 1):.4f} "
              f"max {max(drift) if drift else 0:.4f} (over {len(drift)}/{n} scored); "
              f"KL(common {min(cover) * 100 if cover else 0:.0f}-{max(cover) * 100 if cover else 0:.0f}% mass) "
              f"mean {sum(kl2) / max(len(kl2), 1):.4f} max {max(kl2) if kl2 else 0:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8200")
    r.add_argument("--model", default=None)
    r.add_argument("--label", required=True)
    r.add_argument("--depth", type=int, default=3)
    r.add_argument("--tokens", type=int, default=64)
    r.add_argument("--out", required=True)
    r.set_defaults(func=run)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--var", nargs="+", required=True)
    c.set_defaults(func=compare)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
