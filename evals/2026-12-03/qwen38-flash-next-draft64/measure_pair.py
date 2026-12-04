"""Measure two warm pairs on a dedicated Halocline server. Supply the same two prompt files for every pack."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Barrier
from time import monotonic
from urllib.request import Request, urlopen
from uuid import uuid4


def slots(base):
    with urlopen(base + "/slots", timeout=10) as response:
        rows = sorted(json.load(response), key=lambda row: row["id"])
    if [r["id"] for r in rows] != [0, 1]:
        raise ValueError("expected a server with exactly two slots")
    return rows


def chat(base, model, text, session, barrier=None):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0,
            "seed": 7, "max_tokens": 1536, "reasoning_effort": "none", "relaxed_drafting": False}
    req = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", "X-Session-Id": session})
    if barrier is not None:
        barrier.wait(timeout=10)
    start = monotonic()
    with urlopen(req, timeout=240) as response:
        reply = json.load(response)
    end = monotonic()
    choice, = reply["choices"]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"reply did not stop naturally: {choice['finish_reason']}")
    usage = reply["usage"]
    return start, end, {"prompt_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
                        "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
                        "content_sha256": hashlib.sha256(choice["message"]["content"].encode()).hexdigest()}


def measure(base, model, prompts):
    if any(r["is_processing"] for r in slots(base)):
        raise ValueError("the test server must be idle")
    run = uuid4().hex
    inputs = [(base, model, text, f"draft64-{run}-{i}") for i, text in enumerate(prompts)]
    primes = [chat(*args)[2] for args in inputs]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for repeat in (1, 2):
            barrier = Barrier(2)
            futures = [pool.submit(chat, *args, barrier) for args in inputs]
            samples = []
            while not all(f.done() for f in futures):
                rows = slots(base)
                if all(r["state"] == "decoding" for r in rows):
                    samples.append([r["generated"] for r in rows])
                # Completion alone cannot show simultaneous progress. Sample both counters during decode.
                wait(futures, timeout=0.08)
            replies = [f.result() for f in futures]
            if len(samples) < 3 or min(b - a for a, b in zip(samples[0], samples[-1])) < 20:
                raise ValueError("did not observe both slots advance by at least 20 tokens together")
            counts = [r[2] for r in replies]
            for row, prime in zip(counts, primes):
                n, cached = row["prompt_tokens"], row["cached_tokens"]
                if n != prime["prompt_tokens"] or not (0 < cached <= n and n - cached <= 128):
                    raise ValueError("a timed request did not reuse its primed prefix")
            seconds = max(r[1] for r in replies) - min(r[0] for r in replies)
            print(json.dumps({"repeat": repeat, "requests": counts, "seconds": seconds,
                              "combined_tok_s": sum(r["output_tokens"] for r in counts) / seconds}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="base URL of an isolated two-slot test server")
    parser.add_argument("model", help="served alias")
    parser.add_argument("prompts", type=Path, nargs=2, help="two different UTF-8 text files")
    args = parser.parse_args()
    texts = [p.read_text(encoding="utf-8") for p in args.prompts]
    if not all(t.strip() for t in texts) or texts[0] == texts[1]:
        parser.error("provide two distinct, nonempty prompts")
    measure(args.base.rstrip("/"), args.model, texts)
