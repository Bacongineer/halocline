#!/usr/bin/env python3
"""Build a stock `_logits_` KLD base from per-chunk fp32 logit dumps.

Inputs:
  chunks-dir/chunk-XXX.ids  512 comma-separated token ids per chunk
  raw-dir/chunk-XXX.f32     generate --diag-serial-prompt --diag-logits output: 512 x n_vocab fp32 rows
Writes the llama.cpp KL base layout with rows 256..510 scored (255 rows per chunk).
"""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np


def nearest_int_u16(x):
    # llama.cpp nearest_int: add 2^23 + 2^22 in float32, then read the low mantissa bits
    val = (x.astype(np.float32) + np.float32(12582912.0)).astype(np.float32)
    bits = val.view(np.int32)
    return ((bits & 0x007FFFFF) - 0x00400000).astype(np.uint16)


def quant_row(logits, n_vocab):
    x = np.asarray(logits, dtype=np.float32)
    max_logit = np.float32(x.max())
    min_logit = np.float32(x.min())
    floor = np.float32(max_logit - np.float32(16.0))
    if min_logit < floor:
        min_logit = floor
    ex = np.exp((x - max_logit).astype(np.float32), dtype=np.float32)
    sum_exp = float(np.sum(ex, dtype=np.float64))
    log_sum_exp = np.float32(np.log(sum_exp))
    min_log_prob = np.float32(np.float32(min_logit - max_logit) - log_sum_exp)
    scale = np.float32((max_logit - min_logit) / np.float32(65535.0))
    if scale != 0:
        inv = np.float32(np.float32(1.0) / scale)
        q = np.zeros(n_vocab, dtype=np.uint16)
        keep = x > min_logit
        q[keep] = nearest_int_u16(inv * (x[keep] - min_logit))
    else:
        q = np.zeros(n_vocab, dtype=np.uint16)
    return scale, min_log_prob, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-vocab", type=int, default=262144)
    ap.add_argument("--first", type=int, default=256)
    a = ap.parse_args()
    cd = Path(a.chunks_dir)
    rd = Path(a.raw_dir)
    meta = json.loads((cd / "chunks.json").read_text())
    n_ctx, n_chunk, first = 512, int(meta["n_chunk"]), a.first
    n_vocab = a.n_vocab
    chunks = []
    for k in range(n_chunk):
        ids = [int(v) for v in (cd / f"chunk-{k:03d}.ids").read_text().strip().split(",")]
        if len(ids) != n_ctx:
            raise SystemExit(f"chunk {k}: {len(ids)} ids, expected {n_ctx}")
        chunks.append(ids)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b"_logits_")
        f.write(struct.pack("<Iii", n_ctx, n_vocab, n_chunk))
        flat = np.asarray(chunks, dtype=np.int32).reshape(-1)
        f.write(flat.tobytes())
        for k in range(n_chunk):
            raw = rd / f"chunk-{k:03d}.f32"
            want = n_ctx * n_vocab * 4
            got = raw.stat().st_size if raw.exists() else -1
            if got != want:
                raise SystemExit(f"{raw}: size {got}, expected {want}")
            arr = np.memmap(raw, dtype=np.float32, mode="r", shape=(n_ctx, n_vocab))
            for pos in range(first, n_ctx - 1):
                scale, min_lp, q = quant_row(arr[pos], n_vocab)
                f.write(struct.pack("<ff", float(scale), float(min_lp)))
                f.write(q.tobytes())
            print(f"chunk {k + 1}/{n_chunk} rows {first}..{n_ctx - 2}", flush=True)
    os.replace(tmp, out)
    print(f"wrote {out} {out.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
