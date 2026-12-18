#!/usr/bin/env python3
"""Build a stock llama.cpp `_logits_` KLD base from per-chunk fp32 logit dumps.

Inputs:
  chunks-dir/chunks.json     n_ctx 512, n_chunk 100, first 256 (or a synthetic fixture)
  chunks-dir/chunk-XXX.ids   n_ctx comma/space-separated token ids per chunk
  raw-dir/chunk-XXX.f32      generate --diag-serial-prompt --diag-logits output:
                             n_ctx x n_vocab fp32 rows, little-endian
Writes the llama.cpp KL-divergence base layout:
  magic "_logits_" | u32 n_ctx | i32 n_vocab | i32 n_chunk
  int32 tokens[n_chunk][n_ctx]
  per chunk: rows first .. n_ctx-2 (n_ctx-1-first rows), each:
    float32 scale, float32 min_log_prob, then n_vocab uint16 quantized log-probs,
    padded to an even uint16 count (row_u16 = 2*((n_vocab+1)//2) + 4; row bytes = 2*row_u16).
The arithmetic matches llama.cpp tools/perplexity/perplexity.cpp log_softmax(): max/min of fp32
logits, min clamped to max-16, double sum of expf(logit-max), log_sum_exp float, scale =
(max-min)/65535, min_log_prob = min-max-log_sum_exp, nearest_int via the float add-const trick.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"_logits_"


def nearest_int_u16(x):
    """llama.cpp nearest_int: add 2^23 + 2^22 in float32 and read the low 23 mantissa bits minus 2^22."""
    val = (x.astype(np.float32) + np.float32(12582912.0)).astype(np.float32)
    bits = val.view(np.int32)
    return ((bits & 0x007FFFFF) - 0x00400000).astype(np.uint16)


def quant_row(logits, n_vocab):
    """(scale, min_log_prob, q[n_vocab] uint16): the exact llama-perplexity row quantization."""
    x = np.asarray(logits, dtype=np.float32)
    if x.size != n_vocab:
        raise ValueError(f"logit row has {x.size} values, expected {n_vocab}")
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
    q = np.zeros(n_vocab, dtype=np.uint16)
    if scale != 0:
        inv = np.float32(np.float32(1.0) / scale)
        keep = x > min_logit
        q[keep] = nearest_int_u16(inv * (x[keep] - min_logit))
    return scale, min_log_prob, q


def row_bytes(n_vocab: int) -> int:
    return 2 * (2 * ((n_vocab + 1) // 2) + 4)


def base_bytes(n_ctx: int, n_vocab: int, n_chunk: int, first: int) -> int:
    return 20 + 4 * n_ctx * n_chunk + n_chunk * (n_ctx - 1 - first) * row_bytes(n_vocab)


def read_chunks(chunks_dir: Path, n_chunk: int, n_ctx: int):
    chunks = []
    for k in range(n_chunk):
        p = chunks_dir / f"chunk-{k:03d}.ids"
        if not p.is_file():
            raise SystemExit(f"missing chunk id file: {p}")
        raw = p.read_text(encoding="utf-8").replace(",", " ").split()
        ids = [int(v) for v in raw]
        if len(ids) != n_ctx:
            raise SystemExit(f"chunk {k}: {len(ids)} ids, expected {n_ctx}")
        chunks.append(ids)
    return chunks


def build(chunks_dir: str, raw_dir: str, out_path: str, n_vocab: int = 262144,
          first: int | None = None, verbose: bool = True) -> Path:
    cd, rd = Path(chunks_dir), Path(raw_dir)
    meta_path = cd / "chunks.json"
    if not meta_path.is_file():
        raise SystemExit(f"missing {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_ctx = int(meta.get("n_ctx", 512))
    n_chunk = int(meta.get("n_chunk", 100))
    if first is None:
        first = int(meta.get("first", n_ctx // 2))
    if n_ctx < 4 or n_chunk < 1 or not (1 <= first <= n_ctx - 2):
        raise SystemExit(f"bad geometry n_ctx={n_ctx} n_chunk={n_chunk} first={first}")
    if "n_vocab" in meta and int(meta["n_vocab"]) != n_vocab:
        raise SystemExit(f"chunks.json n_vocab {meta['n_vocab']} != --n-vocab {n_vocab}")
    chunks = read_chunks(cd, n_chunk, n_ctx)
    if "chunk0_head" in meta and chunks[0][:len(meta["chunk0_head"])] != [int(x) for x in meta["chunk0_head"]]:
        raise SystemExit("chunk-000.ids does not start with chunks.json chunk0_head")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    rb = row_bytes(n_vocab)
    q_padded_count = rb // 2 - 4
    want_raw = n_ctx * n_vocab * 4
    rows_per_chunk = n_ctx - 1 - first
    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<Iii", n_ctx, n_vocab, n_chunk))
            f.write(np.asarray(chunks, dtype="<i4").reshape(-1).tobytes())
            for k in range(n_chunk):
                raw = rd / f"chunk-{k:03d}.f32"
                got = raw.stat().st_size if raw.is_file() else -1
                if got != want_raw:
                    raise SystemExit(f"{raw}: size {got}, expected {want_raw} ({n_ctx} rows x {n_vocab} fp32)")
                arr = np.memmap(raw, dtype="<f4", mode="r", shape=(n_ctx, n_vocab))
                for pos in range(first, n_ctx - 1):
                    scale, min_lp, q = quant_row(arr[pos], n_vocab)
                    f.write(struct.pack("<ff", float(scale), float(min_lp)))
                    if q_padded_count == n_vocab:
                        f.write(q.tobytes())
                    else:
                        padded = np.zeros(q_padded_count, dtype=np.uint16)
                        padded[:n_vocab] = q
                        f.write(padded.tobytes())
                del arr
                if verbose:
                    print(f"chunk {k + 1}/{n_chunk} rows {first}..{n_ctx - 2}", flush=True)
            f.flush()
            os.fsync(f.fileno())
        want = base_bytes(n_ctx, n_vocab, n_chunk, first)
        if tmp.stat().st_size != want:
            raise SystemExit(f"internal error: wrote {tmp.stat().st_size} bytes, expected {want}")
        os.replace(tmp, out)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    if verbose:
        print(f"wrote {out} {out.stat().st_size} bytes ({n_chunk} chunks, {rows_per_chunk} rows/chunk)", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-vocab", type=int, default=262144)
    ap.add_argument("--first", type=int, default=None)
    a = ap.parse_args(argv)
    build(a.chunks_dir, a.raw_dir, a.out, a.n_vocab, a.first)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
