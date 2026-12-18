#!/usr/bin/env python3
"""Generate the frozen Mistral 5 Nano self-reference KLD base, resumable per chunk.

For each chunk k of `chunks-dir/chunk-XXX.ids` (n_ctx ids, default 512) this runs the control engine:
    ENGINE --model PACK --tokens-file CHUNK.ids --max-new 1 --max-context 1024 \
        --diag-serial-prompt --diag-logits RAW/chunk-XXX.f32.part --gpu 0
and atomically publishes RAW/chunk-XXX.f32 once it has exactly n_ctx*n_vocab*4 bytes.  Chunks whose
RAW/chunk-XXX.f32 already has that size are skipped, so an interrupted run resumes.  Every chunk's
stdout/stderr and exact command go to RAW/chunk-XXX.log; partial files are `.part` and never count as
done.  When all chunks are present the script builds the stock `_logits_` base with kld_from_logits.py
and checks it with tools/depth_kld/depth_kld.py check.

Defaults are the 2026-12-17 aphotic live configuration:
  chunks-dir /mnt/models/halocline/kld-bases/mistral5
  raw-dir    /mnt/models/halocline/kld-bases/mistral5/raw-100
  base-out   /mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld
  engine     /home/tcrypt/halocline/releases/halo-mistral-538cc49/bin/halocline
  model      /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo
  expected engine sha256 8e65cc0410da0ece9815d5eeeb35db7cc7e0e3755e4b5517bd2ca358f787070a

Never deletes raw logits or logs.  A wrong-size existing raw file is renamed `.bad-<time>` before retry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import kld_from_logits as K  # noqa: E402

CONTROL_ENGINE = "/home/tcrypt/halocline/releases/halo-mistral-538cc49/bin/halocline"
CONTROL_SHA256 = "8e65cc0410da0ece9815d5eeeb35db7cc7e0e3755e4b5517bd2ca358f787070a"
DEFAULT_MODEL = "/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo"
DEFAULT_CHUNKS = "/mnt/models/halocline/kld-bases/mistral5"
DEFAULT_RAW = "/mnt/models/halocline/kld-bases/mistral5/raw-100"
DEFAULT_BASE = "/mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld"
DEFAULT_MANIFEST = "/mnt/models/halocline/kld-bases/mistral5/raw-100/manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_chunks(chunks_dir: Path, n_vocab: int, first: int | None):
    meta_path = chunks_dir / "chunks.json"
    if not meta_path.is_file():
        raise SystemExit(f"missing {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_ctx = int(meta.get("n_ctx", 512))
    n_chunk = int(meta.get("n_chunk", 100))
    if first is None:
        first = int(meta.get("first", n_ctx // 2))
    if n_ctx < 4 or n_chunk < 1 or not (1 <= first <= n_ctx - 2):
        raise SystemExit(f"bad chunk geometry: n_ctx={n_ctx} n_chunk={n_chunk} first={first}")
    if "n_vocab" in meta and int(meta["n_vocab"]) != n_vocab:
        raise SystemExit(f"chunks.json n_vocab {meta['n_vocab']} != --n-vocab {n_vocab}")
    chunks = []
    for k in range(n_chunk):
        p = chunks_dir / f"chunk-{k:03d}.ids"
        if not p.is_file():
            raise SystemExit(f"missing {p}")
        vals = p.read_text(encoding="utf-8").replace(",", " ").split()
        ids = [int(v) for v in vals]
        if len(ids) != n_ctx:
            raise SystemExit(f"{p}: {len(ids)} ids, expected {n_ctx}")
        for i, t in enumerate(ids):
            if not 0 <= t < n_vocab:
                raise SystemExit(f"{p}: token {i} id {t} outside 0..{n_vocab - 1}")
        chunks.append(ids)
    head = meta.get("chunk0_head")
    if head is not None and chunks[0][:len(head)] != [int(x) for x in head]:
        raise SystemExit("chunk-000.ids does not match chunks.json chunk0_head")
    return meta, n_ctx, n_chunk, first, chunks


def publish(src: Path, dst: Path):
    fd = os.open(src, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(src, dst)


def run_chunk(engine: Path, model: Path, ids_path: Path, raw: Path, log_path: Path, args) -> tuple[bool, float, str]:
    """Run one chunk. Returns (ok, elapsed_s, reason). Logs are appended and never deleted."""
    part = raw.with_name(raw.name + ".part")
    cmd = [str(engine), "--model", str(model), "--tokens-file", str(ids_path),
           "--max-new", "1", "--max-context", "1024", "--diag-serial-prompt",
           "--diag-logits", str(part), "--gpu", str(args.gpu)] + list(args.engine_arg)
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} attempt ===\n")
        log.write("cmd: " + " ".join(cmd) + "\n")
        log.flush()
        try:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -999
            log.write(f"TIMEOUT after {args.timeout} s\n")
    elapsed = time.time() - t0
    if rc != 0:
        return False, elapsed, f"exit {rc}"
    if not part.is_file():
        return False, elapsed, "no logits file written"
    got = part.stat().st_size
    if got != args._want_raw:
        return False, elapsed, f"logits size {got}, expected {args._want_raw}"
    publish(part, raw)
    return True, elapsed, "ok"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=CONTROL_ENGINE, help="control engine binary")
    ap.add_argument("--expected-engine-sha256", default=CONTROL_SHA256,
                    help="required sha256 of --engine (empty: do not check)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--chunks-dir", default=DEFAULT_CHUNKS)
    ap.add_argument("--raw-dir", default=DEFAULT_RAW)
    ap.add_argument("--base-out", default=DEFAULT_BASE)
    ap.add_argument("--manifest", default=None, help=f"default <raw-dir>/manifest.json")
    ap.add_argument("--n-vocab", type=int, default=262144)
    ap.add_argument("--first", type=int, default=None, help="scored row start (default chunks.json first=256)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None, help="exclusive chunk end (default all chunks)")
    ap.add_argument("--retries", type=int, default=2, help="extra attempts after the first failure (default 2)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds per chunk attempt")
    ap.add_argument("--engine-arg", action="append", default=[], help="extra engine argument (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs and print the plan; run nothing")
    ap.add_argument("--no-convert", action="store_true", help="only generate raw chunks; do not build/check the base")
    ap.add_argument("--no-check", action="store_true", help="skip the depth_kld.py check after conversion")
    a = ap.parse_args(argv)

    engine = Path(a.engine)
    model = Path(a.model)
    chunks_dir = Path(a.chunks_dir)
    raw_dir = Path(a.raw_dir)
    base_out = Path(a.base_out)
    manifest_path = Path(a.manifest) if a.manifest else raw_dir / "manifest.json"
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise SystemExit(f"engine binary is missing or not executable: {engine}")
    if not model.is_file():
        raise SystemExit(f"model pack is missing: {model}")
    engine_sha = sha256_file(engine)
    if a.expected_engine_sha256 and engine_sha != a.expected_engine_sha256:
        raise SystemExit(f"engine sha256 {engine_sha} != expected {a.expected_engine_sha256}")
    meta, n_ctx, n_chunk, first, chunks = load_chunks(chunks_dir, a.n_vocab, a.first)
    end = n_chunk if a.end is None else min(a.end, n_chunk)
    if not (0 <= a.start <= end):
        raise SystemExit(f"bad chunk range {a.start}..{end} for {n_chunk} chunks")
    want_raw = n_ctx * a.n_vocab * 4
    a._want_raw = want_raw
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"engine {engine} sha256 {engine_sha}", flush=True)
    print(f"model {model} ({model.stat().st_size} bytes)", flush=True)
    print(f"chunks {n_chunk} n_ctx {n_ctx} first {first} rows/chunk {n_ctx - 1 - first} "
          f"range {a.start}..{end - 1} raw {want_raw} bytes/chunk -> {raw_dir}", flush=True)
    print(f"base expected header _logits_ + n_ctx {n_ctx} + n_vocab {a.n_vocab} + n_chunk {n_chunk}; "
          f"size {K.base_bytes(n_ctx, a.n_vocab, n_chunk, first)} bytes -> {base_out}", flush=True)

    state = {
        "engine": str(engine), "engine_sha256": engine_sha, "model": str(model),
        "model_size": model.stat().st_size, "chunks_dir": str(chunks_dir),
        "raw_dir": str(raw_dir), "base_out": str(base_out), "n_ctx": n_ctx, "n_vocab": a.n_vocab,
        "n_chunk": n_chunk, "first": first, "raw_bytes": want_raw,
        "base_bytes": K.base_bytes(n_ctx, a.n_vocab, n_chunk, first),
        "chunks": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if a.dry_run:
        print("dry run: validated inputs; nothing run", flush=True)
        return 0
    generated = skipped = 0
    for k in range(a.start, end):
        raw = raw_dir / f"chunk-{k:03d}.f32"
        ids_path = chunks_dir / f"chunk-{k:03d}.ids"
        log_path = raw_dir / f"chunk-{k:03d}.log"
        entry = {"chunk": k, "raw": str(raw), "size": want_raw}
        if raw.is_file() and raw.stat().st_size == want_raw:
            entry["status"] = "skipped"
            skipped += 1
            state["chunks"][str(k)] = entry
            print(f"chunk {k:03d}: present {want_raw} bytes, skipped", flush=True)
            continue
        if raw.exists():   # wrong size: keep it beside as .bad-<time>
            bad = raw.with_name(f"{raw.name}.bad-{time.strftime('%Y%m%dT%H%M%S')}")
            os.replace(raw, bad)
            entry["bad_renamed_to"] = str(bad)
            print(f"chunk {k:03d}: existing raw had wrong size; kept as {bad}", flush=True)
        ok = False
        last = ""
        for attempt in range(a.retries + 1):
            print(f"chunk {k:03d}: attempt {attempt + 1}/{a.retries + 1} ...", flush=True)
            ok, elapsed, last = run_chunk(engine, model, ids_path, raw, log_path, a)
            entry.update({"attempts": attempt + 1, "elapsed_s": round(elapsed, 2), "result": last})
            if ok:
                break
            print(f"chunk {k:03d}: attempt failed ({last}); see {log_path}", flush=True)
        if not ok:
            entry["status"] = "failed"
            state["chunks"][str(k)] = entry
            state["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            manifest_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
            raise SystemExit(f"chunk {k:03d} failed after {a.retries + 1} attempts: {last}")
        entry["status"] = "generated"
        entry["sha256"] = sha256_file(raw)
        state["chunks"][str(k)] = entry
        manifest_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
        generated += 1
        print(f"chunk {k:03d}: done in {elapsed:.1f} s, {raw.stat().st_size} bytes, sha256 {entry['sha256']}", flush=True)
    state["finished_raw"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"raw chunks: {generated} generated, {skipped} skipped (range {a.start}..{end - 1})", flush=True)
    if a.no_convert:
        manifest_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
        return 0
    # Base conversion needs every chunk 0..n_chunk-1.
    missing = [k for k in range(n_chunk) if not (raw_dir / f"chunk-{k:03d}.f32").is_file()
               or (raw_dir / f"chunk-{k:03d}.f32").stat().st_size != want_raw]
    if missing:
        manifest_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
        raise SystemExit(f"cannot build base: {len(missing)} chunks missing/wrong: {missing[:5]}")
    t0 = time.time()
    K.build(str(chunks_dir), str(raw_dir), str(base_out), a.n_vocab, first)
    state["base"] = {"path": str(base_out), "bytes": base_out.stat().st_size,
                     "sha256": sha256_file(base_out), "convert_s": round(time.time() - t0, 1)}
    if base_out.stat().st_size != state["base_bytes"]:
        raise SystemExit(f"base size {base_out.stat().st_size} != expected {state['base_bytes']}")
    if not a.no_check:
        checker = ROOT / "tools" / "depth_kld" / "depth_kld.py"
        if checker.is_file():
            r = subprocess.run([sys.executable, str(checker), "check", str(base_out)],
                               capture_output=True, text=True)
            (raw_dir / "base-check.log").write_text(r.stdout + r.stderr, encoding="utf-8")
            print(r.stdout, end="")
            if r.returncode != 0:
                state["base"]["check"] = "FAILED"
                manifest_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
                raise SystemExit(f"depth_kld.py check failed (exit {r.returncode})")
            state["base"]["check"] = "ok"
        else:
            print(f"note: {checker} not found; skipped depth_kld check (header/size verified)", flush=True)
    state["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    print(f"base {base_out} {state['base']['bytes']} bytes sha256 {state['base']['sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
