#!/usr/bin/env python3
"""Convert the Mistral 5 Nano Preview safetensors checkpoint into a text-only .halo pack.

    python3 tools/convert/mistral5.py --checkpoint DIR --out PACK.halo [--name NAME] [--force]
    python3 tools/convert/mistral5.py --verify PACK.halo

The pack keeps every non-vision, non-expert tensor as stored (BF16/F32) in the `gguf` section,
and the 28 MoE layers' plus the MTP layer's routed experts as MXFP4 blobs in `experts` in
block order followed by the MTP layer:

    blob (3,342,336 bytes) = w1 codes (4096x384) | w1 scales (4096x24)
                           | w2 codes (768x2048) | w2 scales (768x128)

The checkpoint's per-expert tensors are streamed into those blobs; nibble order and scales stay
unchanged.  The vision tower is skipped (text-only pack; a later converter can add it).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from model_file import ModelWriter, ModelFile  # noqa: E402

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
BLOB_BYTES = 3342336
N_EXPERT = 512
VISION_PREFIXES = ("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.",
                   "image_tokens_fake_quantizer")
EXPERT_RE = re.compile(r"^(layers\.(\d+)|mtp_layers\.0)\.experts\.(\d+)\.(w1\.weight|w1\.weight_scale|w2\.weight|w2\.weight_scale)$")
GGML = {"BF16": 30, "F32": 0, "F16": 1, "U8": 24}


def die(msg: str) -> None:
    raise SystemExit(f"mistral5: {msg}")


def moe_blocks() -> list[int]:
    """Sublayer indices of the 28 MoE blocks, in block order."""
    out = []
    i = 0
    while i < len(PATTERN):
        mix = PATTERN[i]
        if mix not in "M*":
            die(f"bad pattern at {i}")
        if i + 1 < len(PATTERN) and PATTERN[i + 1] == "E":
            out.append(i)
        i += 2 if i + 1 < len(PATTERN) and PATTERN[i + 1] in "-E" else 1
    if len(out) != 28:
        die(f"pattern yields {len(out)} MoE layers, expected 28")
    return out


def read_safetensors_header(path: Path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > (64 << 20):
            die(f"{path}: implausible safetensors header size {n}")
        hdr = json.loads(f.read(n).decode("utf-8"))
    data_start = 8 + n
    out = {}
    for name, v in hdr.items():
        if name == "__metadata__":
            continue
        begin, end = v["data_offsets"]
        out[name] = (v["dtype"], [int(x) for x in v["shape"]], data_start + begin, end - begin)
    return out


def byte_to_unicode() -> dict[int, str]:
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def build_tokenizer_sections(ckpt: Path, out_dir: Path) -> dict:
    """Write tokenizer files the server and engine can discover; return summary."""
    tekken = ckpt / "tekken.json"
    raw = tekken.read_bytes()
    d = json.loads(raw.decode("utf-8"))
    vocab = d["vocab"]
    specials = d["special_tokens"]
    n_vocab = 1000 + len(vocab)
    if n_vocab != 262144:
        die(f"unexpected vocab size {n_vocab}")
    b2u = byte_to_unicode()
    tokens: list[str | None] = [None] * n_vocab
    types = [1] * n_vocab
    for s in specials:
        rid = int(s["rank"])
        tokens[rid] = s["token_str"]
        types[rid] = 3
    for v in vocab:
        rid = int(v["rank"])
        tid = 1000 + rid
        tb = base64.b64decode(v["token_bytes"])
        tokens[tid] = "".join(b2u[b] for b in tb)
    if any(t is None for t in tokens):
        die("tokenizer vocabulary has holes")
    vocab_json = {t: i for i, t in enumerate(tokens)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_text(json.dumps(vocab_json, ensure_ascii=False), encoding="utf-8")
    (out_dir / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    # merges.txt is a placeholder until the Tekken path is wired; the raw tekken.json carries the ranks
    (out_dir / "merges.txt").write_text("", encoding="utf-8")
    cfg = {"model": "tekken", "pre": "mistral", "vocab_size": n_vocab, "version": d.get("config", {}).get("version"),
           "pattern": d.get("config", {}).get("pattern"), "n_special": len(specials),
           "special_ids": {s["token_str"]: int(s["rank"]) for s in specials if len(s["token_str"]) <= 32}}
    (out_dir / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "tekken.json").write_bytes(raw)
    # A minimal chat template placeholder; the server's Mistral dialect renders the v15 prompt itself.
    (out_dir / "chat_template.jinja").write_text("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}", encoding="utf-8")
    return {"vocab": n_vocab, "special": len(specials), "tekken_bytes": len(raw)}


def convert(args) -> None:
    ckpt = Path(args.checkpoint)
    out = Path(args.out)
    if not ckpt.is_dir():
        die(f"missing checkpoint directory {ckpt}")
    if out.exists() and not args.force:
        die(f"{out} exists (use --force to overwrite)")
    idx_path = ckpt / "consolidated.safetensors.index.json"
    if not idx_path.is_file():
        die(f"missing {idx_path}")
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = index["weight_map"]
    shard_names = sorted(set(wm.values()))
    shards = {}
    headers = {}
    for s in shard_names:
        p = ckpt / s
        if not p.is_file():
            die(f"missing shard {p}")
        h = read_safetensors_header(p)
        headers[s] = h
        if len(h) == 0:
            die(f"{p}: empty header")
        for name in h:
            if name not in wm:
                die(f"{s}: tensor {name} not in the index")
    for name, s in wm.items():
        if name not in headers[s]:
            die(f"{s}: index tensor {name} is missing from the shard")
    total_src = sum(v[3] for h in headers.values() for v in h.values())
    print(f"sources: {len(shards)} shards, {len(wm)} tensors, {total_src / (1 << 30):.2f} GiB payload", flush=True)

    # classify tensors
    kept = []
    experts_by_layer: dict[int, dict[int, dict[str, tuple[str, int, int]]]] = {}
    expert_layer_map = {sub: li for li, sub in enumerate(moe_blocks())}
    expert_layer_map[-1] = 28  # MTP layer
    skipped_vision = 0
    n_qscale = 0
    for name, shard in wm.items():
        if name.startswith(VISION_PREFIXES):
            skipped_vision += 1
            continue
        dtype, shape, off, nbytes = headers[shard][name]
        m = EXPERT_RE.match(name)
        if m:
            key = int(m.group(2)) if m.group(2) is not None else -1
            if key not in expert_layer_map:
                die(f"unexpected expert layer in {name}")
            li = expert_layer_map[key]
            e = int(m.group(3))
            sub = m.group(4)
            experts_by_layer.setdefault(li, {}).setdefault(e, {})[sub] = (shard, off, nbytes)
            continue
        if dtype not in ("BF16", "F32"):
            die(f"{name}: unsupported stored dtype {dtype}")
        if name.endswith(".qscale_weight"):
            n_qscale += 1
        kept.append((name, shard, dtype, shape, off, nbytes))
    kept.sort(key=lambda x: x[0])
    print(f"kept {len(kept)} trunk/MTP tensors ({n_qscale} qscale), skipped {skipped_vision} vision tensors", flush=True)
    if len(experts_by_layer) != 29:
        die(f"found {len(experts_by_layer)} expert layers, expected 29")
    for li in range(29):
        if len(experts_by_layer.get(li, {})) != N_EXPERT:
            die(f"expert layer {li}: {len(experts_by_layer.get(li, {}))} experts, expected {N_EXPERT}")
    for li in range(29):
        for e in range(N_EXPERT):
            if set(experts_by_layer[li][e]) != {"w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"}:
                die(f"expert layer {li} expert {e}: incomplete tensors")
    want_sizes = {"w1.weight": 4096 * 384, "w1.weight_scale": 4096 * 24, "w2.weight": 768 * 2048, "w2.weight_scale": 768 * 128}
    for li in range(29):
        for e in range(N_EXPERT):
            for sub, sz in want_sizes.items():
                if experts_by_layer[li][e][sub][2] != sz:
                    die(f"expert layer {li} expert {e} {sub}: {experts_by_layer[li][e][sub][2]} bytes, expected {sz}")

    partial = Path(str(out) + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    if partial.exists():
        partial.unlink()
    t0 = time.time()
    maps = {}
    fds = {}
    for s in shard_names:
        f = (ckpt / s).open("rb")
        fds[s] = f
        maps[s] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        w = ModelWriter(str(partial))
        # tokenizer
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "tokenizer"
            tok_summary = build_tokenizer_sections(ckpt, tdir)
            for p in sorted(tdir.iterdir()):
                w.add_file(f"tokenizer/{p.name}", str(p))
        # experts: stream 29 x 512 blobs
        progress = {"next": 0}

        def expert_chunks():
            for li in range(29):
                if li in (0, 7, 14, 21, 28):
                    print(f"  experts layer {li}/28 at {time.time() - t0:.0f}s", flush=True)
                for e in range(N_EXPERT):
                    for sub in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                        shard, off, n = experts_by_layer[li][e][sub]
                        # yield in 1 MiB pieces to keep temporary copies small
                        pos = off
                        left = n
                        mm = maps[shard]
                        while left > 0:
                            k = min(1 << 20, left)
                            yield mm[pos:pos + k]
                            pos += k
                            left -= k

        exp_bytes = w.add_chunks("experts", expert_chunks())
        if exp_bytes != 29 * N_EXPERT * BLOB_BYTES:
            die(f"experts section is {exp_bytes} bytes, expected {29 * N_EXPERT * BLOB_BYTES}")
        layout = {
            "version": 1,
            "blob_bytes": BLOB_BYTES,
            "n_layers": 29,
            "n_expert": N_EXPERT,
            "blob_order": ["w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"],
            "layers": [
                {"index": li, "kind": "moe" if li < 28 else "mtp",
                 "sublayer": moe_blocks()[li] if li < 28 else 0,
                 "offset": li * N_EXPERT * BLOB_BYTES}
                for li in range(29)
            ],
        }
        w.add_bytes("experts.layout", json.dumps(layout, separators=(",", ":")).encode("utf-8"))
        # trunk + MTP non-expert tensors in gguf
        parts = []
        tens = {}
        names = [x[0] for x in kept]
        by_name = {x[0]: x for x in kept}
        for name in names:
            _, shard, dtype, shape, off, nbytes = by_name[name]
            parts.append((str(ckpt / shard), off, nbytes))
        t1 = time.time()
        offs = w.add_parts("gguf", parts, 4096)
        for name, off in zip(names, offs):
            _, shard, dtype, shape, _, nbytes = by_name[name]
            tens[name] = {"type": dtype, "type_id": GGML[dtype], "shape": list(reversed(shape)), "bytes": nbytes,
                          "offset": off}
        print(f"  gguf {sum(x[5] for x in kept) / (1 << 30):.2f} GiB in {time.time() - t1:.0f}s", flush=True)
        name = args.name or "Mistral-5-Nano-95B-A7B-Preview"
        gguf_kv = {
            "general.architecture": "mistral5",
            "general.name": name,
            "general.file_type": 0,
            "general.sampling.temp": 1.0,
            "general.sampling.top_p": 1.0,
            "general.sampling.min_p": 0.005,
            "mistral5.block_count": 40,
            "mistral5.expert_count": 512,
            "mistral5.context_length": 1048576,
        }
        sources = []
        for s in shard_names:
            p = ckpt / s
            h = hashlib.sha256()
            with p.open("rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            sources.append({"path": s, "size": p.stat().st_size, "sha256": h.hexdigest()})
        meta = {
            "format": "halo",
            "version": 2,
            "arch": "mistral5",
            "name": name,
            "converter": {"tool": "tools/convert/mistral5.py"},
            "sources": sources,
            "gguf_kv": gguf_kv,
            "tensors": tens,
            "license": "Mistral 5 Ecosystem Open-Weight License",
            "checkpoint": {"revision": "9cd610c3f4de49ebdaed5ca745acee74757713d6",
                           "source": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "vision": "skipped (text-only pack)"},
            "tokenizer": tok_summary,
            "experts": {"blob_bytes": BLOB_BYTES, "layers": 29, "experts": N_EXPERT,
                        "order": "28 MoE blocks in block order, then MTP layer 0",
                        "blob_order": layout["blob_order"]},
        }
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        os.replace(partial, out)
        print(f"done: {out.stat().st_size / (1 << 30):.3f} GiB in {time.time() - t0:.1f}s", flush=True)
    finally:
        for mm in maps.values():
            mm.close()
        for f in fds.values():
            f.close()


def verify(path: Path) -> None:
    mf = ModelFile(str(path))
    ok = True
    for name in mf.names():
        good = mf.verify(name)
        print(f"{'OK ' if good else 'BAD'} {name} {mf.sections[name][2]} bytes")
        ok = ok and good
    meta = json.loads(mf.read("meta"))
    print("arch:", meta.get("arch"), "name:", meta.get("name"))
    print("tensors:", len(meta.get("tensors", {})), "sections:", len(mf.names()))
    if not ok:
        die("section verification failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--out")
    ap.add_argument("--name")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify")
    a = ap.parse_args()
    if a.verify:
        verify(Path(a.verify))
        return
    if not a.checkpoint or not a.out:
        ap.error("--checkpoint and --out are required unless --verify is used")
    convert(a)


if __name__ == "__main__":
    main()
