#!/usr/bin/env python3
"""Write a random-weight qwen4exp GGUF of another shape, to run the engine against llama.cpp before real weights exist.

The tensors and metadata come from a shipped qwen4exp pack (its meta section's tensor table and GGUF keys, the
tokenizer included), every width scaled to the target shape; the routed experts, which a pack keeps in its own
section, are added from llama.cpp's names. The weights are random (fixed seed) with fan-in scaling, so activations
stay in range through all the layers. The output is F32/F16; quantize it with llama.cpp's llama-quantize to the types
under test, convert it with tools/convert/convert.py, and score the pack with tools/ppl_gate.py against
`llama-perplexity --kl-divergence-base` run on the same GGUF.

  python3 tools/synth_qwen4exp.py --pack SHIPPED.halo --gguf-py LLAMA_CPP/gguf-py --out a3b.gguf \\
      [--shape a3b] [--experts 16] [--ple-vocab 2003] [--seed 7]

Shapes: a3b (docs/qwen4-a3b.md: n_embd 2048, 40 layers, 256 experts x 512 of which --experts are kept, top 8,
16 query heads, 32 GDN value heads, gated-residual rank 256, PLE heads of 128).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model_file import ModelFile  # noqa: E402

# Flash-Next width -> target width, per shape. 512 is not mapped: it is both the expert count (ffn_gate_inp) and the
# K/V and indexer widths (2 x 256, 4 x 128), which every shape keeps; ffn_gate_inp is sized from the expert count.
SHAPES = {
    "a3b": {
        "dims": {2560: 2048, 10240: 8192, 6144: 4096, 12288: 8192, 320: 256, 640: 512, 48: 32, 160: 128},
        "kv": {
            "qwen4exp.block_count": 40,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.hyper_connection.low_rank": 256,
            "qwen4exp.embedding_length_per_layer_input": 128,
        },
        "layers": 40,
    },
}
SRC_LAYERS = 48
U64_ARRAYS = {"qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes"}
F32_KEYS = {"qwen4exp.rope.freq_base", "qwen4exp.attention.layer_norm_rms_epsilon", "general.sampling.top_p",
            "general.sampling.temp"}
DROP = re.compile(r"^(split\.|quantize\.|general\.(quantized_by|repo_url|tags|file_type|quantization_version))")
LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def is_qsa(layer: int) -> bool:
    return layer % 4 == 3


def scaled(shape: list[int], name: str, dims: dict[int, int], n_expert: int, ple_rows: int) -> list[int]:
    if name.endswith("ffn_gate_inp.weight"):
        return [dims.get(shape[0], shape[0]), n_expert]
    if name == "per_layer_token_embd.weight":
        return [dims.get(shape[0], shape[0]), ple_rows]
    return [dims.get(d, d) for d in shape]


def init(name: str, shape: list[int], rng: np.random.Generator) -> np.ndarray:
    """Random weights by role; `shape` is GGUF order (ne0 first), the array is the reverse (row-major)."""
    arr_shape = tuple(reversed(shape))
    base = name.split(".", 2)[-1] if name.startswith("blk.") else name
    if re.search(r"(norm|hc_.*_norm)\.weight$", base) or base.endswith("_norm.weight"):
        return np.ones(arr_shape, np.float32)
    if base == "ssm_a":
        return -rng.uniform(0.5, 2.0, arr_shape).astype(np.float32)
    if base == "ssm_dt.bias":
        return rng.uniform(-1.0, 0.0, arr_shape).astype(np.float32)
    if "conv1d" in base:
        return (rng.standard_normal(arr_shape) * 0.3).astype(np.float32)
    fan_in = shape[0]
    # float32 throughout: a float64 scale would promote the array (NumPy 2)
    return (rng.standard_normal(arr_shape, dtype=np.float32) * np.float32(1.0 / np.sqrt(fan_in))).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True, help="a shipped qwen4exp pack: its tensor table, keys and tokenizer")
    ap.add_argument("--gguf-py", required=True, help="llama.cpp's gguf-py directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="a3b", choices=sorted(SHAPES))
    ap.add_argument("--experts", type=int, default=16, help="routed experts kept per layer (a pruned pack)")
    ap.add_argument("--ple-vocab", type=int, default=2003, help="rows of each PLE head (the shipped heads hold 20M)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.gguf_py).resolve()))
    import gguf  # noqa: E402

    sh = SHAPES[a.shape]
    dims, n_layers = sh["dims"], sh["layers"]
    meta = json.loads(ModelFile(a.pack).read("meta"))
    if meta["gguf_kv"].get("general.architecture") != "qwen4exp":
        print("the pack is not qwen4exp", file=sys.stderr)
        return 2
    # A source already at the target widths (the release's own tensor table) needs no width map; applying Flash-Next's
    # map to it would collapse widths the target keeps (12288 is both a source width here and a mapped one there).
    if meta["gguf_kv"].get("qwen4exp.embedding_length") == sh["kv"]["qwen4exp.embedding_length"]:
        dims = {}
    kv = dict(meta["gguf_kv"])
    kv.update(sh["kv"])
    kv["qwen4exp.expert_count"] = a.experts
    # the synthetic model carries no drafter layer; the release's nextn layer is not in the template's first
    # `n_layers` and must not make the converter drop a main layer
    kv["qwen4exp.nextn_predict_layers"] = 0
    if isinstance(kv.get("qwen4exp.attention.recurrent_layers"), list):
        kv["qwen4exp.attention.recurrent_layers"] = kv["qwen4exp.attention.recurrent_layers"][:n_layers]
    kv["qwen4exp.attention.compress_ratios"] = [4 if is_qsa(l) else 0 for l in range(n_layers)]
    n_heads = len(kv["qwen4exp.ple.head_vocab_sizes"])
    sizes = [a.ple_vocab + 2 * h for h in range(n_heads)]
    kv["qwen4exp.ple.head_vocab_sizes"] = sizes
    kv["qwen4exp.ple.head_offsets"] = [int(x) for x in np.cumsum([0] + sizes[:-1])]
    ple_rows = sum(sizes)
    kv["general.name"] = "synthetic qwen4exp %s (random weights)" % a.shape
    kv["general.size_label"] = "%dx%s" % (a.experts, a.shape)

    # one tensor template per (layer kind, name): GDN layer 0, the PLE layer, QSA layer 3, and the globals
    T = meta["tensors"]
    items = T.items() if isinstance(T, dict) else ((t["name"], t) for t in T)
    ple_layers = set(kv["qwen4exp.ple.layers"])
    per_kind: dict[str, dict[str, list[int]]] = {"gdn": {}, "qsa": {}, "ple": {}}
    globals_: dict[str, list[int]] = {}
    for name, t in items:
        m = LAYER_RE.match(name)
        if not m:
            globals_[name] = t["shape"]
            continue
        l, rest = int(m.group(1)), m.group(2)
        if l >= n_layers:          # a source's later layers (the release's nextn layer included) are not templates
            continue
        if rest.startswith("ple_"):
            per_kind["ple"][rest] = t["shape"]
        else:
            per_kind["qsa" if is_qsa(l) else "gdn"].setdefault(rest, t["shape"])

    n_embd, n_ff = kv["qwen4exp.embedding_length"], kv["qwen4exp.expert_feed_forward_length"]
    w = gguf.GGUFWriter(a.out, "qwen4exp")
    for k, v in kv.items():
        if DROP.match(k) or k == "general.architecture":
            continue
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, float) or k in F32_KEYS:
            w.add_float32(k, float(v))
        elif isinstance(v, int):
            w.add_uint32(k, v) if 0 <= v < 2 ** 32 else w.add_int64(k, v)
        elif isinstance(v, list):
            if k in U64_ARRAYS:
                w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
            elif v and isinstance(v[0], str):
                w.add_array(k, v)
            elif v and isinstance(v[0], float):
                w.add_key_value(k, [float(x) for x in v], gguf.GGUFValueType.ARRAY,
                                sub_type=gguf.GGUFValueType.FLOAT32)
            elif k in ("qwen4exp.rope.dimension_sections", "tokenizer.ggml.token_type"):   # int32 arrays
                w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT32)
            else:
                w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    rng = np.random.default_rng(a.seed)

    def is_f32(name: str, shape: list[int]) -> bool:
        return len(shape) == 1 or name.endswith(("ffn_gate_inp.weight", "inject.weight", "ssm_alpha.weight",
                                                 "ssm_beta.weight")) or "conv1d" in name or name.endswith("ssm_a")

    names: list[tuple[str, list[int]]] = []
    for name, shape in sorted(globals_.items()):
        names.append((name, scaled(shape, name, dims, a.experts, ple_rows)))
    for l in range(n_layers):
        kind = "qsa" if is_qsa(l) else "gdn"
        for rest, shape in sorted(per_kind[kind].items()):
            names.append(("blk.%d.%s" % (l, rest), scaled(shape, rest, dims, a.experts, ple_rows)))
        if l in ple_layers:
            for rest, shape in sorted(per_kind["ple"].items()):
                names.append(("blk.%d.%s" % (l, rest), scaled(shape, rest, dims, a.experts, ple_rows)))
        for role, shape in (("gate", [n_embd, n_ff, a.experts]), ("up", [n_embd, n_ff, a.experts]),
                            ("down", [n_ff, n_embd, a.experts])):
            names.append(("blk.%d.ffn_%s_exps.weight" % (l, role), shape))
    # streamed: the tensor table first, then each tensor as it is drawn (the whole model never sits in memory)
    for name, shape in names:
        dt = np.dtype(np.float32 if is_f32(name, shape) else np.float16)
        w.add_tensor_info(name, tuple(reversed(shape)), dt, int(np.prod(shape)) * dt.itemsize)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for name, shape in names:
        arr = init(name, shape, rng)
        w.write_tensor_data(arr if is_f32(name, shape) else arr.astype(np.float16))
    w.close()
    print("%s: %d tensors, %d layers, n_embd %d, %d experts of %d, PLE %d rows" %
          (a.out, len(names), n_layers, n_embd, a.experts, n_ff, ple_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
