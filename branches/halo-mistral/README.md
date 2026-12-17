# `branches/halo-mistral/` — Mistral 5 Nano (95B-A7B-Preview) in Halocline

Experimental text branch cut from `release/0.5.2` (2026-12-17). It is not gated and nothing here is planned to gate.

| Path | What |
|---|---|
| [`PLAN.md`](PLAN.md) | Research and plan: architecture, sources, fit, levers, corrections |
| `examples/mistral5-text.json` | Local server config (port 8100, text-only) |
| [`evals/`](evals/) | Measurements from this branch |

## Model and pack

Source: <https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>, revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`.

Text-only pack on aphotic (the vision tower is not packed yet):

    /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo

`tools/convert/mistral5.py` streams the 4 safetensors shards into:

- `gguf`: 1193 non-vision, non-expert tensors as stored (BF16/F32, including the 112 `qscale_weight` tensors), 9.61 GiB
- `experts`: 29 layers x 512 MXFP4 expert blobs of 3,342,336 bytes (28 target MoE layers in block order, then the MTP
  layer), 46.22 GiB
- `tokenizer/`: raw `tekken.json` (v15) plus `vocab.json`, `token_type.json`, `tokenizer.json`,
  `chat_template.jinja`
- `meta`, `experts.layout`

Build on omarchy (never on aphotic):

    cmake -S . -B /var/tmp/halo-mistral-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/var/tmp/halo-cuda/p135/nvidia/cu13/bin/nvcc \
      -DHALO_MODELS=mistral5 -DBUILD_TESTING=OFF
    ninja -C /var/tmp/halo-mistral-build halocline

Run on aphotic when the card is free:

    bin/halocline --serve --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
      --max-context 8192 --max-new 64 --prompt-cache 0

## What this branch builds

- `src/models/mistral5/` (`mistral5` architecture id):
  - `adapter.cpp`: validation, geometry, adapter; Mistral pre-tokenizer; text-only
  - `model.cpp`: BF16 trunk weights in VRAM, MXFP4 routed expert blobs read from the mapped `experts` section,
    one-row windows, 40-block forward (wide residual, GDP, sparse MQA + indexer, shortcut latent MoE, dense FFN)
  - `kernels/mxfp4.cu`: routed expert w1 clamped-ReLU^2 and weighted w2 sum over packed E2M1 + E8M0 blobs
  - `kernels/ops.cu`: wide residual read/write, conv4+SiLU, GDP recurrence, gated RMSNorm, LayerNorm, indexer scores,
    sparse MQA attention, BF16 cache stores, clamped ReLU^2, embedding gather
- `serve/models/mistral5.py`: Mistral v15 dialect (template, thinking, `[TOOL_CALLS]name[ARGS]` parser, image markers)
- `src/program/tokenizer/tekken.cpp`, `pretok_mistral.cpp`: Tekken v15 tokenizer and Mistral pre-tokenizer (shared
  `Tokenizer`); `protocol.cpp` loads `tokenizer/tekken.json` when the pack carries it
- `tools/convert/mistral5.py`: checkpoint to `.halo` pack

## Not yet in this build

- MTP drafting (`--spec 4`), and its cache
- Batched prompt kernels: prompt tokens currently run through the single-row path, including routed expert reads per
  token
- VRAM expert cache and CPU expert pool: every selected expert blob crosses the bus each token
- Reference FP8 K/V (528-byte rows) and FP8 indexer cache (132-byte rows); this build stores BF16 K/V and BF16
  indexer K rows, and computes indexer scores in FP32 without FP8 quantization
- Conversation checkpoints (`--prompt-cache 0` required)
- Vision (Pixtral encoder, image prefill)
- Quality measurements: no BF16 KLD base exists for this model on this engine (reference supports Hopper/Blackwell
  only; llama.cpp has no support yet). Correctness is checked by layer math review, tensor verification, and output
  checks.
