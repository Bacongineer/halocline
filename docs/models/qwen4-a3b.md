# Qwen4-35B-A3B (sparse)

The second sparse path, and the first of the Qwen4 family after Flash-Next. Qwen4-35B-A3B is a 35B
mixture-of-experts model with about 3B activated per token, 30 Gated DeltaNet layers and 10 Qwen Sparse
Attention layers, and the release's own MTP drafter inside the quant.

| Property | Value |
|---|---|
| Architecture id | `qwen4exp` |
| Layers | 40: 30 Gated DeltaNet, 10 Qwen Sparse Attention |
| Experts | 256 per layer, 8 routed plus 1 shared, intermediate dimension 512 |
| Hidden size | 2,048 |
| Context | 1,048,576 native; served at 262,144 on the 24 GB card |
| Vocabulary | 248,320 |
| Drafting | MTP layer, `--spec 8` (16 of 22 drafts accepted in the first run) |
| Vision | Qwen3-VL projector (`qwen3vl_merger`, 27 layers, 1152 hidden, projection 2048), `--vision dynamic` |
| Quant | Unsloth Dynamic v3.1 `UD-IQ4_XS` (IQ4_XS gate/up, Q4_K down, IQ4_NL engram in the second file) |

## Pack

The Unsloth GGUF is two files: the model and its embedded MTP head in the first, the IQ4_NL engram table in the
second (`per_layer_token_embd.weight`, 11.5 GB). The vision projector is a third file, `mmproj-BF16.gguf` (861 MiB).
The quant's own MTP head is Q5_K (about 0.59 GB); this pack uses the base checkpoint's BF16 `mtp.*` tensors instead
(1.72 GB on disk, 262 MiB in the pack after its q8_0/bf16 storage), so the drafter is more precise than the quant's. The MTP head is layer 40 (`blk.40.*`); the converter splits the
release's three fused tensors (`attn_qkv_gate`, `hc_*_down_inject`, `ssm_beta_alpha`) by byte range and drops that
layer, then takes the drafter from the BF16 tensors.

```sh
.venv/bin/python tools/convert/mtp_fetch.py fetch --local-dir Qwen4-35B-A3B --out qwen4-mtp-bf16
.venv/bin/python tools/convert/convert.py \
    --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --mmproj mmproj-BF16.gguf --compat-bf16 --mtp-source qwen4-mtp-bf16 \
    --name Qwen4-35B-A3B --out Qwen4-35B-A3B-UD-IQ4_XS-vision.halo
```

`--mtp-source` is the BF16 head from the base checkpoint. Without a drafter, `--drop-nextn` builds the same pack
with no `mtp/*` sections; the engine then runs one-token windows (`--spec 0` in serve, `--spec 2` on the CLI).
The `hc_*` matrices are widened from Q8_0 to BF16 (`--compat-bf16`), the same interim step the Flash-Next pack
uses, and the `hc8` section carries their 8-bit copies.

## Run

```sh
bin/halocline serve Qwen4-35B-A3B-UD-IQ4_XS-vision.halo --host 127.0.0.1 --port 8099 \
    --spec 8 --prefill auto --max-context 262144 --kv int8 --vision dynamic \
    --expert-profile-save /var/tmp/halocline/a3b-learned.prof
```

Placement target on the reference machine: 10,000 of the 10,240 layer/expert slots in VRAM (15.9 GiB, 98%),
0.4 GiB in RAM, 0 on SSD. The 10,000-slot profile is `data/profiles/qwen4exp-40x256.prof`; the start finds it by
the pack's `40x256` key. `--expert-profile-save` replaces it with a learned placement after real traffic.

Context: 262,144 tokens at int8 KV. The QSA layers store 1,056 B per cell layer (10.3 KiB/token over the ten
layers) plus the pooled indexer keys. The server's KV is elastic, so at 262,144 the engine holds 18.1 GiB of
weights and state in VRAM with all 10,000 slots in the cache and grows the KV as the conversation does (3.3 GiB
capacity, 0.5 GiB in use after the first request). A CLI run that allocates the whole 262K KV up front takes
5.45 GiB and gives 1.7 GiB of the cache back to RAM (14.2 GiB, 88% of the experts); the served path does not.
1M needs `--kv q4_0` or `k8v4`, fewer expert slots or `--kv-resident`, and is not measured yet.

## What is measured

First light, 2026-12-03, on the RTX 4090, greedy:

| Run | Prefill | Decode |
|---|---|---|
| 3,000-slot profile, 1,024 cells, no drafter | 73.7 tok/s | 39.5 tok/s |
| 10,000-slot profile, 1,024 cells, no drafter | 114.6 tok/s | 91.2 tok/s |
| 10,000-slot profile, 8,192 cells, no drafter | 118.1 tok/s | 102.6 tok/s |
| 10,000-slot profile, 8,192 cells, `--spec 8` | 111.2 tok/s | 155.0 tok/s |
| Server, 262,144 cells, elastic KV, 18.1 GiB of weights, `--spec 8` | 442 tok/s (34-token prompt) | 177.8 tok/s (14 of 18 drafts) |
| Console (`qwen4-a3b`), same pack and settings | 475 tok/s (28-token prompt) | 186.3 tok/s (11 of 16 drafts) |
| Live agent traffic (console history), 21K-65K prompts | 5,296 tok/s on 12,195 fresh tokens | 194-328 tok/s, 724 of 1,068 drafts |
| Vision, 1,021-token image prompt (1,440x692 screenshot) | 4,143.7 tok/s | 193.3 tok/s, 46 of 67 drafts, 0.9 s wall |

The MTP run accepted 16 of 22 drafts (72.7%, 2.00 tokens per round) and produced the same 32 greedy tokens as the
no-drafter run: `<think>The user is asking a simple factual question: "What is the capital of France?" The answer is
Paris. I should give a direct, concise answer.` The numbers are one run each, not a benchmark; the full commands and
gates are in `evals/2026-12-03/qwen4-a3b-first-light/`.

## What is not measured

- KLD and greedy identity against llama.cpp. The model runs and answers correctly; the reference gates come next.
- 262K and 1M generation. The 262K path is the serving target and is being load-tested; 1M is a memory question.
- Vision quality beyond one smoke image. The pack carries the BF16 projector and the image path works; the ChartQA,
  DocVQA and TextVQA gates have not been run.
- A Q6 pack, a learned profile, and MTP depth tuning (`--spec 1..6`; depth 2 is Unsloth's default).

## Remaining performance work

The port landed correct and generic. On live agent traffic it sits at Flash-Next parity: 216.7 tok/s decode and
5,296 tok/s prefill against 212 and 5,322. Five paths still keep it from passing Flash-Next by the margin half the
active parameters should give:

- The `moe_fused*` prompt experts are gated off for A3B, so prefill runs MMQ. The A3B variants are the prefill gap.
- Q4_K down is not in the device-planned MoE tail (`dec_moe_formats_ok`, `DM_D_FMTS`), so those layers take the host
  plan.
- The BF16 gated-residual read is Flash-Next-only; A3B runs the 8-bit copies.
- The prompt kernels take widths at runtime, which costs unrolling. The hot ones want compile-time A3B variants.
- The MTP conditional graph capture fails at A3B, so the drafter uses one graph per step.

The 442-475 t/s prefill numbers came from 28-34 token prompts. A 16K and 64K comparison against Flash-Next is the
first measurement of the next pass. Ticket `27PNFRV` on the lab board tracks the list.

## Not in use

Multi-GPU, the peer expert tier, NVFP4 packs and the sm_120 kernels were removed with the sm_89 scope. The full
Qwen4-27B is the next target; its shape is not public yet.

## KV cache and 500K context, 2026-12-04

Measured on the 4090, release 99b7cc8c, `qwen4exp-40x256.prof` (10,000 slots), `--spec 8`, one run per cell.
Raw data: `evals/2026-12-04/qwen4-a3b-kv/`.

| KV | at 500,000 cells (KV + drafter) | vs int8 | experts in VRAM at 500K | 500K decode | 500K cache hit | quality (KL from fp16 at 250K) |
|---|---|---|---|---|---|---|
| fp16 | 11.7 + 0.6 GiB | 2.0x | does not fit | - | - | reference |
| int8 | 5.71 + 0.55 GiB | 1.00x | 14.0 GiB (86%) | 119.0 t/s | 95.1% | 0.097 |
| k8v4 | 4.59 + 0.55 GiB | 0.80x | 15.1 GiB (93%) | 124.6 t/s | 97.7% | 0.132 (12/12 argmax) |
| q4_0 | 3.47 + 0.34 GiB | 0.61x | 15.9 GiB (98%) | 135.6 t/s | 99.5% | 0.289 |

- At 262K all three keep all 10,000 slots and decode in one band (143-158 t/s on a 250K prompt); the format only
  decides past ~300K, where int8's KV pushes experts into RAM.
- Quality here is the next-token distribution's shift from the fp16 cache over 12 probes on one document, not a
  llama.cpp KLD (no depth base exists for this pack). The engine is deterministic, so the shift is the cache's.
- K is the sensitive half, as elsewhere: k8v4 (4-bit V, int8 K) matches or beats int8 while q4_0 (4-bit K) is what
  costs. `q4_0` is this engine's name for rotated 4-bit K and V.
- A cold 500,000-token prompt prefills in ~60 s (8.0-9.2k t/s) and then decodes at 119-136 t/s; vision
  (`--vision dynamic`) reads a screenshot at 500K in 0.2 s TTFT.
- 500K needs `--max-context 500000`; the cache auto-sizes to the remaining VRAM, so the KV format is what decides how
  many experts stay on the card.
