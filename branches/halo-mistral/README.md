# `branches/halo-mistral/`

Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, Mistral AI, 2026-12-17) on Halocline's own forward. **Research and
unsupported.** This branch is not supported the way `main` is. The build is available: it compiles, converts the
checkpoint to a `.halo` pack, and serves text chat on one RTX 4090. `main` never writes in this folder.

## The model

Mistral 5 Nano Preview has 95.2B parameters and 6.7B active per token. Source:
<https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>, revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. Reference implementation:
<https://github.com/mistral/Mistral5-NemoChonk-Preview> (Mistral's vLLM fork, Apache-2.0).

| Property | Value |
|---|---|
| Architecture id | `mistral5` |
| Parameters | 95.2B total, 6.7B active |
| Sublayers | 72: 32 Gated DeltaProduct, 8 sparse MQA with a DSA indexer, 28 shortcut latent MoE, 4 dense FFN |
| Experts | 512 routed per MoE sublayer, top 10 plus 1 shared; latent width 768, expert hidden width 4096 |
| Residual | 3-stream wide residual, NoPE (no rotary position embedding) |
| Context | 262,144 native target (config allows 1,048,576); measured at 8,192, live entry at 65,536 |
| Vocabulary | 262,144, Tekken v15 |
| Drafting | built-in 3-token MTP layer; packed, not wired in this build |
| Vision | Pixtral encoder; not packed |
| Licence | Mistral 5 Ecosystem Open-Weight License |

The checkpoint is 4 safetensors shards with 63.28 GB of tensor payload. [`PLAN.md`](PLAN.md) has the research, source
values, layer math and layout corrections measured from the checkpoint.

## What this branch adds

| Path | What |
|---|---|
| `src/models/mistral5/adapter.cpp`, `model.cpp`, `model.hpp` | registration, validation, geometry, Mistral pre-tokenizer, BF16 trunk weights in VRAM, 12.9 GiB per-layer LRU VRAM expert cache (148 slots per layer), mapped experts section copies, 40-block forward, running-state checkpoints |
| `src/models/mistral5/kernels/mxfp4.cu` | routed expert w1 clamped ReLU^2 and weighted w2 sum over packed E2M1 + E8M0 blobs |
| `src/models/mistral5/kernels/ops.cu`, `include/halo/models/mistral5/kernels.hpp` | wide residual read/write, conv4 + SiLU, GDP recurrence, gated RMSNorm, LayerNorm, indexer scores, sparse MQA attention, BF16 cache stores, clamped ReLU^2, embedding gather |
| `serve/models/mistral5.py` | Mistral v15 dialect: template, thinking split, `[TOOL_CALLS]name[ARGS]` parser, `[IMG]` markers; registered in `serve/models/__init__.py` |
| `serve/server.py`, `serve/handler.py`, `serve/engine/modelfile.py` | Mistral template and tokenizer pack support |
| `src/program/tokenizer/tekken.cpp`, `pretok_mistral.cpp`, `bpe.cpp`, `unicode_flags.*` | Tekken v15 tokenizer, Mistral pre-tokenizer, Unicode flags |
| `src/program/serve/protocol.cpp` | loads `tokenizer/tekken.json` when a pack carries it |
| `tools/convert/mistral5.py`, `tools/convert/test_mistral5.py` | checkpoint to `.halo` pack, with tests |
| `tools/tokenizer.py`, `tools/test_tokenizer.py` | Python Tekken tokenizer and parity tests |
| `CMakeLists.txt`, `cmake/models.cmake`, `tools/check_model_layering.py` | builds `mistral5` as part of `HALO_MODELS` |
| `branches/halo-mistral/` | `PLAN.md`, this README, `examples/mistral5-text.json`, `evals/2026-12-17/` |

The shared engine changes stay narrow: a tokenizer pre-tokenizer, Tekken loading in the protocol, the model build entry
and the layering check.

## Pack

Text-only pack on the reference machine:

    /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo

Size 55.879 GiB. `tools/convert/mistral5.py` streams the 4 shards into:

- `gguf`: 1193 non-vision, non-expert tensors copied as stored (BF16/F32, including the 112 `qscale_weight` tensors),
  9.61 GiB
- `experts`: 29 layers x 512 MXFP4 expert blobs of 3,342,336 bytes (28 target MoE layers in block order, then the MTP
  layer), 46.22 GiB
- `tokenizer/`: raw `tekken.json` (v15) plus `vocab.json`, `token_type.json`, `tokenizer.json`,
  `chat_template.jinja`
- `meta`, `experts.layout`

`tools/model_file.py verify` reports 10 sections, 0 bad. The converter's 14 synthetic tests pass. Sample tensor bytes
and the first expert blob match the source shards. The raw 59 GiB checkpoint stays at
`/mnt/models/hf/mistral-5-nano-preview` on aphotic.

## Build and run

```sh
cmake -S . -B build-89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5
ninja -C build-89 halocline
python3 tools/convert/mistral5.py \
    --checkpoint /path/to/NemoChonk-Nano-95B-A7B-Preview \
    --out Mistral-5-Nano-MXFP4-mtp.halo
build-89/bin/halocline serve Mistral-5-Nano-MXFP4-mtp.halo --python .venv/bin/python \
    --host 127.0.0.1 --port 8100 --max-context 8192 --no-grammar
```

- The converter reads `consolidated.safetensors.index.json`, `params.json` and `tekken.json` from `--checkpoint`.
- `halocline serve` runs the Python server from the source tree. It needs the packages in `requirements.txt`; `--python`
  picks the interpreter.
- `--no-grammar` is required in this build: `tool_form()` is empty, so the server parses Mistral's
  `[TOOL_CALLS]name[ARGS]{json}` calls but does not enforce a tool grammar.
- `--max-context 8192` matches the measured profile; the live console entry uses 65,536. The model card states 262,144 native (config allows 1,048,576); this branch does not test
  that size.

Example server config: `examples/mistral5-text.json`.

Live service on the reference machine (2026-12-17): the Halocline console fleet entry `Halocline-Mistral-5-Nano`
(aliases `mistral5`, `mistral-5-nano`, `Mistral-5-Nano-95B-A7B-Preview`) in homelab
`reference/halocline/console-fleet.toml`. It runs on loopback port 8106 through Berth, behind the console at
`https://aphotic.tail2a8bb.ts.net:9785/v1`. Release copy: `/home/tcrypt/halocline/releases/halo-mistral-538cc49`.
Context 65,536, grammar off, text only. The measured profile below used 8,192; the live entry uses 65,536 so HADAL prompts fit. The earlier standalone test server on port 8100 and its tailnet proxy are
stopped. The engine holds 23.4 GiB of VRAM, so stop or switch it from the console before another GPU job.

## Short tests (RTX 4090, 2026-12-17)

Raw run notes: [`evals/2026-12-17/live-first-light.md`](evals/2026-12-17/live-first-light.md). Greedy, one row per
window, no MTP, BF16 K/V, context 8,192.

| Test | Result |
|---|---|
| Pack | 55.879 GiB text pack; `tools/model_file.py verify` 10 sections, 0 bad; 1193 trunk tensors 9.61 GiB; 29 x 512 expert blobs 46.22 GiB |
| Fit | 9.46 GiB BF16 trunk on the card plus 12.90 GiB expert cache (4,144 slots, 148 per layer); 725 MiB VRAM free with everything loaded |
| Chat, new prompt | "What is the capital of Italy? Answer briefly.", max_tokens 64: 25 prompt tokens in 1,138 ms (22.0 tok/s), 41 generated tokens in 1,914 ms (21.4 tok/s), answer "Rome.", HTTP 3.17 s; expert cache hit 83.1% |
| Thinking-budget wrap | Server closed the 40-token thinking budget; the next request reused 65 of 66 prompt tokens from a running-state checkpoint, read 1 token in 0 ms, generated 4 tokens in 114 ms (35.2 tok/s); hit 91.0% |
| Warm repeat | 41 generated tokens in 1,026 ms (39.9 tok/s), hit 88.9%; prompt read 643 ms (38.9 tok/s) |
| Multi-turn | 2+2 then 3+3: 35 prompt tokens in 1,680 ms (20.8 tok/s), 43 generated tokens in 1,824 ms (23.6 tok/s), answer "6" |
| Complex prompt | "Explain in two sentences why the sky is blue.", max_tokens 128: 81 generated tokens in 4,674 ms (17.3 tok/s), then 47 in 1,897 ms (24.8 tok/s) after the wrap-up; HTTP 13.4 s; hits 84.8% and 87.1% |
| Output check | `mistral-common` decodes the output as `[THINK]...[/THINK]` plus the answer; greedy tokens for the France prompt are identical before and after the VRAM expert cache was added |
| Server | OpenAI chat completions and Anthropic messages endpoints; reasoning split; prompt-cache checkpoints; tailnet host check |
| Tokenizer | Tekken v15 against mistral-common: 75,963 cases, 0 mismatches (7,963 fixed and 35,000 random); 15 Python tokenizer tests pass |
| Dialect and parser | 27 tests pass |
| Converter | 14 tests pass |
| Checks | `tools/check_model_layering.py` and `tools/check_cu_includes.sh` pass; no external BF16 KLD base exists for this model, so no KLD gate ran |

The expert cache hit rate is high on chat traffic because repeated prompts and top experts stay resident. A cold new
prompt reads mapped expert blobs from disk. Warm the pack into page cache before a throughput run:

```sh
dd if=/mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo of=/dev/null \
    iflag=skip_bytes,count_bytes skip=50331648 count=49627004928 bs=64M
```

The live server started with the page cache warm.

## Limits and next work

- **Speed:** 17 to 40 tok/s decode and 20 to 39 tok/s prefill on chat prompts. `main` models reach 130 to 260 tok/s.
  The gap comes from one-row windows, token-by-token prefill and `--spec 0`.
- **MTP:** the pack carries the MTP layer and experts; the runtime runs one row per window. Wiring the 3-token drafter
  is the largest decode lever.
- **Batched prefill:** prompt tokens run through the single-row path, so long prompts are slow.
- **Caches:** BF16 K/V and FP32 indexer scores. The reference uses FP8 K/V (528-byte rows) and an FP8 indexer cache
  (132-byte rows). The branch does not run 262K; the plan estimates 1.57 GiB for 262K KV and indexer caches.
- **Vision:** the 3.31 GiB Pixtral encoder is not packed; `--vision` is refused.
- **Conversation parking:** only running-state checkpoints for GDP and conv state exist. Prompt-cache checkpoints work
  in-session; `save_cells` and `restore_cells` do not.
- **Grammar and tools:** the live server runs `--no-grammar`; `tool_form()` is empty. The dialect parser handles
  Mistral's tool-call format.
- **Quality:** no external BF16 KLD base exists for this model on this engine. Checks cover tensor verification,
  coherent outputs, layer math review and greedy identity before and after the expert cache.

## Speed runtime changes (2026-12-17, `halo-mistral-speed`)

Worktree `/home/tcrypt/wt-halo-mistral-speed`, branch `halo-mistral-speed`. Build/test done on omarchy; GPU
validation on the 4090 is left to the main agent.

- **MTP drafter wired:** `--spec 2..4` (default planned 4 when the pack carries `mtp_linear.weight`; pass `--spec 0` for the
  old path). The session loads the `mtp_layers.0.*` non-expert tensors from the `gguf` section, uses expert ordinal 28
  from the `experts` section, keeps its own BF16 sparse-MQA K/V and indexer K caches, fills them from the target's
  normed hidden rows during prefill and accepted windows, and drafts 1..3 tokens through the MTP trunk, sparse MQA,
  indexer, shortcut latent MoE and shared/untied head. Drafts are verified by the target window through the shared
  `ModelSession::draft_begin`/`draft_end`/`decode_window` path; greedy output is checked against `--spec 0` on the
  card.
- **Draft head subset:** by default the drafter scores the leading 32,768 rows of `output.weight` (all special tokens
  0..999 plus the low Tekken ranks, contiguous so row index is token id). `--draft-vocab FILE` selects another
  ascending int32 token subset and gathers those head rows at load with `gather_rows`/`map_ids`. The target head is
  always full for verification, so the subset changes speed and acceptance only.
- **Batched rows:** `prefill_chunk` runs chunks of up to 8 tokens and `decode_window` runs 1..4-row verify windows
  through one `forward_rows` loop. BF16 projections batch over rows (weight read once per chunk/window, bit-identical
  per column), sparse indexer top-k and MoE routing sync once per layer per chunk/window instead of once per token,
  and GDP conv/recurrence, sparse attention and expert FFNs stay per-row in stream order. Running state now also
  saves the drafter's waiting tail row and tail cell; checkpoints and restart paths otherwise keep the old shape.
- **Checks run:** `ninja halocline` (Release, sm_89, CUDA 13.5), `mistral5_draft_vocab_test` (CPU, pass),
  `tools/check_model_layering.py` and `tools/check_cu_includes.sh` pass. GPU validation pending: greedy identity
  `--spec 0` old vs new, `--spec 4` vs `--spec 0`, acceptance and speed at 8K/64K/262K, MTP memory fit.
