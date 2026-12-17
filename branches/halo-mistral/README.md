# `branches/halo-mistral/` — Mistral 5 Nano (95B-A7B-Preview) in Halocline

Experimental text branch cut from `release/0.5.2` (2026-12-17). It is not gated and nothing here is planned to gate.

| Path | What |
|---|---|
| [`PLAN.md`](PLAN.md) | Research and plan: architecture, sources, fit, levers, corrections |
| `examples/mistral5-text.json` | Local server config (port 8100, text-only) |
| [`evals/`](evals/) | Measurements from this branch |

## Live service (2026-12-17)

Tailnet only: `https://aphotic.tail2a8bb.ts.net:8100/v1` (proxy to `127.0.0.1:8100` on aphotic, `tailscale serve --https=8100`).
Model id `Mistral-5-Nano-95B-A7B-Preview`. API key off, grammar off, `--max-context 8192`, prompt cache default 6,
`--allowed-host aphotic.tail2a8bb.ts.net`, text only. Server and engine are detached processes started with
`setsid -f` from `/home/tcrypt/halo-mistral` (`serve/` + `tools/tokenizer.py` + `tools/model_file.py` copied from this
branch; Python `/home/tcrypt/.venvs/halo-server/bin/python` with jinja2 and regex).

Engine command line it runs:

    /home/tcrypt/halo-mistral/bin/halocline --serve \
      --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
      --max-context 8192 --no-grammar

Server command line:

    PYTHONPATH=. /home/tcrypt/.venvs/halo-server/bin/python -m serve.server \
      --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
      --engine-bin /home/tcrypt/halo-mistral/bin/halocline \
      --host 127.0.0.1 --port 8100 --allowed-host aphotic.tail2a8bb.ts.net \
      --no-api-key --max-context 8192 --no-grammar

Stop or take the tailnet proxy down with `tailscale serve --https=8100 off` and killing the two processes
(`serve.server` python and `bin/halocline --serve`). The pack is 55.879 GiB; the server holds about 11 GiB RSS plus
page cache of the mapped experts file, and 12.9 GiB of VRAM expert cache.

## Model and pack

Source: <https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>, revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`.

Text-only pack on aphotic:

    /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo

`tools/convert/mistral5.py` streams the 4 safetensors shards into:

- `gguf`: 1193 non-vision, non-expert tensors as stored (BF16/F32, including the 112 `qscale_weight` tensors), 9.61 GiB
- `experts`: 29 layers x 512 MXFP4 expert blobs of 3,342,336 bytes (28 target MoE layers in block order, then the MTP
  layer), 46.22 GiB
- `tokenizer/`: raw `tekken.json` (v15) plus `vocab.json`, `token_type.json`, `tokenizer.json`,
  `chat_template.jinja`
- `meta`, `experts.layout`

Pack verified with `tools/model_file.py verify`: 10 sections, 0 bad. The converter's 14 synthetic tests pass. Sample
tensor bytes and the first expert blob match the source shards. The raw 59 GiB checkpoint remains at
`/mnt/models/hf/mistral-5-nano-preview` on aphotic.

## What this branch builds

- `src/models/mistral5/` (`mistral5` architecture id):
  - `adapter.cpp`: validation, geometry, adapter; Mistral pre-tokenizer; text-only
  - `model.cpp`: BF16 trunk weights in VRAM; 12.9 GiB per-layer LRU VRAM expert cache (148 slots/layer);
    remaining experts copied from the mapped `experts` section (page cache) on demand; one-row windows; 40-block
    forward (wide residual, GDP, sparse MQA + indexer, shortcut latent MoE, dense FFN); minimal running-state
    checkpoints for GDP/conv state
  - `kernels/mxfp4.cu`: routed expert w1 clamped-ReLU^2 and weighted w2 sum over packed E2M1 + E8M0 blobs,
    taking a device array of expert blob pointers
  - `kernels/ops.cu`: wide residual read/write, conv4+SiLU, GDP recurrence, gated RMSNorm, LayerNorm, indexer scores,
    sparse MQA attention, BF16 cache stores, clamped ReLU^2, embedding gather
- `serve/models/mistral5.py`: Mistral v15 dialect (template, thinking, `[TOOL_CALLS]name[ARGS]` parser, image markers)
- `src/program/tokenizer/tekken.cpp`, `pretok_mistral.cpp`: Tekken v15 tokenizer and Mistral pre-tokenizer (shared
  `Tokenizer`); `protocol.cpp` loads `tokenizer/tekken.json` when the pack carries it
- `tools/convert/mistral5.py`: checkpoint to `.halo` pack

## Measurements (2026-12-17, RTX 4090, context 8192)

One session, no MTP drafter, no grammar, greedy, `--max-context 8192`. Engine and HTTP timings from live requests:

- 12.90 GiB VRAM expert cache (4144 slots, 148/layer); 725 MiB VRAM free with everything loaded.
- Expert cache hit rate 83-92% on chat requests (measured by the engine's per-request counters).
- Prompt "What is the capital of Italy? Answer briefly.", max_tokens 64: 25 prompt tokens in 1138 ms (22.0 tok/s),
  41 generated tokens in 1914 ms (21.4 tok/s), 40-token thinking budget close; HTTP 3.17 s, answer "Rome.".
- Continuation after the server's thinking-budget wrap-up: 65 of 66 prompt tokens reused from the running-state
  checkpoint, 1 read in 0 ms, 4 generated in 114 ms (35.2 tok/s), cache hit 91%.
- Warm repeat of the Germany prompt: 41 generated in 1026 ms (39.9 tok/s), hit 88.9%; prompt read 643 ms (38.9 tok/s).
- Multi-turn 2+2 then 3+3: 35 prompt tokens in 1680 ms (20.8 tok/s), 43 generated in 1824 ms (23.6 tok/s), answer "6".
- Tailnet request "What is 7*8?": 3.2 s wall, 20.9 tok/s generation, answer "56".
- Complex new prompt (why the sky is blue), max_tokens 128: 81 generated in 4674 ms (17.3 tok/s), then 47 in
  1897 ms (24.8 tok/s) after the wrap-up, cache hits 84.8% and 87.1%; HTTP 13.4 s.
- Model output checked by decoding with mistral-common: `[THINK]...[/THINK]Paris.</s>` and equivalent for other
  prompts; greedy tokens identical before and after the VRAM cache was added.

The cache hit rate is high because chat prompts reuse tokens and top experts; a cold new prompt is slower when it
misses both the VRAM cache and warm page cache (disk reads run at roughly 0.5-3 GiB/s). Before a throughput run, warm
the experts into page cache (`dd if=PACK of=/dev/null iflag=skip_bytes,count_bytes skip=50331648 count=49627004928
bs=64M`); the live server was started with the cache warm.

## Checks run

- `python3 tools/check_model_layering.py`: pass; `bash tools/check_cu_includes.sh`: pass.
- `serve.tests.test_mistral5_dialect` + `test_mistral5_parser`: 27 tests OK.
- `tools.test_tokenizer` with `HALO_TEKKEN_JSON=/tmp/m5/tekken.json`: 15 tests OK (35,000 random strings against
  mistral-common); C++ tokenizer parity 75,963 cases, 0 mismatches in the tokenizer subagent run.
- `tools.convert.test_mistral5`: 14 tests OK.
- Full pack `tools/model_file.py verify`: 10 sections, 0 bad.
- Live HTTP: `/v1/models` 200; chat completions coherent and fast (measured above).

## Not yet in this build / next levers

- MTP drafting (`--spec 4`): the pack carries the MTP layer and experts, but the runtime runs one row per window.
  This is the largest remaining decode lever (3 drafts per verify window).
- Batched prompt kernels: prompt tokens still run through the single-row path, so prefill is about 20-40 tok/s and
  long prompts are slow; no FP8 KV/indexer cache yet.
- Reference FP8 K/V (528-byte rows) and FP8 indexer cache (132-byte rows), and FP8-quantized indexer q/k; this build
  keeps BF16 K/V and FP32 indexer scores.
- Vision (Pixtral encoder, image prefill): 3.31 GiB BF16, not packed; `--vision` is refused.
- Conversation RAM/disk parking (`save_cells`/`restore_cells`): only running-state checkpoints are implemented;
  prompt cache checkpoints work in-session.
- Grammar/tool-call form: `--no-grammar` in the live server; `tool_form()` is empty.
- Quality measurements: no external BF16 KLD base exists for this model on this engine (reference supports
  Hopper/Blackwell only; llama.cpp has no support yet). Correctness is checked by tensor verification, coherent
  outputs, layer math review, and greedy identity before/after the expert cache.
