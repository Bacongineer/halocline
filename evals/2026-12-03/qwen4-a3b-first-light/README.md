# Qwen4-35B-A3B first light, 2026-12-03

The first runs of the ported engine on A3B weights: a synthetic pack (random weights, every path exercised) and the
real unsloth UD-IQ4_XS release. One run each, greedy, on the RTX 4090 in aphotic. These are correctness runs, not
performance results.

## Build

```
cmake --build build-89 -j 24
[123/123] Linking CXX executable .../bin/halocline-bench
```

Branch `qwen4-a3b-port` at the commit that carries this file. The full 403-target build from the branch's earlier
state is in `/data/models/halostage/build-port.log`.

CPU and GPU gates run after the change:

```
./build-89/prefill_hc_up_mix_test --no-bench       -> PASSED, hash T=4099 equal (two steps / gr_up_mix)
./build-89/gdn_chunk_parity                        -> 0 failures (worst element 5.90e-03, bar 1.5e-02)
./build-89/qsa_decode_attn_groups_parity           -> all passed (G 8 and G 12)
./build-89/prefill_layout_test                     -> 448 cases, 0 failed
./build-89/prefill_route_count_test                -> 0 of 512 counts differ at T=4096 and T=8192
./build-89/adapter_registry_test                   -> ok, including the A3B geometry cases
python -m unittest discover -s tools/convert       -> 133 tests, OK (skipped=1), in /tmp/opencode/q4venv314
```

## Packs

Synthetic (random weights, 40 layers, 16 of 256 experts, pure IQ4_XS, no drafter):

```
python3 tools/synth_qwen4exp.py --pack q4-a3b-dry.halo --gguf-py llama.cpp/gguf-py \
    --out q4-a3b-synth.gguf --experts 16 --ple-vocab 2003
llama-quantize --pure q4-a3b-synth.gguf q4-a3b-synth-pure.gguf IQ4_XS
python3 tools/convert/convert.py --gguf q4-a3b-synth-pure.gguf --no-vision --compat-bf16 \
    --name "Synthetic Qwen4-35B-A3B pure IQ4_XS" --out q4-a3b-synth-iq4.halo --force
done: 12 sections, 3.504 GiB
```

Real (unsloth UD-IQ4_XS, no drafter):

```
python3 tools/convert/convert.py \
    --gguf /data/models/Qwen4-UD-IQ4_XS/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --no-vision --compat-bf16 --drop-nextn --name Qwen4-35B-A3B \
    --out /data/models/halostage/q4-a3b-real-nomtp.halo --force
done: 12 sections, 30.400 GiB, 193.9 s
```

The pack with the drafter (`q4-a3b-real.halo`, 30.689 GiB) was built by the converter's `--mtp-source` path from the
BF16 `mtp.*` tensors (`qwen4-mtp-bf16`, 31 tensors, 1,717,249,536 bytes). The engine refuses its drafter by name until
wave 8.

## Synthetic run

```
bin/halocline --model q4-a3b-synth-iq4.halo \
  --tokens 248044,1000,2000,3000,4000,5000,6000,7000 --max-new 8 --max-context 1024 \
  --spec 2 --prefill 8 --expert-profile qwen4exp-40x16.prof
```

```
prefill 7 tokens in 1 chunks, 126.7 ms (55.2 tok/s); experts streamed 0, resident 632, on the CPU 0
prompt  : 248044 1000 2000 3000 4000 5000 6000 7000
output  : 247304 2019 17210 207759 59511 94461 231550 142430
decode   8 tokens in 71.0 ms  ->  112.64 tok/s
prefill  7 tokens in 126.7 ms ->  55.24 tok/s  (time to first token 209.2 ms)
```

The weights are random; the token ids mean nothing. Every path (prompt kernels, GDN at 32 value heads, MMQ prefill
experts, QSA, PLE, verify windows) ran without a refusal.

## Real UD-IQ4_XS run

```
bin/halocline --model q4-a3b-real-nomtp.halo \
  --tokens 248045,846,198,3710,369,279,6511,314,9338,30,248046,198,248045,74455,198 \
  --max-new 16 --max-context 1024 --spec 2 --prefill 16 \
  --expert-profile qwen4exp-40x256.prof
```

The prompt is the Qwen chat template for `user: What is the capital of France?` then `assistant`.

```
prefill 14 tokens in 1 chunks, 189.7 ms (73.8 tok/s); experts streamed 510 (510 by DMA), resident 536,
        on the CPU 763 (share 0.60); PLE 0.3 ms
prompt  : 248045 846 198 3710 369 279 6511 314 9338 30 248046 198 248045 74455 198
output  : 248068 760 1156 369 9859 264 4145 57879 3296 25 328 3710 369 279 6511 314
decode   16 tokens in 405.5 ms -> 39.46 tok/s
prefill  14 tokens in 189.9 ms -> 73.73 tok/s  (time to first token 24232.8 ms)
```

Decoded: `<think>The user is asking a simple factual question: "What is the capital of`. The run had 4.8 GiB of
experts in VRAM (29%), 11.5 GiB in RAM, and 2.83 distinct experts per layer read over PCIe per token, so the 39 tok/s
is a placement result, not the model's speed. The first token took 24.2 s (load and PLE).

## Placement: nearly every expert in VRAM

The same pack and prompt with a 10,000-slot profile (all but 240 of the 10,240 layer/expert pairs; 15.9 GiB of
experts in VRAM, 0.4 GiB in RAM):

```
pre-filled 10000 of 10000 slots from the profile in 31.7 s (537 MB/s); slot 0 verified
experts live in VRAM 15.9 GiB (98%), RAM 0.4 GiB (2%), file (SSD) 0.0 GiB (0%); 16.2 GiB in all
```

```
16 tokens at 1,024 cells: decode 91.23 tok/s, prefill 114.64 tok/s, first token 1.0 s
32 tokens at 8,192 cells: decode 102.63 tok/s, prefill 118.12 tok/s, first token 1.0 s
pcie experts: 0.11 distinct experts per layer read over PCIe
```

The 32-token greedy output decodes to:

```
<think>The user is asking a simple factual question: "What is the capital of France?" The answer is Paris.
I should give a direct, concise answer.
```

The same 16-token prefix as the 3,000-slot run, so placement changed the speed and not the greedy tokens. This is one
run; the point is that the model's speed on this card is a placement question, not a kernel wall. A learned profile
(the engine's `--expert-profile-save`) and a spawned/steered placement are the next steps, not a port.

## What this does not show

- No KLD or greedy identity against llama.cpp yet. The claim is "it runs and reasons coherently", not "it matches
  the reference".
- The drafter is not ported. A pack with `mtp/*` is refused with a named error; build with `--drop-nextn` to run
  without one.
- The device-planned MoE tail reports "an expert format the kernels do not cover" for the Q4_K down layers; those
  run the host plan and the CPU/MMVQ path.
- The 40x256 expert profile is generated (the first 3,000 pairs in layer-major order), not a shipped placement.
- No vision, no Q6 pack, no 262K/1M run.

## MTP drafter and 262K (the integrated tree)

The drafter port (`qwen4exp: the Q2_0 grouped expert built per shape`, `the drafter routes top-K`, `the draft layer
loads at the pack's geometry`) and the serving fixes were merged and built (277 targets). Same real pack, 10,000-slot
profile, greedy.

```
bin/halocline --model q4-a3b-real.halo \
  --tokens 248045,846,198,3710,369,279,6511,314,9338,30,248046,198,248045,74455,198 \
  --max-new 32 --max-context 8192 --spec 8 --prefill 16 \
  --expert-profile qwen4exp-40x256-10k.prof
```

```
speculation              16 rounds of 8, drafts accepted 16 of 22 (0.727), 2.00 tokens per round
mtp                      1.889 ms/round drafting (15 rounds), MTP prompt 6.3 ms, 281 MiB of VRAM
output  : 248068 760 1156 369 9859 264 4145 57879 3296 25 328 3710 369 279 6511 314 9338 7285 561 4087 369 11751 13 353 1220 2873 264 2050 11 61446 4087 13
decode                   32 tokens in 211.8 ms  ->  151.09 tok/s
prefill                  14 tokens in 131.0 ms  ->  106.90 tok/s  (time to first token 1008.1 ms)
```

The 32 tokens are identical to the no-drafter run above, so the drafter changes the speed and not the greedy output.

At 262,144 tokens the same pack and profile:

```
halo load: kv cuda0 5848600576 262144 5848600576
halo load: kv draft cuda0 570690976 262144 570690976
halo generate: experts live in VRAM 14.2 GiB (88%), RAM 2.0 GiB (12%), file (SSD) 0.0 GiB (0%); 16.2 GiB in all
speculation              7 rounds of 8, drafts accepted 9 of 12 (0.750), 2.29 tokens per round
mtp                      2.285 ms/round drafting (6 rounds), MTP prompt 5.0 ms, 815 MiB of VRAM
decode                   16 tokens in 129.2 ms  ->  123.86 tok/s
prefill                  14 tokens in 128.9 ms  ->  108.60 tok/s  (time to first token 4464.2 ms)
```

The 262,144-token KV takes 5.45 GiB (int8) plus 0.54 GiB for the drafter, so the start gives 1.7 GiB of the expert
cache back to page-locked RAM: 88% of the experts stay in VRAM instead of 98% at 8K. No OOM. This is one run, not a
depth benchmark.

## Gates on the integrated tree

```
placement_rank_test            160 layouts passed
iq4nl_evex_test                540 exact comparisons
pool_native_test               603 runs, 0 mismatches; 378 scheduling cases passed
s2_expert_grouped_parity       0 failures
native_router_topk_parity      0 failures
prefill_hc_up_mix_test         PASSED, hash equal (Flash-Next)
gdn_chunk_parity               0 failures
qsa_decode_attn_groups_parity  all passed
adapter_registry_test          A3B geometry cases ok
prefill_layout_test            448 cases, 0 failed
serve.tests.test_generation_tags  3 tests OK
tools/convert unittest         133 tests OK (skipped=1)
```

## The served 262K path

Release `99b7cc8c` (main), the shipped `data/profiles/qwen4exp-40x256.prof`, the pack with the MTP head, server
line `--spec 8 --prefill auto --max-context 262144 --kv int8`:

```
[server] Halocline-Qwen4-35B-A3B  prefill=auto ctx=262144 kv=int8 ... spec=8
[server] auto     ram-experts=11.2GB pool-affinity=auto pool=23
[server] loaded   18.5GiB 60.1s  cuda0=18.1GiB ram=0.4GiB
[server] kv       0.5/3.3GiB cuda0 elastic
```

The server's KV is elastic, so all 10,000 expert slots stay in VRAM at 262,144 (18.1 GiB of weights and state);
the CLI run above that allocates the whole KV up front is the one that gives 1.7 GiB back to RAM.

A direct request, `temperature 0`, `max_tokens 48`:

```
prompt 34 tokens, 76.9 ms (442.1 tok/s)
24 tokens generated in 135.0 ms (177.8 tok/s), 14 of 18 drafts accepted
content: "The capital of France is Paris."
```

Through the console, model `qwen4-a3b`, 28-token prompt, `max_tokens 24`:

```
prompt 58.9 ms (475.4 tok/s); 24 tokens in 128.8 ms (186.3 tok/s), 11 of 16 drafts accepted
```

Both are one request each, with a warm engine; not a benchmark.

## Live agent traffic, 2026-12-03 22:11

Console history for one session, prompts 21K to 65K with prefix reuse. Not a controlled benchmark.

| prompt | reused | output | decode tok/s | prefill tok/s | drafts |
|---|---:|---:|---:|---:|---:|
| 65,322 | 65,220 | 1,368 | 197.8 | 1,283 (102 new) | 724/1,068 |
| 36,887 | 24,692 | 254 | 209.1 | 5,296 (12,195 new) | 152/251 |
| 58,749 | 57,067 | 393 | 216.7 | 4,854 (1,682 new) | 234/341 |
| 65,072 | 64,860 | 149 | 328.6 | 1,906 (212 new) | 121/131 |

The 5,296 t/s prefill is the fresh-token rate on the 36,887-token prompt. The short continuations decode at 328 t/s
because the prefix is cached and the drafts land. This supersedes the short-prompt 442-475 t/s prefill as the
representative number, and it puts the A3B at Flash-Next parity (216.7 decode, 5,296 prefill against 212 and 5,322).

## Vision, 2026-12-03 22:22

Pack rebuilt from the same two GGUF shards with the Unsloth `mmproj-BF16.gguf` (902,822,144 bytes) and the BF16
`mtp.*` head: 17 sections, 31.543 GiB. `vision/mmproj`, `vision/text_vocab`, `mtp/dense`, `mtp/experts` and `hc8`
all verify. The console entry serves it with `--vision dynamic`, 262,144 int8 KV, `--spec 8`.

Image: `docs/img/console.png` (1440x692, 109 KB), prompt "Describe this image in one sentence."

```
prompt 1,021 tokens (image + text), 246.4 ms (4,143.7 tok/s)
96 tokens in 481.2 ms (193.3 tok/s), 46 of 67 drafts accepted
content: "The image shows a dark-themed \"Halocline\" monitoring dashboard displaying real-time LLM inference
metrics, including decode and prefill token speeds, request gauges, and RTX 4090 GPU statistics, alongside a ..."
wall 0.9 s
```

Text after the image, same "capital of France" request:

```
prompt 34 tokens, 62.9 ms (540.5 tok/s)
24 tokens in 115.0 ms (208.7 tok/s), 14 of 18 drafts accepted
content: "The capital of France is Paris."
```

No text loss from the vision pack or `--vision dynamic`: the engine holds 20.2 GiB of VRAM with 3.9 GiB free, and the
same prompt ran at 186.3 tok/s before vision on a cold engine. The vision encoder loads for an image and gives the
VRAM back.
