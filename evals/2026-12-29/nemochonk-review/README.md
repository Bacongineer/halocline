# NemoChonk checks on the merged engine

The merged engine matched the previous build on **24 of 24 answers**, including four wrong answers.
All six slots made progress together in the backlog test.
The final GPU selection had 151 passes, two skips and no failures.
The first run exposed an unstable comparison in the packed prompt test.

## Answers

[Answer key](answers.py) · [Input IDs](fixtures.json.xz) · [Comparison](answers.txt) · [Raw results](runs/)

| Native requests | Engine | KV | Correct | Exact matches to reference | Natural stops |
|---|---|---|---:|---:|---:|
| One at a time | `83df40f3` | BF16 | 20/24 | 24/24 | 24/24 |
| One at a time | `4f298c98` | FP8 | 20/24 | 24/24 | 24/24 |
| Four groups of six | `4f298c98` | FP8 | 20/24 | 24/24 | 24/24 |

The key predates generation. All three runs used the same IQ3_S weights, 5,400 expert slots and no speculation.
We used greedy decoding with an empty thinking block. Prompts contained 481 to 509 tokens.
Key scoring ignores case and surrounding whitespace. Strict scoring compares every token ID, including the stop token.
Both methods scored the same answers as correct.

The common misses were multi-step arithmetic, a second doubling, a work-rate problem and a Python comprehension.
These short answers test regressions, not general reasoning or parity with full-precision weights.
The reference changes both the build and KV format. It does not isolate either effect.

## Concurrent generation

The [longer copy tasks](../../2026-12-27/mistral5-mixed/workload.py) used 6,000 expert slots and `--spec 3`.
All 11 requests matched the expected IDs and stopped normally.
The interval starts after every slot emits its first output and ends before the first completion.
Each count below excludes both boundaries. This checks concurrent progress, not just simultaneous admission.

| Group | Output tokens per slot in the common interval |
|---|---|
| Two streams, four late arrivals | 63, 63, 63, 62, 62, 62 |
| Two streams, one late arrival | 63, 63, 63 |
| Two streams alone | 863, 862 |

[Counts and timings](concurrent.json) · [Native trace](runs/concurrent/trace.xz) · [Per-slot output](runs/concurrent/rows.json.xz)

## GPU suite

We ran CTest serially on one RTX 4090 at 450 W. The selection includes the CPU fixture for IQ parity.
All 22 Mistral5 cases passed with the final fixtures.
`window_gemm_two_gpu` needs a second GPU. `generate_prompt_test` needs the NVFP4 pack.
See the [skip messages](runs/gpu-4/last.log.xz), [commands and hashes](gpu.json) and [initial partition inputs](test-inputs.json.xz).

The [initial failure](runs/gpu-1/last.log.xz) compared greedy picks from two identical pseudo-random prompts.
Both slots had the same target. Swapping the slots could pass.
The [original-input probe](diagnostics/logits.out.xz) recorded 1447 alone and 1322 packed on slot zero.
Repeating the individual read on that slot also changed 1447 to 1322. Its initial lead was 0.094553 logits.
The vocabulary KLD was 0.003731 for individual versus packed and 0.003280 for the two individual reads.
This shows instability in the reference itself. It does not identify the source of logit variation or prove numerical equivalence.

The [revised fixture](../../../tests/models/mistral5/prefill_batch_test.cpp) keeps the original row counts, FP8 KV and continuation boundary.
It replaces the last 64 tokens with distinct color patterns and gives both slots the same final comma.
The split case reverses the colors. Each reference must select the expected color, and each packed pick must match it exactly.
Only this fixture needed a new run. Its [four comparisons](runs/prefill_final/last.log.xz) passed without changing engine code.

With CUDA hidden, five fixtures previously reported [four failures and one pass](skip-before/ctest.log.xz).
They now report [five skips](skip-final/ctest.log.xz). Device enumeration errors other than an absent device still fail.

## Reproduction

Use the [build and input record](run-record.txt) and [launch order](starts.jsonl).
Run [steps.sh](steps.sh) from the repository root on an idle card.
Pass the previous engine, IQ3_S pack, expert profile, dense Qwen pack and a new output directory as absolute paths.
Run `python3 -B evals/2026-12-29/nemochonk-review/compare.py evals/2026-12-29/nemochonk-review/runs` to recompute the answer comparison without a GPU.
