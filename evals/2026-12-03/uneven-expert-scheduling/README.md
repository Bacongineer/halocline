# Finer row tasks for uneven CPU expert batches

## Change

Scale the task budget by the largest expert token count relative to the batch mean.
This shortens row tasks when one expert has more tokens than its peers.
Uniform batches retain their existing row partitions.
Descriptor order, buffers, arithmetic, and the completion protocol stay unchanged.
No serving flag or alternate scheduler is added.

The code applies independently to upstream `f85facec9311c67e56824432652963491d0938e5`.
It does not require the placement or VNNI PRs.

## Retained serving comparison

These measurements came from the contributor's Ryzen 9 7950X3D and RTX 4090 at **450 W**.
They did not run on the Intel reference machine in `SPECS.md`.
The pack was Qwen3.8-Flash-Next UD-IQ3_XXS with a 65,536-token draft head.
Both slots supported 262,144 tokens, with int8 KV, speculation 8, and seven CPU expert workers on CPUs 0-7.

The control already included compatible expert placement and EVEX VNNI.
Its private source base was `3ef646c4b303e5074d709573361fb11e2dd2b03f`.
The candidate replaced only the CPU pool object with this scheduler.
The pool source SHA-256 was `e628c838921944fcccbc28a5a52872109943c94d77e30b98919d2b415fba86f5`.
Executable identities are retained in every CSV row.
These are not stock-versus-PR throughput measurements, nor measurements of the independently rebased PR commit.

| Cached prompt depth per slot | Control tokens/s | Finer tokens/s | Change |
|---|---:|---:|---:|
| About 62K | 172.00 | 179.17 | +4.17% |
| About 259K | 122.87 | 124.13 | +1.02% |

`serving-pairs.csv` retains the counters for all control and finer pairs.
For each pair, the rate is `(output0 + output1) / pair_seconds`.
Each table entry averages four pair rates, not the pooled token count divided by pooled time.
Both finer launch means exceeded both control launch means at each depth.

The complete launch order was control-a, finer-a, ordered-a, ordered-b, finer-b, control-b.
The rejected ordering candidate ran between the finer launches.
Each launch ran both depths with one priming pair and two timed warm pairs per depth.
The CSV excludes priming pairs and the separate ordering candidate.
The metric includes cached-prefix handling and short solo tails after one reply finishes.
It is not isolated two-slot decode speed or an arithmetic-kernel rate.

### Limits

- Cache capacity matched at each depth, but adaptive expert placement was not pinned to identical tables.
- The mixed pack cannot use the current pinned-profile greedy-identity gate.
- The early control reported a 6.8 GB/s startup PCIe probe, while the other launches reported 26.8 GB/s.
- The CSV keeps every selected pair, including that early control.
- Startup probes do not measure sustained warm-link bandwidth.
- Timed intervals reported zero direct reclaim and zero memory-limit events.
- All 32 selected timed replies stopped naturally and passed their recorded focused content checks.
- The CSV preserves those pass flags, not full reply bodies or an independent content-check reproduction.
- No reference-machine performance, pinned greedy identity, KLD, or new GPU parity result is claimed.
- No CPU-cycle, energy, utilization, or HTTP tail-latency benefit is claimed.

## Recompute

From the repository root:

```sh
python3 -B evals/2026-12-03/uneven-expert-scheduling/summarize.py
```

The analyzer rejects missing pairs, duplicate pairs, invalid timings, failed recorded reply checks, and resource-confounded rows.
It also checks executable identity, prefix counts, and cache capacity within each comparison group.

The original guarded serving runner stayed outside the public repository.
Its entry point was `evals/2026-12-03/decode2-scheduling/launch_serve.py`, with `serve_worker.py` handling the trials.
The historical command in that private checkout was:

```sh
python3 -B evals/2026-12-03/decode2-scheduling/launch_serve.py
```

That private command is not a runnable reproduction from this public tree.
The included analyzer reproduces the table from the retained counters without loading a model.

## CPU checks

The existing native pool target now checks descriptor stability, output bounds, and unused token outputs.
It covers uniform batches, uneven batches with the larger job first, middle, or last, and both public execution APIs.
It uses the serial expert reference across the existing formats and changes active worker counts.
Small fixture activations keep synthetic IQ4_XS intermediates within the down activation's fp16 scale range.
The original randomized checks remain unchanged.

On an already configured build:

```sh
cmake --build build --target pool_native_test pool_stress --parallel 1
ctest --test-dir build -R '^(pool_native_test|pool_stress)$' --output-on-failure
```

`checks.txt` records the standalone control and candidate results against upstream CPU kernels.
Each passed 603 native runs and 378 contract cases with native capabilities and the AVX2 task budget.
The overlapping capability runs are correctness checks, not Intel performance measurements.
Both builds also passed 20-second sleeping-worker stress.
A skipped-down-row mutation failed the new focused contract check.
The standalone archive builder and link-time capability stub stayed outside the public tree.
The stub forced `cpu_avx512_ok()` false without adding a production setting.
The commands above exercise the registered CPU targets without that private stub.
Four structural checks passed. The full engine build and full verification suite did not run for this publication.

The public analyzer also has tests:

```sh
python3 -B -m unittest discover -s evals/2026-12-03/uneven-expert-scheduling -p 'test_*.py'
```

These CPU checks do not establish full-model greedy identity or broad language-quality equivalence.
No device source changes, and no new SASS or GPU quality run accompanies this scheduler-only contribution.
