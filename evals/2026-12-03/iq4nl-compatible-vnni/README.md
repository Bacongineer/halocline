# Compatible VNNI for IQ4_NL CPU rows

The IQ4_NL selector can use AVX-512VL/VNNI without the separate AVX-VNNI CPU feature.
It compiles the existing row arithmetic with the compatible intrinsic encoding.
Vector width, block order, activation quantization, and floating-point accumulation order remain unchanged.
The existing AVX-VNNI and AVX2 paths remain available on their supported CPUs.

## Retained measurements

These measurements used the earlier private implementation based on engine revision `5a4c144b7fb42d5236e2aef8f54b4a5cc3a14d2b`.
They are not measurements of the updated upstream build.
Both serving arms included size-compatible placement.
The VNNI change itself does not depend on the placement PR.

Eight CPU launches ran control, candidate, candidate, control, candidate, control, control, candidate.
Each launch covered 24 conditions with 4096 timed batches per condition.
All 786,432 timed outputs matched the unchanged arithmetic reference.
The workload used real expert weights and synthetic activations, seven workers, and CPU affinity `0-7`.
Four format combinations covered four or nine expert jobs and uniform or uneven token counts.
Uniform groups used one or two tokens per expert.
Uneven groups used one eight-token expert and alternating one- and two-token peers.

`cpu-conditions.csv` records the per-condition percentile changes.
Its final input field uses zero for the uneven token pattern described above.
Each launch computes median and nearest-rank P95/P99 separately.
Compare the candidate and control means of those launch percentiles.
Aggregate conditions with an equal-weight geometric mean of their ratios.

| Affected IQ4_NL conditions | Median | P95 | P99 |
|---|---:|---:|---:|
| All 18 | -2.37% | -2.42% | -3.01% |
| Uniform | -1.76% | -1.87% | -2.13% |
| Uneven | -3.59% | -3.51% | -4.74% |

Negative changes mean lower CPU batch latency.
Both balanced four-launch blocks improved the affected group's median, P95, and P99.
All 18 affected conditions had lower launch-mean P99.
These are not request-latency percentiles or production traffic-weighted gains.
The test did not measure cycles, utilization, or energy.

## Serving trade-off

One RTX 4090 at 450 W served Flash-Next UD-IQ3_XXS with a 65,536-token draft vocabulary.
Both slots retained 262,144-token capacity, int8 KV, and speculation eight.
Fresh launches ran control, candidate, candidate, control, with two warm pairs per depth.
`serving-pairs.csv` retains all 16 combined warm HTTP rates.

| Prompt tokens per slot | Placement only | Placement plus VNNI | Change |
|---|---:|---:|---:|
| About 62K | 177.84 tokens/s | 175.70 tokens/s | -1.21% |
| About 259K | 119.96 tokens/s | 123.63 tokens/s | +3.06% |

The result is not a uniform throughput improvement.
All 32 timed replies passed their checks and stopped naturally.
The candidate passed all eight seeded functional checks.
One control reasoning reply added an unwanted field, despite correct requested values.
This focused set does not establish a language-quality improvement.
Timed intervals reported zero reclaim, swap, memory-limit events, and OOM events.

## Exact-output checks

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target iq4nl_evex_test iq_avx2_test pool_native_test --parallel 2
ctest --test-dir build -R '^(iq4nl_evex_test|iq_avx2_test|pool_native_test)$' --no-tests=error --output-on-failure
```

The new test compares selected dispatch and direct compatible VNNI calls against unchanged base arithmetic.
It checks every supported token width, single-token agreement, arbitrary row partitions, extreme weights, and zero-scale activation blocks.
The direct VNNI calls run only when the existing CPU feature guard permits them.
The local checks used an AMD Ryzen 9 7950X3D with EVEX support and without AVX-VNNI.
