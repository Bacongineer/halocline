# Cross-layer placement for mixed expert formats

The runtime ranks incoming and resident experts within groups of equal blob size.
Mixed-format packs can then share cache slots across compatible layers.
Ranking thresholds, profile tie order, and the global secondary-swap budget remain unchanged.

## Measurements

The earlier implementation used engine revision `5a4c144b7fb42d5236e2aef8f54b4a5cc3a14d2b`.
This PR preserves that ranking logic and adds shared-source regression coverage.
These are retained measurements, not a new benchmark of the updated upstream tree.

| Prompt tokens per slot | Control, combined tokens/s | Compatible placement | Change |
|---|---:|---:|---:|
| About 62K | 168.19 | 178.57 | +6.17% |
| About 259K | 115.29 | 121.04 | +4.99% |

`pairs.csv` contains all 16 warm pair rates.
Average the four rates for each implementation and depth.
The clock spans the first request start through the last response.
These are HTTP response rates, not isolated kernel rates.

One RTX 4090 at 450 W served Flash-Next UD-IQ3_XXS with the 65,536-token draft vocabulary.
Both slots retained 262,144-token capacity with int8 KV and speculation eight.
Seven expert workers used CPU affinity `0-7`.
Fresh launches ran control, candidate, candidate, control, with two warm pairs per depth.
Both slots advanced during every timed pair.
All 32 timed replies and all 16 seeded functional replies passed their checks and stopped naturally.

The private memory cap was 52 GiB, with a separate 6 GiB host-memory guard.
Timed intervals reported zero direct reclaim and zero memory-limit events.
Both implementations had equal post-prime cache capacities, but adaptive expert tables could differ.
The result does not establish broad language-quality equivalence.

### Quality-gate limitation (2026-12-03)

The pinned greedy-identity gate is unavailable for this mixed-format pack.
`PROBE adapt profile=...` refuses mixed blob sizes with `PROBE adapt: profile= needs one blob size`.
The 32 timed replies and 16 seeded functional checks above are the practical output checks for this run.
They do not replace a pinned identity gate or a KLD comparison.

## Reproduce

Use the same pack, routing profile, CPU allocation, power limit, and server options for both builds.
Run fresh control and candidate servers in the order above.
The two-slot client in [PR #7](https://github.com/T-Crypt/halocline/pull/7) can prime and measure each prompt pair.
Compare the resulting per-pair rates and output checks, not only their averages.

The CPU-only regression executes the same ranking source as the runtime:

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target placement_rank_test --parallel 2
ctest --test-dir build -R '^placement_rank_test$' --no-tests=error --output-on-failure
```

It covers mixed sizes, a shared secondary budget, zero room, deterministic ordering, and 160 randomized layouts.
