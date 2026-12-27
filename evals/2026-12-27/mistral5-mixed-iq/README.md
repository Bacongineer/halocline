# Native IQ prefill during Mistral5 decode

Six cold launches used the same [workload](../mistral5-mixed/workload.py), IQ3_S pack and fixed expert placement on one 450 W RTX 4090.
The scheduler varied the prompt budget, not the expert placement. Each engine ran all three cases once.

| Policy | Mixed rows | Decode interval for at least three readers and established streams |
|---|---:|---:|
| A: `de0d84c0` | 512 to 1,024 | 1/4 of pass time |
| B: grouped limit | 512 | 1/4 |
| C: this change | 512 | 1/8 |

## Results

Four 3,073-token prompts joined two streams after both emitted 96 tokens. Together the new prompts needed 12,288 prefill rows.

| Policy | Effective input/s by run | Pooled input/s | Median first token (s) | Existing output/s | Worst gap (ms) | Group output/s | Mean group time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1,883 / 1,891 | 1,887 | 6.513 | 53.74 | 456 | 150.60 | 13.174 |
| B | 2,439 / 2,452 | 2,445 | 5.026 | 55.52 | 185 | 166.02 | 11.950 |
| C | 2,732 / 2,723 | 2,728 | 4.505 | 31.52 | 187 | 164.89 | 12.032 |

The 512-row limit raised effective input throughput by 29.6% over A. Both B and C used 24 shared passes instead of 17.
The shorter decode interval raised input throughput another 11.6% over B. It reduced existing output during prefill by 43.2% versus B.
The whole group took 0.7% longer with C than with B. C favors earlier first tokens.

| Control | A | B | C |
|---|---:|---:|---:|
| One 4,097-token prompt after eight tokens per stream: median first token (s) | 1.946 | 1.924 | 1.929 |
| Same case: existing output/s | 84.79 | 84.19 | 84.00 |
| Same case: worst gap (ms) | 191 | 188 | 190 |
| Same case: group output/s | 203.07 | 203.82 | 203.64 |
| No arrivals: group output/s including initial prompts | 234.12 | 234.23 | 234.24 |

Each original stream read 1,281 tokens and emitted 864. New requests emitted 64 each.
All 66 synthetic replies matched the expected token IDs and stopped naturally. This does not establish general quality or HTTP latency.

## Measurement and reproduction

- The mixed interval runs from the `JOIN` write through the last new slot's first `BT`. The median pools new slots across both runs.
- Divide pooled counts by pooled seconds. Count new prompt tokens except each final token and both existing streams' output in the mixed interval.
- Report the longest gap between consecutive `BT` records on either existing stream that overlaps this interval.
- Group output includes stop tokens. Its wall time runs from the initial batch write through the last completion.
- Use [checks.txt](checks.txt) for build settings, hashes and regression results. For B, replace `pressure == 2 ? 0.125 : share` with `share` in `MixedPrefill::plan`.
- Run [steps.py](../mistral5-mixed/steps.py) once per launch on an idle card in A1, B1, C1, C2, B2, A2 order. Use a fresh output directory each time.

```bash
taskset -c 2-7,10-15 python3 evals/2026-12-27/mistral5-mixed/steps.py BIN PACK PROFILE OUTPUT
```

[Metrics](metrics.jsonl) include per-slot hashes and stop results. `trace.txt.xz` contains the native protocol and monotonic timestamps in nanoseconds.
[Placement](placement.txt) includes the pass counts. [Starts](starts.jsonl) include UTC timestamps, restart counts and host load. Load can affect CPU expert work and wall time.
