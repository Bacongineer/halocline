# Prefill during Mistral5 decode

A: `68c9e255`. B: the scheduler in this change. One RTX 4090 at 450 W, fixed placement, six slots.
Each arm started a fresh engine in A1, B1, B2, A2 order. Each engine ran the following cases once in order:

1. Backlog: after both streams emitted 96 tokens, four requests arrived with 3,073 prompt tokens each.
2. New streams: after both streams emitted eight tokens, one request arrived with 4,097 prompt tokens.
3. Control: the two streams ran without additional requests.

Each original stream read 1,281 tokens and emitted 864. Each new request emitted 64 tokens.
All 44 replies matched the expected token IDs and stopped naturally. These are synthetic copy requests, not a general quality test.

| Case | Median first token (s) A/B | Effective input/s A/B | Existing streams (tokens/s) A/B | Worst gap (ms) A/B | Whole group (output/s) A/B |
|---|---:|---:|---:|---:|---:|
| Backlog | 8.014 / 6.547 | 1,533 / 1,877 | 89.35 / 53.61 | 180 / 471 | 149.30 / 149.32 |
| New streams | 3.024 / 1.934 | 1,354 / 2,118 | 89.94 / 84.30 | 147 / 189 | 188.39 / 202.90 |
| Control | n/a | n/a | n/a | n/a | 234.17 / 233.67 |

The backlog finished in about the same time. New requests received their first token sooner, at the expense of existing streams.
Both B runs took 17 shared passes instead of 47 for the backlog. The final pass needed only 256 rows.

- The mixed interval starts at the second group write and ends at the last new request's first `BT` record.
- First-token times use that write as their origin. The median pools the two runs per build. The four arrivals in one run share work.
- Effective input counts the new prompts except their final tokens. Existing output counts both original streams in the same interval.
- For each original stream, measure gaps between successive `BT` records. Report the largest gap that overlaps the mixed interval.
- Whole-group output includes stop tokens. Wall time runs from the first write through the last completion. Rates divide pooled counts by pooled seconds.
- These are native protocol results. They exclude tokenization, model loading and HTTP queuing. The control includes the two initial prompt reads.

## Reproduction

Use the test environment and an idle GPU. Build the parent and candidate separately with the settings in [checks.txt](checks.txt).
Use the same pack and expert profile for both builds. The [locality run](../../2026-12-26/mistral5-locality/results.txt) lists the profile digest. The profile itself is not included.
Use a fresh output directory per run. The script does not restart services.

```bash
taskset -c 2-7,10-15 python3 evals/2026-12-27/mistral5-mixed/steps.py BIN PACK PROFILE OUTPUT
```

[workload.py](workload.py) defines the exact flags, inputs and measurements. `trace.txt.xz` contains monotonic timestamps in nanoseconds, group markers and engine output.
[metrics.jsonl](metrics.jsonl) contains per-arm timings, output hashes and stop results. [placement.txt](placement.txt) includes the engine placement and shared pass counts.
[starts.jsonl](starts.jsonl) records UTC start times, service restart counts and host load. Load can affect the CPU expert work and wall times.
