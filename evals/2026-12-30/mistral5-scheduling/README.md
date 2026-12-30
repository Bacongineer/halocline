# Mistral 5: bounded reads while other slots decode

On an RTX 4090 at 450 W, two active streams kept moving through the longer backlogs.
The shorter pauses did not always mean earlier completion.
These are contributor measurements of experimental builds, not a change to the PR scheduler.

## Unequal prompts

[Results](results.csv), `unequal`: 12 groups per policy, including simultaneous and staggered arrivals.
Only staggered arrivals contribute to the running streams' gap and rate.

| Policy | Mean group (s) | Median first token (s) | Last first token, worst (s) | Longest gap (s) | Running streams combined (tokens/s) |
|---|---:|---:|---:|---:|---:|
| Drain first | 11.013 | 3.498 | 5.626 | 4.943 | 1.12 |
| 6,144 rows, one window | 11.229 | 2.400 | 5.895 | 1.089 | 2.56 |
| 6,144 rows, 12.5% | 11.238 | 2.400 | 6.471 | 1.087 | 19.23 |
| 16,384 rows, 12.5% | 11.052 | 2.420 | 5.934 | 2.506 | 11.60 |

At 6,144 rows, the time target sustained more output than one window for almost the same group time.
The longest wait for a new first token increased.
The 16,384-row alternative finished closer to drain, but still paused an existing stream for over two seconds.

### Longer reads

The case number counts prefill rows across four prompts, not tokens in one prompt.
Each prompt leaves its final token for decode.
In `u32768-late`, prompts of 2,049, 5,121, 10,241 and 15,361 tokens joined two active streams.
The longest prompt was **15,361 tokens**, not 32K or the configured 65,536-token context.

| [Case](results.csv) | Mean group, drain → 6,144/12.5% (s) | Worst running gap (s) | Worst new first token (s) |
|---|---:|---:|---:|
| `u12288-late` | 10.495 → 10.079 | 2.503 → 1.040 | 2.510 → 2.175 |
| `u20480-late` | 10.916 → 11.393 | 3.287 → 1.048 | 3.294 → 4.100 |
| `u32768-late` | 12.547 → 13.507 | 4.943 → 1.087 | 4.950 → 6.471 |

The group advantage reversed between these cases. The prompt distribution also changed.
The experiment does not identify a universal threshold or measure a single very long prompt.

## Method and limits

The [launch record](starts.jsonl) lists 24 cold starts in forward and reverse policy order within each suite.
Each start ran the suite's cases in order, with the prompt cache off.
The control uses the PR's drain policy in the same experimental harness, not the unmodified binary.
`rN` caps aggregate prompt rows only while a slot can decode. Otherwise the full model budget applies.
`w1` runs one decode window. `t125` targets 12.5% of the previous read duration in whole decode windows.
The target applies to streams already decoding before that read. It is not a latency guarantee.

`e` and `u` denote equal and unequal new prompt lengths. The first two requests generate 864 tokens each.
The other four generate 64 each. They arrive together or after both streams reach 96 tokens.
The synthetic agent cases use simultaneous submissions or three waves at 24, 56 and 88 tokens.
They include CI triage, receipt filtering and patch generation. They are not captured production requests.

Group time starts before the first native submission and ends at the last completion receipt.
It excludes model loading, tokenization and HTTP queuing. First-token delays start at each new submission.
For simultaneous submissions, all requests count as new.
Overlap starts at the first late submission and ends at the last new first token or first original completion.
The gap is the longest interval between consecutive output bursts that intersects the overlap.
The rate pools original output tokens over the overlap intervals. Blank fields mean no original stream.

All 864 requests stopped naturally. Each case produced identical token IDs across policies and repetitions.
All 672 copy responses matched the key. Of 192 agent responses, 176 matched exactly.
The other 16 returned nested arrays or extra JSON whitespace. Equal outputs do not establish model accuracy.
The agent tasks were small relative to the read cap. They do not establish a speed advantage.

All unequal runs reported `pcie_frac` 0.55. Two equal runs and one agent run reported 0.48 or 0.19.
The [launches](starts.jsonl) identify these runs. We retained them in the descriptive results.
Do not use the equal or agent averages to distinguish small timing differences.

## Reproduction

Run `bash steps.sh` here to check the saved results without a GPU.
[Run settings](run-record.txt) identify the build, pack and private profile digest.
The [trial patch](scheduler.patch.xz) and [build parameters](variants.json) describe the isolated variants.
[Native records](runs.jsonl.xz) contain per-slot tokens, prompt progress, output bursts and finish times.
[Trace](trace.xz) and [engine log](engine.log.xz) separate launches by job ID.
[Synthetic fixtures](m5.json.xz) contain the exact input and expected token IDs.

For a new run, use an idle card and the matching pack and profile.
Run each job from [starts.jsonl](starts.jsonl) with the corresponding binary and a fresh output directory.

```sh
taskset -c 2-7,10-15 python3 -B replay.py m5-unequal-r6144t125-1 "$BINARY" "$PACK" "$PROFILE" "$OUT"
```
