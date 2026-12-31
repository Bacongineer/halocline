# Mistral 5: long prompt reads beside a running stream

A larger read budget kept group time close to drain but left longer pauses than a smaller budget.
These native trials used NemoChonk IQ3_S on one RTX 4090 at 450 W. The PR still drains scheduled reads first.

## One fresh 128K prompt

One 131,072-token prompt joined after the existing stream emitted at least 96 tokens.
The [results](results.csv) show medians of two runs in opposite orders. Each gap is the longest pause in that run.
TTFT measures time to the new first token. Group time includes the original stream's work before the join.

| Schedule | Worst existing gap (s) | Existing tokens/read second | New TTFT (s) | Group (s) |
|---|---:|---:|---:|---:|
| `drain` | 21.519 | 0.000 | 21.519 | 25.906 |
| `r16384t125` | 2.865 | 27.775 | 23.804 | 25.732 |
| `r6144t125` | 1.191 | 28.264 | 27.110 | 28.568 |

`rN` caps aggregate prompt rows while a slot can decode. Otherwise the full model budget applies.
`t125` targets 12.5% of the preceding read time in whole decode windows. This does not bound elapsed time.
With 6,144 rows, the existing stream finished early in both runs. The rate still includes the entire read interval.
With 16,384 rows, a single 8K or 16K prompt finished reading before the stream could advance.

## Longer reads, continuations and bursts

At 512K, the median gap fell from 98.33 s with drain to 2.81 s with 16,384 rows.
New TTFT rose from 98.34 to 101.05 s. Group time was 102.75 and 102.49 s, respectively.
The stream finished before the 512K read ended in both mixed schedules. The 512K case was fresh only.

After a 128K prompt and its answer, the next turn required only 4,096 new rows.
All three schedules paused the existing stream for about 0.92 s.
With four streams running, a 4K prompt arrived alongside a 32K prompt.
The 4K request got its first token after 2.46 s with 16,384 rows versus 5.99 s with drain.
That burst had one run per schedule.

[Launches](starts.jsonl) include different PCIe probe values, even within the 128K and 512K comparisons.
Do not interpret small group-time differences as a speedup. These are not HTTP or long-context quality tests.
See the [individual measurements](measurements.csv) and [run record](run-record.txt) for settings, definitions and replay.
