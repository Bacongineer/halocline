# GDP with drafting enabled

Both ABBA series matched the first 160 tokens of the natural control. All eight launches offered and accepted drafts.
The [run record](run-record.txt) includes each native `DONE` line, load averages and memory counters. The GPU limit was 450 W.

Do not pool the series. The first control read 31,795,470,336 bytes during the request. Its decode rate was 18.02 tokens/s against 34.78 for the last control.

In the second series, the controls averaged 34.96 tokens/s. The candidates averaged 36.66 tokens/s, or 4.86% more. The control spread was 0.73% of the control mean.
Each candidate exceeded both controls. But file reads, page reclaim and draft counts differed. Both candidates offered 112 drafts against 110 for each control.
This single prompt does not isolate the kernel effect or establish a general speed gain.

## Reproduction

Use the [build commands](../../2026-12-19/gdp-active/) on the two revisions in the record. Use an idle RTX 4090 and the same pack.
Start each engine separately. Do not reset the file cache between launches.

```sh
build/bin/halocline --serve --model "$PACK" --max-context 8192 --expert-cache 500 --spec 4
```

Run `python3 steps.py natural` to print the control request. Send the line after `READY`. Send `QUIT` after `DONE`.
Save stdout and stderr separately. Check both with `python3 steps.py natural OUT ERR`.

The control stopped at 518 tokens. The full reply repeated wording and failed the diversity check. Do not use its rate.
The measured prefix had 103 distinct tokens and no repeated five-token sequence.

Use `timed` instead of `natural` for the ABBA runs. Run control, candidate, candidate and control in each allocation.
Wait for the engine to exit before the next launch. Each launch needs at least 52 GiB of available RAM.
Record the change in `/proc/PID/io` and `/proc/vmstat` from the request through `DONE`. The VM counters cover the host, not just the engine.
Run `python3 steps.py` to score the recorded rows. Divide the token count by native decode time, not total request time.
