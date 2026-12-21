# Fixed widths versus the policy

No single width won on all three prompts. Keep the current policy.
This screen used one RTX 4090 at 450 W, driver 620.85.02, and the Release engine at `11fd002780f5826eab467315bdb24ddb785adbb3`.
The executable SHA256 was `482efadf6904cd1d03a210dfdea3fb766f36225677b36a513e1e213868c45f15`.
See [the replay record](run-record.txt) for the build command, model and separate correctness checks.
The service stayed inactive with zero restarts. Its last activation was 2026-12-18 20:59:43 EST.

## Method

Each series had its own Berth allocation. Each arm started a fresh engine.
Each engine ran prose, JSON continuation and a repeated color pattern in that order.
The policy observes earlier requests in that process. Each request read its entire prompt without reuse.
The three prompts use Tekken IDs from the model. They are completion probes, not chat quality tests.

Each ABBA block compares the policy with one cap. All four arms used logging, context 8192 and `--spec 4`.
Each had 124 slots per layer across 29 layers. All greedy replies matched for each prompt across all 17 processes.
Every reply reached the 48-token limit. The color prompt deliberately produced a three-token cycle.
The separate `--spec 0` control had 130 slots per layer across 28 layers and no log.
It is not a matched timing arm.

`windows.txt` groups native excerpts by series, process index and cap. Minus one means no MTP. Zero means policy.
Each group contains the startup fields, completion records, expert placement and complete request and window logs when enabled.
Use `from_sfx` in each `W` row for lookup use. The session adapter prints a constant `lookup=0` at startup.
The first policy arm used lookup in five windows on the color prompt. The forced arms disable lookup.

## Results

See [low.txt](low.txt) and [high.txt](high.txt). Each `ABBA` row gives the prompt, cap and within-series identity check.
It then lists the four decode times per emitted token in milliseconds, policy mean, forced mean and percentage change.
The percentage is `100 * (forced / policy - 1)`. Negative means less time.

- Width 1 took 26.94 ms per prose token versus 30.99 for its controls. The controls ranged from 28.66 to 33.32.
- Width 1 cost 18.01% more time on JSON and 55.28% more on the color cycle.
- Width 2 took 3.74% less time on prose but more on both other prompts.
- Width 3 took more time on all three prompts.
- Width 4 took 4.96% less time on the cycle but 27.25% more on prose and 5.09% more on JSON.

These numbers include diagnostic overhead. They do not predict an unlogged speedup or justify a new default.
`T1` through `T4` count actual widths. The requested and drawn columns count MTP proposals.
Accepted and offered counts include lookup. SHA256 covers the comma-separated decimal token IDs without a newline.
`restore_ms` sums the draft-side copy times. Decode-side times were zero here. The separate session test exercises that caller.

## Reproduction

Use the build and pack from `run-record.txt`. Set `PACK` to the model path.
Use an idle card and a new directory for each series. Run from the checkout root with Python assertions enabled.
Each launch prints the system load averages. The one-minute samples below follow process order.

```sh
E=branches/halo-mistral/evals/2026-12-19/draft-window
python3 "$E/widthstudy.py" build/bin/halocline "$PACK" width-low low
python3 "$E/score_width.py" width-low low
python3 "$E/widthstudy.py" build/bin/halocline "$PACK" width-high high
python3 "$E/score_width.py" width-high high
```

```text
low  0.428 0.548 0.538 0.575 0.641 0.616 0.647 0.702 0.901
high 0.618 0.597 0.579 0.613 0.592 0.575 0.609 0.669
```
