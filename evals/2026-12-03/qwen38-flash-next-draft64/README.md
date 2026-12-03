# Flash-Next: a 65,536-token draft vocabulary with two active slots

On one RTX 4090 at 450 W, the draft64 pack completed warm request pairs faster than stock at both depths.
The stock pack used the full draft vocabulary. Both packs used Qwen3.8-Flash-Next UD-IQ3_XXS, int8 KV and `--spec 8`.
The verifier still scored the full vocabulary. This experiment does not change the reference UD-IQ4_XS pack.

| Prompt tokens per slot | Stock, combined tok/s | Draft64, combined tok/s | Change | Stock → draft64, ms drafting per window |
|---|---:|---:|---:|---:|
| ~62K | 153.4 | 170.3 | +11.0% | 5.71 → 2.46 |
| ~259K | 106.6 | 116.0 | +8.8% | 5.81 → 2.44 |

[Per-pair observations](pairs.csv) from engine revision [`5a4c144`](https://github.com/T-Crypt/halocline/commit/5a4c144b7fb42d5236e2aef8f54b4a5cc3a14d2b).
These are warm HTTP rates, not cold-prefill results or a vocabulary-only speedup.

## Make the candidate

Start from a complete Flash-Next MTP pack without a draft subset. Run the commands from the repository root on Linux.
Choose a new output name. Allow space for a full copy if the filesystem cannot share file extents.

```sh
study=evals/2026-12-03/qwen38-flash-next-draft64
python3 "$study/make_variant.py" QFN-UD-IQ3_XXS.halo QFN-UD-IQ3_XXS-draft64.halo
python3 tools/model_file.py verify QFN-UD-IQ3_XXS-draft64.halo --section meta --section mtp/draft_vocab
```

The script checks the ordered token strings against the tested Flash-Next vocabulary.
It adds the [shipped ID list](../../../tools/draft_vocab/data/README.md) as `mtp/draft_vocab` to a separate copy.
It sets `mtp.draft_vocab` in the copy's metadata. It never opens the input for writing or replaces an existing output.
When this UD-IQ3_XXS pack loads, look for `draft head over 65536 tokens (rows read from the main head)`.

## Compare on another machine

1. Use a dedicated two-slot test server. Start a fresh process for each pack in this order: stock, draft64, draft64, stock.
2. Keep the same binary, expert profile, CPU allocation, GPU power limit and server options across launches.
3. Set `--parallel 2 --slot-full-context --max-context 262144 --kv int8 --spec 8 --prompt-cache 2 --prompt-cache-every 0`.
4. Prepare two distinct UTF-8 prompt files at each depth. Use the same files for every launch. Choose requests long enough to observe both slots decoding.
5. Run the client below once per depth and launch. Replace the URL, alias and prompt paths with your test inputs.

```sh
python3 "$study/measure_pair.py" http://127.0.0.1:8092 flash-test typical-a.txt typical-b.txt
python3 "$study/measure_pair.py" http://127.0.0.1:8092 flash-test near-limit-a.txt near-limit-b.txt
```

The client primes each session separately. It then sends two timed pairs and prints counts, response hashes and rates.
It refuses truncated replies, insufficient prefix reuse or a run without observed progress on both slots.
Compare output quality separately for your prompts. Different prompts do not reproduce the original completion lengths or content checks.

## What the observations cover

- Four fresh launches ran stock, draft64, draft64, stock. Each launch repeated each warm depth twice.
- Both slots advanced during every timed pair. Each slot had 262,144 tokens of capacity, not 262,144 occupied tokens.
- Both packs used seven expert workers on eight physical cores. Both used adaptive expert placement and the same 50 GiB memory limit.
- Some timed pairs incurred disk reads and direct memory reclaim.
- Compute each warm rate as `(output0 + output1) / pair_seconds`. The clock spans the first request start through the last response.
- Average all four pair rates for each pack and depth. Include pairs that failed a content check.
- Weight each `draft_ms` by `windows`. The engine reports these window times to two decimal places.
- The `json` and `reasoning` rows are functional checks, not throughput samples. Blank window fields mean no timing sample in this table.
- A `control` launch used stock. A `candidate` launch used draft64.
- `pass0` and `pass1` record the original per-response checks. The long prompts required a recall code and 36 distinct numbered items.

All 48 scored responses stopped naturally. Both packs passed 23 of 24 content checks.
Stock repeated one list item. Draft64 added an unrequested field to one reasoning response.
A separate teacher-forced BF16 comparison reported the following result from `tools/ppl_gate.py --diff`:

```text
rows 25500: identical 25500 (100.00%), same top-1 25500, max |dNLL| 0.000000, max |dKLD| 0.000000, first difference none
```

That comparison scored short, fixed token sequences. It did not test speculative choices during long, concurrent generation.

Automatic placement left different expert-cache capacities after priming. The first stock launch also measured a slower PCIe link during startup.
The startup probes reported 7.4 GB/s for that launch and 26.8 GB/s for the other three.
Against the faster stock launch alone, the warm gains were 9.0% and 6.5%, respectively.
Pin the actual post-prime placement before attributing a difference to the vocabulary alone.
