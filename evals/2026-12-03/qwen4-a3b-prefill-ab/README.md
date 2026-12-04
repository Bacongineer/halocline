# A3B against Flash-Next at depth, same profile and KV, 2026-12-03/04

Ticket 27PNFRV item 6: a like-for-like prefill/decode comparison instead of the short-prompt numbers. Both models on
the console path, 262,144 context, int8 KV, `--spec 8`, `--fit-max-tokens`, each model's own shipped 10,000-slot
profile, the same bench document (`local_bench/bench_prompts.json`) with a fresh nonce so no prompt cache matches.
Two runs per arm, in one session per model (A3B first, then Flash-Next; they cannot both hold the card).

| arm | A3B (99b7cc8c) | Flash-Next (aa156951) | ratio |
|---|---|---|---|
| prefill 16K (run 1 / run 2) | 8,423 / 11,338 t/s | 4,788 / 6,111 t/s | 1.8x |
| prefill 64K (run 1 / run 2) | 12,090 / 12,103 t/s | 6,553 / 6,681 t/s | 1.8x |
| decode, 33K prompt, 256 tokens | 213.9 / 207.2 t/s | 72.4 / 122.4 t/s | 1.7-2.9x |

Reading: the A3B's prefill is *already* about 1.8x Flash-Next's at both depths, so the "prefill gap" in the ticket is
not a deficit against QFN; it is headroom against the model's own theoretical margin (half the active parameters).
The first run of each arm is cold (JIT + clocks), hence the pairs. Flash-Next's decode at 33K is a placement result,
not a kernel one: its 512-expert pack leaves ~0 VRAM after the 262K KV, so it streams experts (the server log shows
`hit=29.9%` on a tiny prompt), while the A3B's 256-expert pack keeps 98% resident.

Method and scripts: `bench_prefill.py`; raw JSON in `before-a3b.json` and `before-flashnext.json`. A3B was served
directly on :8099 by the console; Flash-Next was swapped in through the console gateway (:9785) and benchmarked on
:8092.

Caveat: one session per model, two runs each, no ABBA interleave (the card holds one model at a time). Enough to place
the two models; not enough to resolve a 5% change.

## After the KV experiments (console restored, 2026-12-04 06:00)

The console model was taken out and put back several times for the KV runs; one bench afterwards, same protocol:

| arm | value |
|---|---|
| prefill 16K | 8,466 t/s |
| prefill 64K | 12,122 t/s |
| decode, 33K prompt | 195.5 t/s |

Within last night's two-run spread (8,423-11,338 / 12,090-12,103 / 207-214), so the console is back to its baseline.
`after-console-restored.json`.
