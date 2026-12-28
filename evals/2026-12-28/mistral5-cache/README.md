# NemoChonk text checkpoint comparison

Run `sh evals/2026-12-28/mistral5-cache/steps.sh BASE NEW PACK PROFILE` from the checkout with the test dependencies installed. Use an idle Ada card and a clean output directory. The script starts native processes only. It does not restart a service. The pack and the expert profile are not included.

[Results](results.txt) · [Builds and placement](run-record.txt) · [Regression checks](checks.txt)

Each process starts cold. The two builds use the same three-checkpoint budget, expert placement and greedy prompts. The engine reserves the final prompt token for generation. `match` is the slot's offer. `reused` is the restored prefix, checked against `RESUME`, `REUSED` and `DONE`. The timings come from `DONE`, not the model load. RSS samples include the whole process, not just the checkpoints.

- `retry` and `repeat` submit identical prompts. `edit` changes the digits near the end of the user message. `early` changes the padding near the start.
- `append` and `append2` extend the conversation. `rollback` returns to the edited prompt. The additional save increases append time here. It also displaces the exact turn under this budget, leaving the earlier tail.
- `split` writes `ab` as two tokens. `replay` sends the same bytes with the tokenizer's single token. The candidate retains the split, so its physical count exceeds the canonical count.
- The last pair runs concurrently on separate slots. Both must emit more tokens after both have started and before either finishes. `reads` lists the scheduled read boundaries. The final `retry` and `edit` values are slot offers, not additional generations.

The reply checks compare all generated token IDs, including the stop token, with the expected answers. These traces do not establish general throughput or model quality.
