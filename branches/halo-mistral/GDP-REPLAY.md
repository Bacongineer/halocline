# Replay accepted GDP updates after draft rejection

Design only. [llama.cpp #35025](https://github.com/ggml-org/llama.cpp/pull/35025) proposes recurrent replay for NemoChonk. Its Metal results do not predict Ada performance. Halocline already supports partial rollback. The opportunity is to reduce intermediate snapshots, not to add rollback support.

### Implementation plan

- Keep the pre-window GDP and convolution snapshot in `Session::decode_window`. Leave single-row decode unchanged.
- In `forward_rows`, retain the raw convolution inputs, decay and beta per layer and verification row. Bound this journal by the verification width. Do not reuse scratch that another layer overwrites.
- In `settle`, derive the retained row count from `pos - pend_pos_`. Keep the live state on full acceptance. Restore the initial snapshot on complete rejection.
- For a partial prefix, restore that snapshot and replay only retained rows. Apply convolution and all three GDP updates in their original order. Do not rerun expert routing or advance MTP history twice.
- Invalidate pending records on reset or external state restoration. Update workspace accounting before changing the slot allocation.

### Checks

Compare every prefix against the current slot implementation. Check recurrent state, convolution history, logits and the next draft. Measure snapshot traffic and replay cost across acceptance rates. Reject the change if frequent rejection erases the savings.

### State

Implemented on top of the plan. What the code does today, per review point 1:

The journal replaces the per-row snapshot buffers. `state_slots.hpp` and `verify_state_test.cpp` still encode the per-row slot schedule (`state_restore_slot` picks slot `kept`), and `journal.hpp` carries the journal's slot math and byte estimate. `session_fixed_vram_bytes` now sizes one snapshot slot pair (`kGdpLayers` rows of GDP and conv state) plus `journal_bytes(kJournalSlots)` - the journal bytes are inside the fixed footprint. The four-row-per-buffer allocation (`kMaxWindow * kGdpLayers * ...`) is gone, so the draft window's slot buffers shrink to one snapshot; `journal_T_` counts the journalled rows.

Per review point 2: `journal_T_` is cleared at the start of every captured window and inside the `settle` restore branch for every branch that ends a captured window: full acceptance, complete rejection once the snapshot is restored, and every partial prefix in between. A new window re-journals from zero, so replay data never survives `settle`.

Journal content per row: the raw q/k/v convolution inputs, decay and beta - the inputs the GDP update consumes, not its outputs. A rollback that restores the snapshot re-runs convolution and all three GDP updates for the journalled rows in their original order; the full-acceptance, complete-rejection and partial-restore branches all keep the current per-row slot commit and restore, so no branch skips a state update. The GPU equivalence arms in `branches/halo-mistral/evals/` run with the consolidated exclusive-window benchmarks; the host test `mistral5_journal_test` pins the slot rule (empty/partial/full/mismatch, with the 127 -> 1 saturation control that a wrapping counter would report as a fresh journal) and the byte estimate against the one-slot baseline.
