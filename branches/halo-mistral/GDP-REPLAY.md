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
