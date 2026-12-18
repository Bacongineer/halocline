# Clear written cache rows instead of the entire context

Design only for `halo-mistral` at `20d1888`. See [research item 9](RESEARCH-speed-quality-attention-vision.md#L905). Focus on repeated short requests with a large configured context. This does not reduce allocated VRAM.

### Starting point

In `src/models/mistral5/model.cpp`, `Session::init` calls `clear_state_gpu`. The first position-zero request calls it again through `reset_state`. Every new sequence clears the maximum capacity of every sparse layer, regardless of the previous sequence length.

### Implementation plan

1. Start with a host test for an exclusive dirty end. Write a verification window, reject its last rows, then reset. The cleared interval must include the rejected rows. A tracker based on committed length must fail this test.
2. Keep the full initialization clear. Track separate target and drafter high-water marks. Advance before enqueueing writes so partial failures cannot hide dirty cells.
3. Cover `forward_rows`, `mtp_step`, `mtp_history_row` and `mtp_history_row_embed`. Include restored cache ranges. Never lower either bound during rollback or a shorter checkpoint restore.
4. Extract the range calculations from `clear_state_gpu`. Keep full clears for GDP and convolution state. Preserve all host resets in `reset_state`.
5. For BF16, clear K and V separately at their original capacity strides in each sparse layer. Clear index keys separately. FP8 uses `kKvRowBytes` and `kIndexerRowBytes`. Draft KV stays BF16 even with FP8 index keys.
6. Queue clears on `stream_`. Reset bounds only after successful submission. Propagate errors and prevent reuse after an incomplete reset.

### Completion criteria

Extend `mistral5_verify_state_test` with empty, full, aborted and repeatedly reset prefixes. Poison the written rows in a GPU fixture. Require zeroes throughout each dirty interval and intact guards outside it. Compare the next response against a fresh session, including draft rejection and image-to-text transitions.

Measure reset time and request latency across fixed and varying context sizes. Reject any stale read or cross-request difference. Do not trade isolation for speed.
