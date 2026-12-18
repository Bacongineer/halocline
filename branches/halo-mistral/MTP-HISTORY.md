# Batch draft history projections during text prefill

Design only. [llama.cpp #35052](https://github.com/ggml-org/llama.cpp/pull/35052) covers built-in NemoChonk MTP weights, not this optimization. Halocline already loads them. The local opportunity is in `Session::update_mtp_history`, which calls `mtp_history_row` repeatedly.

### Implementation plan

- Start with BF16 text prefill. Leave single-token drafting, verification settlement and image embeddings unchanged.
- Collect consecutive token and hidden-state pairs in bounded tiles. Handle a pending tail from the previous chunk first. Pair each remaining hidden row with the following token, never its own token.
- Use the existing multi-column BF16 projection path for the MTP input projection and key, value and index projections. Preserve normalization and cache write order. Do not introduce tensor-core activation rounding.
- Retain the final hidden row as the next tail. Include the temporary buffer cost in session sizing before allocating expert slots.

### Checks

Compare cache bytes, tail position and subsequent draft IDs against row-wise history. Include a single-row chunk, an uneven last tile and a continuation. Measure prefill time, draft acceptance and expert cache capacity separately. Keep the original behavior if workspace costs outweigh projection reuse.
