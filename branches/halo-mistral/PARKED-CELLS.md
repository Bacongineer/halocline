# Restore Mistral sparse cells when a conversation returns

Design only for `halo-mistral` at `20d1888`. Target alternating conversations that otherwise repeat prefill. Start with text, BF16 KV and `--spec 0`. `--spec 0` sets `lreq.draft = false` (`src/program/generate/adapter.cpp:363`), so the first version expects no draft layer. Do not change cache defaults or introduce a new persistence format implicitly.

### First failing control

Park conversation A. Process B on the same slot. Resume A. Require a successful cell capture and restore before checking the continuation. Matching text alone can hide a full prompt replay.

### Implementation plan

1. Trace `capture`, `park_current` and `restore_image` in `src/program/serve/session_engine.cpp`. The defaults in `include/halo/model/adapter.hpp` estimate zero cell bytes but return `NotImplemented` for cell transfers.
2. Implement `parks_cells`, `cells_bytes`, `save_cells` and `restore_cells` together in the Mistral `Session`. Advertise support only for validated layouts. Keep GDP, convolution and tail ownership in `running_state` and `running_restored`.
3. Define a checked per-layer layout for K, V and index keys. Use the sparse layer ordinal and the original capacity strides in `forward_rows`. Save only the committed prefix. Use the same layout for admission estimates and copies.
4. `ConversationKv` mapping, pinned (`include/halo/core/conversation_cache.hpp:191-198`). The 256-byte BF16 indexer key rows are saved in `k_scale`; `v_scale` stays empty; no field is reinterpreted. `pooled` is not used for them: it is sized as `rows * idx_dim * sizeof(float)` (`src/core/conversation_store.cpp:705`), so the image reports `pooled_rows = 0` with an empty `pooled` buffer, and the store derives `pooled_rows` from its own `row_cells_` (`conversation_store.cpp:802,936,1276-1278`), never from the parked image. `format` stays the store's KV format id (0 = BF16) and `page_size` carries `mistral5::kPageSize`, the only page size this shape has. `idx_dim = 256` is the indexer width. No scores or selection metadata are saved.
5. Validate the entire image before any device write. Check model identity, format, layer count, extents and byte lengths. Synchronize copies before releasing host storage. Never adopt a partial restore.

### Completion criteria

Extend `tests/core/conversation_validation_test.cpp` with truncated and wrong-format images. Test distinct prefixes, cancellation and eviction. Gate a parked resume against fresh prefill on the complete greedy token stream through decode, at the same `--seed`, not only the next logits, and verify the captured byte estimate. Record restored tokens, RAM use and switch latency. Reject a design that bypasses memory admission or only improves same-slot reuse.
