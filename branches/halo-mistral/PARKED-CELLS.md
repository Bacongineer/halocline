# Restore Mistral sparse cells when a conversation returns

Design only for `halo-mistral` at `20d1888`. Target alternating conversations that otherwise repeat prefill. Start with text, BF16 KV and `--spec 0`. Do not change cache defaults or introduce a new persistence format implicitly.

### First failing control

Park conversation A. Process B on the same slot. Resume A. Require a successful cell capture and restore before checking the continuation. Matching text alone can hide a full prompt replay.

### Implementation plan

1. Trace `capture`, `park_current` and `restore_image` in `src/program/serve/session_engine.cpp`. The defaults in `include/halo/model/adapter.hpp` estimate zero cell bytes but return `NotImplemented` for cell transfers.
2. Implement `parks_cells`, `cells_bytes`, `save_cells` and `restore_cells` together in the Mistral `Session`. Advertise support only for validated layouts. Keep GDP, convolution and tail ownership in `running_state` and `running_restored`.
3. Define a checked per-layer layout for K, V and index keys. Use the sparse layer ordinal and the original capacity strides in `forward_rows`. Save only the committed prefix. Use the same layout for admission estimates and copies.
4. Audit `ConversationKv` and `src/core/conversation_store.cpp` before enabling persistence. Its pooled data assumes floating-point rows and pooled prefix lengths. Do not reinterpret per-token BF16 keys as that field. Require an explicit compatible layout and round-trip test, or restrict the first version to RAM with a real disk exclusion.
5. Validate the entire image before any device write. Check model identity, format, layer count, extents and byte lengths. Synchronize copies before releasing host storage. Never adopt a partial restore.

### Completion criteria

Extend `tests/core/conversation_validation_test.cpp` with truncated and wrong-format images. Test distinct prefixes, cancellation and eviction. Compare next logits against fresh prefill and verify the captured byte estimate. Record restored tokens, RAM use and switch latency. Reject a design that bypasses memory admission or only improves same-slot reuse.
