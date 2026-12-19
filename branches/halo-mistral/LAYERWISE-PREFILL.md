# Reuse expert uploads across adjacent prefill blocks

Implemented. The [State](#state) section describes the shipped behavior. [llama.cpp draft #33946](https://github.com/ggml-org/llama.cpp/pull/33946) groups layers across microbatches. In Halocline, `prefill_chunk` runs `forward_rows` separately for each block. An expert streamed through scratch can require another upload in the next block.

### Implementation plan

- Start with adjacent text blocks, without drafting. Bound the group by a separate memory estimate for F32 residuals, routing records and expert partials.
- Process each layer across the group in causal order. Keep GDP history, convolution state and sparse KV writes in token order.
- Collect each block's routed uses before the grouped expert step. Map each expert to its consumer rows across blocks. Preserve the original selection index for combination.
- In `run_grouped_moe`, schedule each scratch upload before its consumers. Process all queued rows for that expert before reusing the slot. Do not assume the union fits in VRAM.
- Cancellation rule: `r.stop` (`model.cpp:1208`) is read only between prefill blocks, after a block's `forward_rows`
  returned and the stream synced; there is no cancellation point inside `forward_rows` or inside a grouped step.
  A stop drops the next block before its first upload, so no layer state runs ahead of the reported prefix and
  there is nothing to roll back.
- Memory estimate: the shipped change adds no per-block buffers. `streams_` is `R * 3 * kH * 2` (model.cpp:1012)
  and `expert_partials_` is `R * kTopK * kMoeLatent * 4` (model.cpp:1049). At `R = 16` those are 294,912 B and
  491,520 B. The per-row and per-block totals stay in `prefill_row_vram_bytes` and `prefill_scratch_vram_bytes`
  (model.cpp:98, 121), so a grouped estimate is compared against them in code. The reuse window adds one int per
  expert and one per slot, sized by `kGroupScratchBlobs`.
- Keep single-block requests unchanged.

### Checks

Count actual upload bytes, not routing selections. Compare repeated and disjoint expert sets across boundaries. Check logits, state and greedy continuation. Report memory cost, time to first token and decode speed. Reject the policy if residual storage displaces enough cached experts to erase the gain.

### State

Implemented inside `run_grouped_moe` (`src/models/mistral5/model.cpp`). The 2026-12-19 screening run is recorded in `branches/halo-mistral/evals/2026-12-19/layerwise-prefill/README.md`: multi-block prompt (8353 tokens, 5 prefill blocks), control `build135ctl` against reuse `build135`, uploads/bytes/rebinds for conv, struct and prose. Timing is flat and reuse shows no consistent upload reduction on generic prompts (about 13k rebinds per run); the upload-byte benefit is not demonstrated on those runs. The four-configuration protocol in the eval README still needs its full comparison with the instrumented control; the base binary lacks the counters.

What the change does: the scratch slot assignment persists across the grouped chunks of one grouped expert step instead of restarting per chunk. `src/models/mistral5/expert_slot_cache.hpp` holds the policy as pure host code - expert to slot stays bound across chunks, a hit skips the upload, and a full cache evicts the slot with the oldest use stamp. The host test `mistral5_expert_slot_cache_test` pins the hit, eviction, remap and tie rules.

Safety, which the chunk loop enforces:
- The reuse window is one grouped expert step. `slot_expert_`, `expert_slot_` and `slot_stamp_` are session members (`src/models/mistral5/model.cpp`); `ExpertSlotCache` is built per step (`model.cpp:1660`). A slot bound inside a step stays bound across that step's chunks; nothing is promised between steps, so an expert with more consumers than slots keeps its upload only while the consumers are inside one step.
- A slot's bytes live in the scratch blob that uploaded them. A hit reuses that blob's pointer; a rebind queues the upload into the same blob on the compute stream.
- Before a rebind overwrites a slot's bytes, the earlier readers of that slot are ahead of the copy on the same compute stream, so the copy cannot run before they finish.
- Within one chunk the chunk planner still limits distinct scratch experts to the scratch blob count (`kGroupScratchBlobs`), which is also the slot cache capacity.
- Arithmetic is unchanged: the combine step reads the same pointer table, and each expert's bytes are identical.

Cancellation rule: cancellation is checked only between prefill blocks, after `forward_rows` and the stream sync. There is no check inside `forward_rows` or inside a grouped step; the chunk loop queues only asynchronous copies and kernels on the compute stream, so the next block boundary stops the request.

Layer-major grouping across blocks is the measured follow-up, not this change: it needs the separate memory estimate the plan asks for, `R * 3 * kH * 2` bytes of residual streams and `R * kTopK * kMoeLatent * 4` bytes of expert partials per extra block. This change removes the repeated upload those blocks would pay while adding no device allocation: the slot cache reuses the same scratch blobs, and its host table is `kExperts` ints.
