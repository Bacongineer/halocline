# Skip sparse selection when the whole prefix fits

Design only. [NemoChonk in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/87a9305f08205364d0b1c3fcee77ef72f6477501/src/models/nemochonk.cpp#L321-L351) stores each index key but skips ranking when every key fits. Halocline still sorts these keys in `indexer_topk_kernel`. The selected set is identical, but the reduction order may differ.

### Implementation plan

- In `src/models/mistral5/model.cpp`, classify each row by its causal length, not the allocated context. Split a mixed block where that length exceeds `kSparseTopK`.
- Keep key projection, normalization and cache writes for every row. Later queries still need those keys.
- For eligible rows, omit index query and weight projections, scoring and sorting. Let the attention kernel visit consecutive positions without an index table.
- Preserve the existing ranked path beyond the cutoff. Start with BF16 target attention. Treat the drafter and FP8 as separate follow-ups.

### Acceptance checks

Test immediately below, at and above the cutoff, including a block that crosses it. Check later retrieval after an early bypass. Compare logits and greedy output against score-ordered attention. Require a quality gate for any numerical drift. Measure short prompt and decode latency separately. No speed claim or default change.
