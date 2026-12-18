# Share index keys across verification rows

Design only. [llama.cpp #33993](https://github.com/ggml-org/llama.cpp/pull/33993) proposes a small-batch tile for the four-head lightning indexer. Halocline groups top-k selection but still launches one score kernel per query row in `Session::forward_rows`.

### Implementation plan

- Add a BF16 multi-row scorer in `src/models/mistral5/kernels/indexer.cu`. Start with adjacent rows of one verification window.
- Load each key tile once. Reuse it across queries while retaining independent weights and accumulators for each row.
- Enforce the causal limit `pos + row + 1` per query. Write into the existing score layout using `max_ctx_` as the stride. Leave top-k and tie ordering unchanged.
- Preserve the existing reduction tree. Keep BF16 keys in their original format until conversion to float. [llama.cpp #35101](https://github.com/ggml-org/llama.cpp/pull/35101) explains why narrowing through half can reverse close scores.

### Acceptance checks

Compare every valid score and ordered index against the current kernel. Include partial tiles, cutoff ties and large finite keys. Check long-prefix verification time and register pressure. Reject a tile that slows single-row decode. No performance claim.
