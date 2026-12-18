# Trade prefill workspace for expert cache capacity

Design draft for `halo-mistral`. The current session allocates row buffers before it sizes the GPU expert cache. Short prompts may leave much of that workspace unused during decode.

### Implementation plan

- Extract the row selection in `Session::init` into a host helper in `src/models/mistral5`. Keep the current policy as the control.
- Use `prefill_row_vram_bytes` and `session_fixed_vram_bytes` to predict the remaining slots per layer for each candidate. Reconcile estimates against the actual allocations. Do not charge memory twice if the free-memory sample already excludes it.
- First test smaller blocks using the existing diagnostic override. Do not infer future prompt length at session creation.
- Compare a cache-biased policy against the control at the same context. Preserve the reserve, minimum verification width and cache-off behavior. Choose a smaller block only if it buys complete slots across layers.
- Retain `prefill_rows_` as the common allocation bound, chunk limit and pointer stride. Do not resize live buffers during a request.

### Decision criteria

Check memory thresholds on both sides of each step. Compare estimated and actual slot counts with and without the draft layer. Check greedy identity across chunk boundaries. Record cache hits, time to first token and generation speed separately on short and long requests.

Extra chunks can slow long prompts. Reject a default change without workload evidence. This proposal includes no runtime change or measurement and does not depend on the read-ahead drafts.
