# Overlap grouped expert transfers with computation

Design draft for `halo-mistral`. This change adds no runtime path. The goal is to hide transfer waits without pinning the entire expert mapping.

### Implementation plan

- In `src/models/mistral5/model.cpp`, keep the resident selection and `chunk_expert_group_plan` order in `Session::run_grouped_moe`.
- Divide the existing device scratch budget into alternating banks. Recalculate the chunk limit from the capacity of one bank. Do not reduce the resident cache.
- Allocate bounded pinned host staging buffers during session setup. Copy each distinct scratch miss once per chunk. Leave resident pointers alone.
- Queue transfers on a copy stream. Record a ready event after each upload. Make the compute stream wait before it consumes that bank.
- Record a consumed event after `mxfp4_expert_w2_group`. Wait for it before overwriting device storage. Wait for upload completion before reusing host memory.
- Keep the pointer table and row indices valid until their last consumer. Preserve the combine order. Drain both streams on errors and teardown before freeing either bank.

### Decision criteria

Check empty, resident-only, mixed and repeated-expert chunks across bank boundaries. Compare greedy tokens with the original build at fixed placement. Measure exposed copy waits, CPU staging time and total prompt and decode time. Reject the design if extra copies or smaller chunks erase the gain.

This design targets device transfers, not the file reads in #127 and #128. Test independently before combining changes. No speed or identity result is available yet.
