# Reuse MXFP4 weights across routed rows

Design only. [llama.cpp #34768](https://github.com/ggml-org/llama.cpp/pull/34768) explores few-row MXFP4 multiplication. [Draft #26977](https://github.com/ggml-org/llama.cpp/pull/26977) sizes tiles from routed work per expert. Use the actual contiguous runs in Halocline instead of a batch-wide estimate. Do not adopt Q8_1 activation quantization.

### Implementation plan

- In `run_grouped_moe`, split each expert run into tiles of up to four uses. Stop at scratch chunk boundaries. Keep original row and selection indices.
- Account for tile metadata in the prefill memory estimate. Leave singleton runs and single-token decode on the current path.
- In `mxfp4_group.cu`, assign a warp to an output row and a tile. Load each lane's code and scale once per iteration. Apply them to separate activation rows with independent accumulators.
- Preserve the lane order, warp reduction, clamp, BF16 rounding and final selection order. Write each result to its original destination.

### Checks

Extend `prefill_parity_test` with repeated experts, partial tiles and chunk boundaries. Require bitwise parity against grouped and scalar results. Check register spills, kernel time and end-to-end latency across different routing distributions. No speed claim.
