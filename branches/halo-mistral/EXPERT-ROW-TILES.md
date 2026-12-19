# Reuse MXFP4 weights across routed rows

Design only. [llama.cpp #34768](https://github.com/ggml-org/llama.cpp/pull/34768) explores few-row MXFP4 multiplication. [Draft #26977](https://github.com/ggml-org/llama.cpp/pull/26977) sizes tiles from routed work per expert. Use the actual contiguous runs in Halocline instead of a batch-wide estimate. Do not adopt Q8_1 activation quantization.

### Implementation plan

- In `run_grouped_moe`, split each expert run into tiles of up to four uses. Stop at scratch chunk boundaries. Keep original row and selection indices.
- Account for tile metadata in the prefill memory estimate. Leave singleton runs and single-token decode on the current path.
- In `mxfp4_group.cu`, assign a warp to an output row and a tile. Load each lane's code and scale once per iteration. Apply them to separate activation rows with independent accumulators.
- Preserve the lane order, warp reduction, clamp, BF16 rounding and final selection order. Write each result to its original destination.

### Checks

Extend `prefill_parity_test` with repeated experts, partial tiles and chunk boundaries. Require bitwise parity against grouped and scalar results. Check register spills, kernel time and end-to-end latency across different routing distributions. No speed claim.

## State: implemented, GPU checks pending

The planner lives in `src/models/mistral5/expert_tiles.hpp`: `plan_expert_tiles` splits one chunk's sorted run into
tiles of at most `kExpertTileMax` (4) uses and `tiles_all_singleton` routes all-singleton chunks back to the
current per-use launch. `run_grouped_moe` builds a persistent device tile table (one `Mxfp4Tile` row per chunk
use; every use of a tile repeats the tile's chunk-local `first`/`count` and the first use carries the expert's
blob pointer) and uploads one row per chunk. The table is sized `kGroupEntries * sizeof(Mxfp4Tile)` and booked in
`session_fixed_vram_bytes`.

The tile kernels in `mxfp4_group.cu` assign one warp per (use, output column); only a tile's first use computes,
decoding the weight row once in the per-use kernels' chunk order and applying it to the tile's activation rows
through independent register accumulators, so each use's sum runs the per-use kernels' lane order, warp_sum
butterfly, clamp, BF16 rounding and destination exactly. Combine is unchanged, so the selection order is
unchanged. `prefill_parity_test`'s GPU fixtures cover tile-versus-grouped bitwise parity, partial tiles and
chunk boundaries (pending a GPU window, like the rest of the grouped parity suite).

Host tests (both pass, no card): `mistral5_expert_tiles_test` covers the planner's run splitting, tile cap,
coverage and routing decision; `mistral5_expert_tile_ref_test` checks the kernel-ordered float sum against a
double-precision reference (1e-4) and the tile-table structure `run_grouped_moe` builds. SASS:
`gates/expert-row-tiles/sass-compare.txt` pairs `mxfp4_group.cu.o` against the stacked base's object: the
existing kernels hash identical, only the two tile kernels are new. Register spill, kernel time and
end-to-end numbers are pending the GPU window.
