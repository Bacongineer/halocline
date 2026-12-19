# Expert row tiles: tile versus singleton windows (pending the GPU window)

Protocol for branches/halo-mistral/EXPERT-ROW-TILES.md. Not run yet: the GPU is occupied by the serving engine.

Card: NVIDIA RTX 6000 Ada. Power limit before each measured arm: `nvidia-smi -q -d POWER | grep -E 'Power Limit|Draw'`
and `nvidia-smi -pl <W>` to restore the standing limit; record the limit value in every result row.

## Arms and order

ABBA order per pair (singleton S, tiles T): S T T S, one fresh session per pair, three pairs per configuration.
Configurations: expert-window decode and mixed prefill, `HALO_MISTRAL_TC` off and on, and the tile-budget sizes
from the design table (`tiles = ceil(rows / 3), ceil(rows / 6), ceil(rows / 12)`).

1. Bit parity: `--mxfp4-solo` against the tile path on every tile-shaped case in
   `tests/models/mistral5/prefill_parity_test.cpp`. Outputs must be equal; a mismatch stops the evaluation.
2. Window counts: `expert windows` counter per arm; the tile budget line bounds the tile count.
3. Throughput: tokens/s and windows/s per arm; the pair median is the pair result.
4. Shared memory: per-block usage of `mxfp4_group_tile_kernel` against the design table, and the resident-block
   ceiling from the occupancy report.

## Results

| Arm | TC | rows | tiles | power limit (W) | parity | windows S/T | tok/s S | tok/s T | smem (B) |
|---|---|---|---|---|---|---|---|---|---|
| pending | | | | | | | | | |

Decision criteria per the design doc: adopt the tile window where the window reduction holds without an
occupancy loss that offsets it; keep the singleton fallback for shapes below the tile floor.
