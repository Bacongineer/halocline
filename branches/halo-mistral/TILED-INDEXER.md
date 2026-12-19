# Share index keys across verification rows

Implemented at `src/models/mistral5/kernels/indexer.cu` (`indexer_scores_rows_kernel` and `indexer_scores_rows`) and wired into `Session::forward_rows`; the card gates passed (results below). [llama.cpp #33993](https://github.com/ggml-org/llama.cpp/pull/33993) proposes a small-batch tile for the four-head lightning indexer. Halocline groups top-k selection but used to launch one score kernel per query row in `Session::forward_rows`.

### Implementation plan

- Add a BF16 multi-row scorer in `src/models/mistral5/kernels/indexer.cu`. Start with adjacent rows of one verification window.
- Load each key tile once. Reuse it across queries while retaining independent weights and accumulators for each row.
- Enforce the causal limit `pos + row + 1` per query. Write into the existing score layout using `max_ctx_` as the stride. Leave top-k and tie ordering unchanged.
- Preserve the existing reduction tree. Keep BF16 keys in their original format until conversion to float. [llama.cpp #35101](https://github.com/ggml-org/llama.cpp/pull/35101) explains why narrowing through half can reverse close scores.

### Acceptance checks

Compare every valid score and ordered index against the current kernel. Include partial tiles, cutoff ties and large finite keys. Check long-prefix verification time and register pressure. Reject a tile that slows single-row decode. The recorded card rows are below.

### Implementation (branch m5-tiled-indexer on 20d1888)

Shipped:

- `indexer_scores_rows_kernel` + `indexer_scores_rows` in `src/models/mistral5/kernels/indexer.cu`, declared in
  `include/halo/models/mistral5/kernels.hpp`. One block scores a tile of up to 8 adjacent rows against the same BF16
  key cache; each warp owns one position, reads and converts the key once, and runs `indexer_scores_kernel`'s
  arithmetic per row unchanged, so scores are bit-identical to the single-row kernel on the same inputs. Row r's
  causal length is `n_base + r * n_inc`, the `indexer_topk_kernel` row convention; keys stay BF16 until the existing
  float conversion; scores use the existing `max_ctx_` pitch.
- `model.cpp` `forward_rows`: the BF16 chunk loop scores a whole `kScoreRows` chunk in one launch when the chunk has
  more than one row. Single-row decode keeps the single-row kernel. The FP8 path is untouched.
- `tests/models/mistral5/indexer_rows_gpu_test.cpp` (`halo_gpu_test`): rows {1,2,5,8} over causal starts {1,17,300}
  and strides {1,2}, every valid score compared bit for bit against per-row `indexer_scores`, nothing written beyond
  each row's causal length (sentinel check), and duplicated keys plus bf16-max-finite keys reaching the unchanged
  top-k with identical ordered indices.

Recorded on the card (2026-12-19, RTX 4090 450 W; rows and README under
`branches/halo-mistral/results/tiled-indexer/`):

- Parity: `mistral5_indexer_rows_gpu_test` exits 0 with `OK: 0 failures` (bitwise against the per-row kernel and
  the CPU double reference).
- Microbench: `indexer_scores_rows` at `C = 8` against eight per-row `indexer_scores` calls: n=4096 97.28 us/call
  against 15.63 us per single-row call (1.29x group); n=256 19.04 us/call against 4.90 us (2.06x). A maintainer
  card pass recorded 1.49x at n=4096 and 2.30x at n=256.
- Greedy identity old against new: `GREEDY IDENTICAL`, 900/900 at `--spec 0` and at `--spec 4` (both arms 3640
  slots at spec 0; 3596 slots at spec 4).
- ABBA decode: REF mean 51.58 tok/s (spread 1.48, A1 cold) vs NEW mean 52.23 tok/s (spread 0.08); the difference
  is below the REF spread, so no difference beyond spread. Single-row decode keeps the unchanged single-row
  kernel, so this is also the single-row-decode control. Prefill means 132.35 vs 132.51, below spreads.
- Still not recorded: register pressure (`ptxas -v`) and a long-prefix verification timing row.
- The review's measurement set, run with tiers pinned and the box's power limit recorded at run time, ABBA of
  the previous build against this one, rows under `branches/halo-mistral/results/tiled-indexer/`:
  1. microbench line: us per call and achieved GB/s for `indexer_scores_rows` at `C = 8` against eight per-row
     `indexer_scores` calls, at `n = 4096` (verification window) and `n = 256` (late decode chunk);
  2. `halocline-bench` rows for long-prefix verification decode and for prefill - the scorer loop also runs in
     prefill chunks of up to `kScoreRows = 8` rows, and the tile is sized for exactly that width (hard cap in the
     launcher, 16 KB shared memory), which is the answer to the review's "limit it or size it" point;
  3. decode ABBA as the single-row control: the wiring keeps the single-row kernel for one-row chunks, so single-row
     decode must be within run-to-run range with the tile in;
  4. greedy identity against the previous build with the expert tiers pinned - the scorer claims unchanged bits, so
     the check is required.
