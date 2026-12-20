# Share BF16 index keys across prefill and verification rows

At `20d1888`, `Session::forward_rows` in `src/models/mistral5/model.cpp` launched one score kernel per query row.
The BF16 path now scores each chunk of two to eight rows in one launch.
Single-row decode and FP8 retain their original scorers.

## Layout

`indexer_scores_rows_kernel` in `src/models/mistral5/kernels/indexer.cu` stages the queries before any warp exits.
Each warp loads one key position and converts its BF16 components directly to float once.
It reuses that key across eligible rows. Each row keeps its weights, accumulators and original reduction order.
The causal length for row `r` is `n_base + r * n_inc`. The output pitch remains `max_ctx_`.
The launcher rejects more than eight rows. The top-k kernel does not change.

## Parity checks

At `8f59a34`, `tests/models/mistral5/indexer_rows_gpu_test.cpp` compared valid score bits with the single-row GPU kernel.
It checked causal padding and ordered top-k indices. The separate `indexer_test.cpp` used float accumulation.
Neither test established agreement with a double precision CPU reference.

The revised tiled test also compares random scores with a double precision CPU reference.
It checks shifted suffixes and forces a tie across the selection cutoff.
The historical results below do not cover these assertions.

## Evidence and limits

The [standalone report](https://github.com/T-Crypt/halocline/pull/133#issuecomment-7873593407) describes GPU parity, a warm kernel profile and fixed-placement greedy identity at `51f48c8`.
Its claim of a double precision CPU comparison was incorrect.
The [combined run](https://github.com/T-Crypt/halocline/pull/133#issuecomment-7875025738) covers synthetic inputs, not model quality.
The [ABBA files](results/tiled-indexer/) cover prefill and single-row decode without drafting.
They do not measure long-prefix verification or establish a regression bound.
Register pressure and long-prefix verification timing remain unreported.
