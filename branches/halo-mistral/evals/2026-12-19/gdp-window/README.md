# GDP window kernels ABBA (2026-12-19, host RTX 4090 450 W)

## Head 74ed18e (superseded history)

REF base `20d1888` (`buildbase`, sha 299f7565) vs NEW head `74ed18e` (`build146`, sha f0dbb2da); Mistral-5-Nano-MXFP4-mtp pack; `halocline-bench -p 1024 -t conv --seed 7 -r 1 --no-windows -- --spec 0 --expert-cache 500`; both arms 130 slots/layer (3640 slots); order A B B A.

| Run | Arm | decode tok/s | decode_ms | ms/window | prefill engine tok/s |
|---|---|---:|---:|---:|---:|
| 1A | REF | 52.2837 | 22951.7 | 19.1264 | 133.174 |
| 2B | NEW | 52.2575 | 22963.2 | 19.1360 | 131.707 |
| 3B | NEW | 52.2885 | 22949.6 | 19.1247 | 131.493 |
| 4A | REF | 52.2764 | 22954.9 | 19.1291 | 133.734 |

Decode flat (means 52.280 vs 52.273 tok/s; ms/window 19.128 vs 19.130). Prefill NEW lower: 131.60 vs 133.45 engine tok/s (-1.39%), beyond both arm spreads with disjoint ranges. Together with the microbench (gdp_recurrence window 902.50 us vs per-token 378.68 us at T=4; conv and gated_norm faster) this shows a regression in the recurrence path; no speed claim.

## Head e41668a (recurrence kernel fixed)

Parity: PASS (`mistral5_gdp_window_test`: `all gdp window parity tests passed`).

Microbench at `e41668a` (RTX 4090 450 W, T=4, warmup 10, reps 200, CUDA events; per-token column is the whole 4-row stage through the per-token wrappers):

| Kernel | window us/call | per-token stage us/call |
|---|---:|---:|
| gdp_recurrence | 189.46 | 740.54 |
| conv | 17.93 | 43.15 |
| gated_norm | 4.98 | 18.34 |

Clean warm ABBA at `e41668a` (REF base `20d1888` `buildbase` sha 299f7565 vs NEW build146 sha 519afdf5; Mistral-5-Nano-MXFP4-mtp pack; `halocline-bench -p 1024 -t conv --seed 7 -r 1 --no-windows -- --spec 0 --expert-cache 500`; 450 W; both arms 130 slots/layer; order A B B A warm): decode REF 52.2869/52.2664 vs NEW 52.2127/52.2593 tok/s (means 52.277 vs 52.236, -0.078% flat); prefill engine REF 134.857/135.229 vs NEW 134.830/133.555 tok/s (means 135.04 vs 134.19, -0.63%, ranges disjoint: NEW max 134.83 < REF min 134.86).

3-pair ABBA confirmation (REF base `20d1888` `buildbase` vs NEW build146 sha 519afdf5; mistral pack; `-p 1024 -t conv --spec 0 --expert-cache 500`; 450 W; order A B B A x3, fresh processes): one cold first REF row (47.36 tok/s decode, 108.8 prefill) excluded as cold-page-cache; warm rows decode REF 52.335/52.332/52.319/52.319/52.315 vs NEW 52.194/52.330/52.288/52.338/52.259/52.300 (means 52.324 vs 52.285, -0.075%); warm prefill REF 133.582/133.938/133.841/134.765/128.808 (mean 132.99, SD ~2.3) vs NEW 132.052/133.568/133.985/134.645/128.438/131.380 (mean 132.34), delta -0.48% with per-pair sign flips (-0.58%, +0.32%, -1.42%) and within run-to-run variance. The extra pairs do not establish a significant prefill deficit.

## Scope of the timings (2026-12-20)

All ABBA rows here used `--spec 0`. They bypass the window kernels (`src/models/mistral5/model.cpp`, `max_window` and `gdp_window_rows`).
Only the kernel microbench shows the original recurrence regression. The prefill difference does not identify its cause.
The JSON `commit` identifies the benchmark build (`src/program/bench_main.cpp`), not the engine it launched.
The [drafting screen](../../2026-12-20/gdp-draft/) used fresh engines with `--spec 4`.
It does not supply a `halocline-bench` window profile.
