# GDP window kernels ABBA (2026-12-19, host RTX 4090 450 W)

REF base `20d1888` (`buildbase`, sha 299f7565) vs NEW head `74ed18e` (`build146`, sha f0dbb2da); Mistral-5-Nano-MXFP4-mtp pack; `halocline-bench -p 1024 -t conv --seed 7 -r 1 --no-windows -- --spec 0 --expert-cache 500`; both arms 130 slots/layer (3640 slots); order A B B A.

| Run | Arm | decode tok/s | decode_ms | ms/window | prefill engine tok/s |
|---|---|---:|---:|---:|---:|
| 1A | REF | 52.2837 | 22951.7 | 19.1264 | 133.174 |
| 2B | NEW | 52.2575 | 22963.2 | 19.1360 | 131.707 |
| 3B | NEW | 52.2885 | 22949.6 | 19.1247 | 131.493 |
| 4A | REF | 52.2764 | 22954.9 | 19.1291 | 133.734 |

Decode flat (means 52.280 vs 52.273 tok/s; ms/window 19.128 vs 19.130). Prefill NEW lower: 131.60 vs 133.45 engine tok/s (-1.39%), beyond both arm spreads with disjoint ranges. Together with the microbench (gdp_recurrence window 902.50 us vs per-token 378.68 us at T=4; conv and gated_norm faster) this shows a regression in the recurrence path; no speed claim.
