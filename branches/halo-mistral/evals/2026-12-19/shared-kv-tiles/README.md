# Shared-KV tile decoding ABBA (2026-12-19, host RTX 4090 450 W)

REF base `20d1888` (`buildbase`, sha 299f7565) vs NEW head `a294430` (`build145`, sha 4c513e63); Mistral-5-Nano-MXFP4-mtp pack; `halocline-bench -p 1024 -t conv --seed 7 -r 1 --no-windows -- --spec 0 --expert-cache 500`; both arms 130 slots/layer (3640 slots); order A B B A.

| Run | Arm | decode tok/s | decode_ms | ms/window | prefill engine tok/s |
|---|---|---:|---:|---:|---:|
| 1A | REF | 46.6982 | 25696.9 | 21.4141 | 107.545 |
| 2B | NEW | 53.9605 | 22238.5 | 18.5321 | 138.619 |
| 3B | NEW | 53.9350 | 22249.0 | 18.5408 | 141.582 |
| 4A | REF | 52.2309 | 22974.9 | 19.1458 | 132.992 |

Decode means REF 49.46 (spread 5.53; 1A cold-cache outlier on the mapped expert file) vs NEW 53.95 (spread 0.03); warm REF 52.23 -> NEW +3.3%. Prefill means 120.27 vs 140.10 (+16.5%; warm REF 132.99 -> +5.3%). Row ranges are disjoint but the REF spread exceeds the delta because of the cold row. Two rows per arm, capped 1200-token generation, one fixture; screening only, no quality check here (greedy identity and parity are in the PR comments).
