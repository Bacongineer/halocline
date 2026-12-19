# Shared-KV tile decoding ABBA (2026-12-19, host RTX 4090 450 W)

REF base `20d1888` (`buildbase`, sha 299f7565) vs NEW head `ada006e` (`build145`, sha 4c513e63); Mistral-5-Nano-MXFP4-mtp pack; `halocline-bench -p 1024 -t conv --seed 7 -r 1 --no-windows -- --spec 0 --expert-cache 500`; both arms 130 slots/layer (3640 slots); order A B B A.

| Run | Arm | decode tok/s | decode_ms | ms/window | prefill engine tok/s |
|---|---|---:|---:|---:|---:|
| 1A | REF | 46.6982 | 25696.9 | 21.4141 | 107.545 |
| 2B | NEW | 53.9605 | 22238.5 | 18.5321 | 138.619 |
| 3B | NEW | 53.9350 | 22249.0 | 18.5408 | 141.582 |
| 4A | REF | 52.2309 | 22974.9 | 19.1458 | 132.992 |

Decode means REF 49.46 (spread 5.53; 1A cold-cache outlier on the mapped expert file) vs NEW 53.95 (spread 0.03); warm REF 52.23 -> NEW +3.3%. Prefill means 120.27 vs 140.10 (+16.5%; warm REF 132.99 -> +5.3%). Row ranges are disjoint but the REF spread exceeds the delta because of the cold row. Two rows per arm, capped 1200-token generation, one fixture; screening only.

## Results recorded in PR #145 comments

- GPU parity (`4772193`): `mistral5_shared_kv_test` PASSED 218 checks, 0 failures; every sweep case reports tile vs frozen bitwise identical (0/4096 differ); CPU transcription worst drift max abs 1.311e-06, max rel(floor 0.01) 2.696e-05; dynamic shared 84480 B.
- Microbench (`a294430`): k=1 tile 13.93 us/call (2.94 GB/s) vs ref 16.59 us (2.96 GB/s); k=256 tile 54.85 us/call (38.83 GB/s) vs ref 144.57 us (29.24 GB/s); k=2048 tile 368.25 us/call (45.65 GB/s) vs ref 1091.46 us (30.77 GB/s).
- Greedy identity (`4772193`): `--spec 0 --expert-cache 500` GREEDY IDENTICAL 900/900 (130 slots/layer); `--spec 4 --expert-cache 500` GREEDY IDENTICAL 900/900 (124 slots/layer).

Full comment text is in PR #145 comments; this file records the ABBA rows and summarizes the parity, microbench and greedy rows.
