# Tiled indexer ABBA timing (2026-12-19, mirage RTX 4090 450 W)

REF: base `20d1888` (`buildbase`, sha256 `299f756528949650bd0ece52ac31519b61b562852879119b56445ac96c89689c`).
NEW: branch head `51f48c83` (`build133`, sha256 `09dd35cb5c108e7d662227bfaa3490e90a2b05a6edb0abc10d0c739053b296f8`).
Bench: `halocline-bench` (main build, sha256 `69fcd4d72814e322a9f185279e027eee8d81036c24ad408e9059b69bc463dbd8`), run from `wt/mainbase` with
`--engine <bin> --model /home/sam/projects/halocline-mistral/models/Mistral-5-Nano-MXFP4-mtp.halo --fixtures data/bench -p 1024 -t conv --seed 7 -r 1 -o json --no-windows -- --spec 0 --expert-cache 500`.
Fresh process per row, order A B B A. Both arms: `expert cache: 130 slots per layer (3640 slots, 11.33 GiB)`, hit rate 99.34%.

| Run | Arm | decode tok/s | decode_ms | tokens | ms/window (decode_ms/tokens) | prefill engine_tok_s |
|---|---|---:|---:|---:|---:|---:|
| A1 | REF | 50.8369 | 23604.9 | 1200 | 19.67075 | 132.637 |
| B1 | NEW | 52.19 | 22992.9 | 1200 | 19.16075 | 131.129 |
| B2 | NEW | 52.2671 | 22959.0 | 1200 | 19.13250 | 133.898 |
| A2 | REF | 52.3163 | 22937.4 | 1200 | 19.11450 | 132.055 |

Decode tok/s: REF mean 51.5766 (spread 1.4794, A1 cold), NEW mean 52.2286 (spread 0.0771). The difference (0.65) is below the REF spread; NEW sits inside REF's range (A2 > B2 > B1). ms/window REF mean 19.3926 vs NEW 19.1466; prefill REF mean 132.346 vs NEW 132.5135 (spreads 0.58 / 2.77). No difference beyond the A/B spread; single-row decode uses the unchanged single-row kernel and shows no regression.

Single ABBA pair (n=2 per arm), one fixture; excludes a >1.5 tok/s difference only. Raw bench JSON rows are beside this file. Microbench and greedy identity rows are in the PR comments; microbench: n=4096 97.28 us/call (12.3 GB/s) vs 15.63 us per single-row call (1.29x group), n=256 19.04 us/call (4.8 GB/s) vs 4.90 us (2.06x).
