# Tiled indexer ABBA timing (2026-12-19, host RTX 4090 450 W)

REF: base `20d1888` (`buildbase`, sha256 `299f756528949650bd0ece52ac31519b61b562852879119b56445ac96c89689c`).
NEW: measured revision `51f48c83` (`build133`, sha256 `09dd35cb5c108e7d662227bfaa3490e90a2b05a6edb0abc10d0c739053b296f8`).
Bench: `halocline-bench` (main build, sha256 `69fcd4d72814e322a9f185279e027eee8d81036c24ad408e9059b69bc463dbd8`), run from `wt/mainbase` with
`--engine <bin> --model /home/sam/projects/halocline-mistral/models/Mistral-5-Nano-MXFP4-mtp.halo --fixtures data/bench -p 1024 -t conv --seed 7 -r 1 -o json --no-windows -- --spec 0 --expert-cache 500`.
Fresh process per row, order A B B A. Both arms: `expert cache: 130 slots per layer (3640 slots, 11.33 GiB)`, hit rate 99.34%.

| Run | Arm | decode tok/s | decode_ms | tokens | ms/token (decode_ms/tokens) | prefill engine_tok_s |
|---|---|---:|---:|---:|---:|---:|
| A1 | REF | 50.8369 | 23604.9 | 1200 | 19.67075 | 132.637 |
| B1 | NEW | 52.19 | 22992.9 | 1200 | 19.16075 | 131.129 |
| B2 | NEW | 52.2671 | 22959.0 | 1200 | 19.13250 | 133.898 |
| A2 | REF | 52.3163 | 22937.4 | 1200 | 19.11450 | 132.055 |

Mean decode rates were 51.5766 tok/s for REF and 52.22855 tok/s for NEW.
Both candidate rates fall within the observed control range.
The observed spread does not establish an exclusion bound or rule out a regression.
Each decode pass produced one token without drafting. The table reports time per token, not verification latency.
Mean prefill rates were 132.346 tok/s for REF and 132.5135 tok/s for NEW.

All four raw files identify the bench revision `4275fc5001` in `commit`.
Use the binary digests above to distinguish the engines. The raw rows do not establish slot counts.
The [kernel and identity report](https://github.com/T-Crypt/halocline/pull/133#issuecomment-7873593407) is separate from these measurements.
