# The draft's L2 prefetch on Ada (--exp draft_pf), 2026-12-05

Qwen3.8-Flash-Next UD-IQ4_XS (QFN-UD-IQ4_XS-v3.1-compat-mtp-vision), RTX 4090 at 350 W, `halocline-bench -t conv,struct,prose
--seed 1 -- --spec 8 --kv int8 --max-context 262144 --ram-reserve-mib 2048` with the learned expert profile, order
1 2 2 1 1 2. `draft_pf=1` is the empty launch `dense_tc_l2_prefetch` made on Ada once its bulk prefetches (sm_90) were
gone; `draft_pf=2` prefetches each 128-byte line with `prefetch.global.L2`.

| run | draft_pf | conv | struct | prose (tok/s) |
|---|---|---|---|---|
| 1 | 1 | 143.2 | 277.2 | 142.2 |
| 2 | 2 | 144.1 | 279.8 | 143.0 |
| 3 | 2 | 143.8 | 278.6 | 148.0 |
| 4 | 1 | 143.5 | 277.7 | 140.3 |
| 5 | 1 | 144.1 | 279.1 | 140.4 |
| 6 | 2 | 144.2 | 278.6 | 143.2 |
| mean | 1 | 143.6 | 278.0 | 141.0 |
| mean | 2 | 144.0 | 279.0 | 144.7 |

Prose +2.7%, every run of 2 above every run of 1; conv +0.3%, struct +0.4%. A prefetch changes no value, so the
replies are the same; `draft_pf=2` becomes the default.
