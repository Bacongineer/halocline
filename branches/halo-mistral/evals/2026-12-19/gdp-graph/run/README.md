# GDP single-token graph replay: generated results table

- status: pass
- engine: `/home/sam/halopr2-notes/build131/bin/halocline`
- model: `/home/sam/projects/halocline-mistral/models/Mistral-5-Nano-MXFP4-mtp.halo`
- kv: bf16 (kv_fp8=0)
- tokens: 256, pairs: 3, max_context: 8192
- prompt text: `Write a very long, detailed essay about the history of the printing press and its effect on European society. Include many paragraphs and specific names, dates and places. Continue for at least one thousand words.`
- power limit (W): arg=450.0 live_initial=450.0

| Arm | TC | kv_fp8 | power limit (W) | tokens equal | ms/tok D | ms/tok G | capture cost (ms) | graph memory (MiB) |
|---|---|---|---|---|---|---|---|---|
| 1 greedy | 0 | 0 | 450.00 | yes (256 tokens, length) | | | | |
| 2 reset | 0 | 0 | 450.00 | yes (mid-stream STOP reset + fresh process) | | | | |
| 3 steady | 0 | 0 | 450.00 | | 25.503 | 25.242 | | |
| 4 capture | 0 | 0 | 450.00 | | | | -1.736 | |
| 5 memory | 0 | 0 | 450.00 | | | | | 4.0 |
| 1 greedy | 1 | 0 | 450.00 | yes (256 tokens, length) | | | | |
| 2 reset | 1 | 0 | 450.00 | yes (mid-stream STOP reset + fresh process) | | | | |
| 3 steady | 1 | 0 | 450.00 | | 38.432 | 38.270 | | |
| 4 capture | 1 | 0 | 450.00 | | | | -2.359 | |
| 5 memory | 1 | 0 | 450.00 | | | | | 4.0 |

Steady-state numbers are the median of the per-pair medians (D G G D; 2 runs per arm per pair), ms/token over decoded tokens 64..256.  Capture cost is the G arm first-decode median (REUSED line to first T line) minus the G steady-state median.  Graph memory is the G arm (after captures - after READY) minus the D arm (after captures - after READY).  Raw values only; no speedup is computed or claimed.

## Arm 3 pair medians (ms/token, tokens 64..256)

| TC | pair | order | D run ms/tok | D median | G run ms/tok | G median |
|---|---|---|---|---|---|---|
| 0 | 1 | D G G D | 25.413, 25.594 | 25.503 | 25.137, 25.595 | 25.366 |
| 0 | 2 | D G G D | 25.545, 24.903 | 25.224 | 25.137, 25.347 | 25.242 |
| 0 | 3 | D G G D | 25.580, 25.636 | 25.608 | 24.811, 24.838 | 24.825 |
| 1 | 1 | D G G D | 38.423, 38.441 | 38.432 | 38.203, 38.181 | 38.192 |
| 1 | 2 | D G G D | 38.309, 37.795 | 38.052 | 38.231, 38.308 | 38.270 |
| 1 | 3 | D G G D | 38.463, 38.437 | 38.450 | 38.268, 38.302 | 38.285 |

## Arm 3/4 per-run detail

| TC | run | arm | tokens | ms/tok 64..256 | first decode ms | capture lines | mem before/READY/after (MiB) |
|---|---|---|---|---|---|---|---|
| 0 | tc0_a3_p1_0_D | D | 256 | 25.413 | 22.60 | 0 | 451/23315/23317 |
| 0 | tc0_a3_p1_1_G | G | 256 | 25.137 | 23.36 | 32 | 451/23315/23321 |
| 0 | tc0_a3_p1_2_G | G | 256 | 25.595 | 23.53 | 32 | 451/23315/23321 |
| 0 | tc0_a3_p1_3_D | D | 256 | 25.594 | 22.68 | 0 | 451/23315/23317 |
| 0 | tc0_a3_p2_0_D | D | 256 | 25.545 | 22.65 | 0 | 451/23315/23317 |
| 0 | tc0_a3_p2_1_G | G | 256 | 25.137 | 23.43 | 32 | 451/23315/23321 |
| 0 | tc0_a3_p2_2_G | G | 256 | 25.347 | 23.66 | 32 | 451/23315/23321 |
| 0 | tc0_a3_p2_3_D | D | 256 | 24.903 | 22.31 | 0 | 451/23315/23317 |
| 0 | tc0_a3_p3_0_D | D | 256 | 25.580 | 22.63 | 0 | 451/23315/23317 |
| 0 | tc0_a3_p3_1_G | G | 256 | 24.811 | 23.37 | 32 | 451/23315/23321 |
| 0 | tc0_a3_p3_2_G | G | 256 | 24.838 | 23.15 | 32 | 451/23315/23321 |
| 0 | tc0_a3_p3_3_D | D | 256 | 25.636 | 22.70 | 0 | 451/23315/23317 |
| 1 | tc1_a3_p1_0_D | D | 256 | 38.423 | 34.03 | 0 | 451/23389/23391 |
| 1 | tc1_a3_p1_1_G | G | 256 | 38.203 | 36.02 | 32 | 451/23389/23395 |
| 1 | tc1_a3_p1_2_G | G | 256 | 38.181 | 35.77 | 32 | 451/23389/23395 |
| 1 | tc1_a3_p1_3_D | D | 256 | 38.441 | 34.14 | 0 | 451/23389/23391 |
| 1 | tc1_a3_p2_0_D | D | 256 | 38.309 | 33.91 | 0 | 451/23389/23391 |
| 1 | tc1_a3_p2_1_G | G | 256 | 38.231 | 35.91 | 32 | 451/23389/23395 |
| 1 | tc1_a3_p2_2_G | G | 256 | 38.308 | 35.87 | 32 | 451/23389/23395 |
| 1 | tc1_a3_p2_3_D | D | 256 | 37.795 | 33.73 | 0 | 451/23389/23391 |
| 1 | tc1_a3_p3_0_D | D | 256 | 38.463 | 34.09 | 0 | 451/23389/23391 |
| 1 | tc1_a3_p3_1_G | G | 256 | 38.268 | 35.99 | 32 | 451/23389/23395 |
| 1 | tc1_a3_p3_2_G | G | 256 | 38.302 | 35.70 | 32 | 451/23389/23395 |
| 1 | tc1_a3_p3_3_D | D | 256 | 38.437 | 34.15 | 0 | 451/23389/23391 |

## Arm 4 capture counts and cost

- tc0: capture lines G={'tc0_a3_p1_1_G': 32, 'tc0_a3_p1_2_G': 32, 'tc0_a3_p2_1_G': 32, 'tc0_a3_p2_2_G': 32, 'tc0_a3_p3_1_G': 32, 'tc0_a3_p3_2_G': 32}, D={'tc0_a3_p1_0_D': 0, 'tc0_a3_p1_3_D': 0, 'tc0_a3_p2_0_D': 0, 'tc0_a3_p2_3_D': 0, 'tc0_a3_p3_0_D': 0, 'tc0_a3_p3_3_D': 0}
  first_decode_ms median G=23.401, D=22.641; steady ms/tok median G=25.137, D=25.562
  G first_decode minus steady (capture cost)=-1.736 ms; D control=-2.921 ms
- tc1: capture lines G={'tc1_a3_p1_1_G': 32, 'tc1_a3_p1_2_G': 32, 'tc1_a3_p2_1_G': 32, 'tc1_a3_p2_2_G': 32, 'tc1_a3_p3_1_G': 32, 'tc1_a3_p3_2_G': 32}, D={'tc1_a3_p1_0_D': 0, 'tc1_a3_p1_3_D': 0, 'tc1_a3_p2_0_D': 0, 'tc1_a3_p2_3_D': 0, 'tc1_a3_p3_0_D': 0, 'tc1_a3_p3_3_D': 0}
  first_decode_ms median G=35.891, D=34.059; steady ms/tok median G=38.250, D=38.430
  G first_decode minus steady (capture cost)=-2.359 ms; D control=-4.371 ms

## Arm 5 graph memory (MiB)

| TC | arm | before start | after READY | after captures | READY-before | captures-READY | power limit/draw |
|---|---|---|---|---|---|---|---|
| 0 | D | 451 | 23315 | 23317 | 22864.0 | 2.0 | `450.00 W, 181.26 W` / `450.00 W, 125.92 W` |
| 0 | G | 451 | 23315 | 23321 | 22864.0 | 6.0 | `450.00 W, 128.68 W` / `450.00 W, 123.17 W` |
| 1 | D | 451 | 23389 | 23391 | 22938.0 | 2.0 | `450.00 W, 168.35 W` / `450.00 W, 113.57 W` |
| 1 | G | 451 | 23389 | 23395 | 22938.0 | 6.0 | `450.00 W, 116.60 W` / `450.00 W, 116.14 W` |

Generated by run_gdp_graph_eval.py.  Raw logs are in the same directory.

## Corrections (2026-12-20)

The log paths in `summary.json` refer to the original run directory. This checkout does not contain those logs.
Arm 4 subtracts the pooled steady median from the pooled first-decode median for each arm.
The negative differences also occur without graphs. They do not measure capture time.
