# Qwen4-35B-A3B UD-Q8_K_XL: the quality gate, 2026-12-06

The gate UD-Q8_K_XL had to pass to become the A3B default: KLD below UD-Q6_K_XL's, greedy identity on the build, RAM
that holds. RTX 4090 at 350 W, int8 KV, `--spec 8 --ple-io ram`, the same BF16 base and 100 wikitext chunks of 512
tokens as `evals/2026-12-05/a3b-q6kxl-kld-vs-llamacpp` (base PPL 7.5257 on the scored rows).

## KLD

| build | mean KLD | median | p99 | same top-1 | PPL |
|---|---|---|---|---|---|
| a3b-integ 3b6f8c0b (served; every BF16 projection on its fp32 input) | 0.02164 | 0.00698 | 0.2400 | 93.98% | 7.5387 |
| a3b-integ 2f6f16b0 (shared expert on q8_1 rows) | 0.02153 | | | 94.04% | 7.5344 |

`quality-q8kxl.json` and `quality-q8kxl-sharedexpert-q81.json` (halocline-bench `--quality 100`). UD-Q8_K_XL sits 20%
below UD-Q6_K_XL's 0.02690 on the same base. The two builds differ by 0.0001, inside the run's noise: reading the
shared expert's BF16 weights on fp32 activations is the lossless form, and this gate cannot see its effect.

## Greedy identity

- `greedy-q6kxl.txt`: the UD-Q6_K_XL pack on the engine served before this work against the served build, the bench
  fixtures conv, struct and prose at 300 tokens, temperature 0: identical, 900 of 900 tokens.
- `greedy-mtp-hc8-oncard.txt`: the served build against itself with `--exp hc8_mtp_table=0` (the draft layer's 8-bit
  copies made on the card instead of read from the pack, issue #27), `--spec 8`: identical, 900 of 900 tokens.

## Parity

`parity-*.txt`: `q80_vhead_parity` at both widths and `hc8_up_b16_parity`, all pass.

## Memory

Over the run the host kept at least 30,104 MiB available; the card peaked at 23,660 MiB.
