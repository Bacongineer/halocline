# Qwen4-35B-A3B UD-Q8_K_XL: load, speed, 500K and the tensor-core option, 2026-12-05

UD-Q8_K_XL keeps every attention, GDN, indexer and shared-expert projection in BF16 and the experts in Q8_0. It
loads on branch `a3b-integ` (E2 native BF16 projections plus three load fixes: the source scan's temporary, the BF16
table check, the q8_1 load alignment). RTX 4090 at 350 W, int8 KV, `--spec 8`, `--ple-io ram`, learned expert
profiles, the A3B draft vocabulary (`tools/draft_vocab/data/qwen4-35b-a3b-wikitext103-src-n32768.bin`).

The bench JSON's `commit` field is the build tree's configure stamp (`0c9d9392e8`), not the branch head. The builds:
Q8_K_XL on `a3b-integ` `3b6f8c0b` (every BF16 projection on its fp32 input, including the shared expert), Q6_K_XL on
`a3b-integ` `e8159934` (the same E0/E2 kernels before the Q8 fixes, which do not touch a Q6_K_XL pack).

## Packs

| tier | pack | bytes | experts on the card at 262K | source of the placement |
|---|---|---|---|---|
| UD-IQ4_XS | Qwen4-35B-A3B-UD-IQ4_XS-v3.1-vision.halo | 33,868,812,821 | 88% | evals/2026-12-03/qwen4-a3b-first-light |
| UD-Q6_K_XL | Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo | 53,722,551,367 | 78% | engine log of bench-q6kxl-same-build |
| UD-Q8_K_XL | Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo | 65,808,413,087 | 56% | engine log of bench-q8kxl |

Every section of the Q6_K_XL and Q8_K_XL packs hashes to its directory entry (`tools/model_file.py verify`, 17
sections each, 0 bad).

## Decode

`bench-q8kxl.json` and `bench-q6kxl-same-build.json`: the bench fixtures conv, struct and prose, seed 1. Q8_K_XL
decodes about a fifth slower than Q6_K_XL. Its verify window costs about 2 ms more at one token, which matches the
extra bytes of its BF16 projections read once per pass: memory bandwidth, not a missing kernel.

## 500K

`needle-500k.json`: the 500K profile (`--max-context 500000 --kv k8v4`) on Q8_K_XL, a 375,799-token prompt of source
code with one passphrase planted at 40% of its length, temperature 0. The answer is the passphrase, exactly.

## The tensor-core option

`bench-q8kxl-bf16tc.json`: `--bf16-tc` runs the BF16 projections on mma.sync BF16 x BF16 with fp32 accumulate after
rounding the activations to BF16. The engine reports it as lossy. It decodes slower than the default fp32 MMVF product
on this model, because the projections are bandwidth-bound.

## Quality

The 100-chunk KLD of UD-Q8_K_XL against the BF16 base is scheduled for 2026-12-06 and is not in this directory.
