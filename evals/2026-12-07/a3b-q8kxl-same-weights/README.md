# Qwen4-35B-A3B UD-Q8_K_XL: the same-weights reference and the gate's floor, 2026-12-07

Issue #42 asked two questions: how far Halocline sits from llama.cpp when both read the same weights, and why
Halocline scored closer to BF16 than llama.cpp on UD-Q6_K_XL. This run wrote a llama.cpp base from the UD-Q8_K_XL GGUF
itself, scored Halocline and llama.cpp against it, and measured how far llama.cpp moves from its own base when only its
arithmetic changes.

- Weights: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q8_K_XL @ `85a51187`. Halocline reads the same GGUF packed as
  `Qwen4-35B-A3B-UD-Q8_K_XL-v3.1-vision.halo`.
- BF16 base: `qwen4-35b-a3b-bf16-base.kld`, the base of `evals/2026-12-05/a3b-q6kxl-kld-vs-llamacpp` (sha256
  `ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641`).
- Same-weights base: `qwen4-35b-a3b-ud-q8kxl-llamacpp-fb8774a79-base.kld`, written by arm L2 (sha256 in
  `qbase.sha256`). wikitext-2, 100 chunks of 512 tokens, 255 scored positions per chunk.
- llama.cpp `fb8774a79`, the build of the Q6 comparison: `-ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 26
  -c 512 -t 16`. The Q6 run used `--n-cpu-moe 10`; Q8 needs more experts on the CPU to fit.
- Halocline release `a3b-integ-3b6f8c0b` (`3b6f8c0b02`), the served A3B build. RTX 4090 at 350 W.

## Result

| arm | what changes against the base | chunks | mean KLD | median | same top-1 |
|---|---|---|---|---|---|
| L1 | llama.cpp Q8 against the BF16 base | 100 | 0.021203 ± 0.000398 | 0.00700 | 94.016% |
| H1 | Halocline Q8, int8 KV, against the same-weights base | 100 | 0.021165 ± 0.000504 | 0.00666 | 94.208% |
| H2 | Halocline Q8, fp16 KV, against the same-weights base | 100 | 0.020092 ± 0.000394 | | 94.239% |
| Z, chunks 1-16 | nothing: the base's own batch, read back | 16 | 0.000000 | | 100.000% |
| Z, chunks 17-20 | llama.cpp, those chunks in a 4-sequence batch instead of 16 | 4 | 0.0180 | | 94.41% |
| N | llama.cpp with `--no-op-offload`: the CPU's experts run on the CPU | 20 | 0.017348 ± 0.000729 | 0.00525 | 94.647% |
| L3 | llama.cpp one token per ubatch (`-ub 1`) | 20 | 0.017887 ± 0.000758 | 0.00564 | 94.451% |
| H2, chunks 1-20 | Halocline fp16 KV, L3's positions | 20 | 0.019374 ± 0.000856 | | 94.216% |
| H1, chunks 1-20 | Halocline int8 KV, L3's positions | 20 | 0.019802 ± 0.001267 | | 94.373% |

Z prints running means; the chunks 17-20 row comes from its chunk 16 and chunk 20 lines. The 20-chunk Halocline rows
come from `rows.tsv`, chunks 0 to 19.

Paired on the same 25,500 positions, int8 KV minus fp16 KV: +0.001073 ± 0.000427 (z +2.51).

## What it shows

1. **The base is exact.** Read back in the batch that wrote it, llama.cpp reproduces its own base: KLD 0 and 100%
   top-1 on chunks 1 to 16. The uint16 encoding of the base costs nothing measurable in KLD.
2. **Any change to llama.cpp's arithmetic costs about 0.0175.** Three unrelated changes land in the same place: a
   different batch shape (Z, 0.0180), the CPU's experts computed on the CPU instead of the card (N, 0.0173), and one
   token per ubatch (L3, 0.0179). Each flips the top-1 token on about 5.5% of positions. None of them changes a
   weight, and they cost almost as much as rounding BF16 to Q8 (L1, 0.0212).
3. **Halocline sits at that floor.** Against the same-weights base on L3's positions, Halocline scores 0.0194 (fp16 KV)
   and 0.0198 (int8 KV), against 0.0173 to 0.0180 for llama.cpp scored against itself. These rows are not paired,
   since llama.cpp prints no per-position output, so the difference of about 0.0015 to 0.002 is roughly one to two
   standard errors.
4. **At Q8, llama.cpp and Halocline score the same against BF16:** 0.02120 for llama.cpp here, 0.02164 for
   Halocline in `evals/2026-12-06/a3b-q8kxl-kld`. Halocline's lead on UD-Q6_K_XL (0.02690 against 0.03053) does not
   repeat at Q8.
5. **int8 KV costs +0.0011 here**, z 2.5, at 512-token chunks. The Q6 run read the two formats as equal (0.00065
   apart, unpaired).

The A3B gate on this base cannot rank two lossless arithmetic paths. Most of a Q8 score (about 0.0175 of 0.0212) is
the floor that any change of arithmetic reaches. The dense Qwen3.8-27B scores 0.00582 at UD-Q4_K_XL on its own base,
so the floor belongs to this model, not to the method. The suspected cause is the router: a small change in the
activations flips which experts a token picks, and a flipped expert moves the output by more than the change that
flipped it. No run has tested that yet.

## Next

- The same floor on BF16: score the BF16 GGUF against its own base in another batch shape. A Q8 or Q6 result means
  something only as the excess over that number.
- Count routing flips directly: per position, how often the top-8 expert set differs between two runs of llama.cpp,
  and whether the flipped positions carry the KLD.
- Issue #43, the fp32 reference on the pack's own weights, measures arithmetic error layer by layer, before the router
  can amplify it. The floor above is why kernel commits need it.

## Files

- `llama-L1.txt` (Q8 against BF16), `llama-L2.txt` (writes the same-weights base), `llama-L3.txt` (`-ub 1`),
  `llama-Z.txt` (zero control), `llama-N.txt` (`--no-op-offload`): llama-perplexity output, tensor listing removed.
- `int8/`, `fp16/`: `bench.txt` (the bench's stderr), `bench.json`, `engine-quality.txt`, `rows.tsv.xz` (per-position
  rows).
- `steps.sh` (L1, L2, H1, H2, L3), `steps-followup.sh` (Z, N), `summary.py` and `summary.txt`. Paths are reduced to
  file names. `summary.py` reads the uncompressed `logs-*/rows.tsv` of the run directory.
- `qbase.sha256`: the same-weights base.
