# Qwen4-35B-A3B UD-Q6_K_XL: Halocline against llama.cpp on one KLD base, 2026-12-05

Unsloth's Qwen4 page lists UD-Q6_K_XL at mean KLD 0.0247 and top-1 94.52%. Unsloth measured that on their own mix of
11 evaluation sets, and our quality gate uses wikitext-2. To compare engines, we scored llama.cpp and Halocline on the
same GGUF against the same BF16 base.

- Base: `qwen4-35b-a3b-bf16-base.kld` from `llama-perplexity --kl-divergence-base` on
  `unsloth/Qwen4-35B-A3B-GGUF` BF16 @ `85a51187`, llama.cpp `fb8774a79`, wikitext-2, 100 chunks of 512 tokens
  (sha256 `ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641`, base PPL 7.5364).
- Quant: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q6_K_XL @ `85a51187`; Halocline loads the same GGUF packed as
  `Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo`.
- Card: RTX 4090 at 350 W. Halocline release `5ac1e003-lg` (main `5ac1e003` plus the loop guard in `serve/`).

## Result

| engine | KV | mean KLD | median | p99 | max | same top-1 | PPL |
|---|---|---|---|---|---|---|---|
| llama.cpp `fb8774a79` | f16 | 0.030525 | 0.010539 | 0.3238 | n/a | 92.953% | 7.5244 |
| Halocline | int8 | 0.02690 | 0.00907 | 0.2899 | 2.4873 | 93.33% | 7.5236 |
| Halocline | fp16 | 0.02755 | 0.00917 | 0.2989 | 3.7809 | 93.02% | 7.5291 |

On this base, Halocline sits closer to BF16 than llama.cpp does with the same weights. The two Halocline KV formats
differ by 0.00065 in mean KLD, which is about one standard error of llama.cpp's mean (0.00057), so int8 KV costs
nothing measurable here.

Unsloth's 0.0247 does not belong in this table: their sets include chat, code, tool use, non-English text and
32K-token documents, while this base holds only 512-token wikitext chunks.

## Commands

```
llama-perplexity -m Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --kl-divergence-base qwen4-35b-a3b-bf16-base.kld --kl-divergence \
  -ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 10 -c 512 -b 8192 -t 16

halocline-bench --model Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision.halo --quality 100 \
  --kld-base qwen4-35b-a3b-bf16-base.kld --logs <dir> -- \
  --spec 8 --kv int8|fp16 --max-context 262144 --ple-io ram --expert-profile a3b-learned.prof
```

## Files

- `llama-perplexity.txt`: the llama.cpp run (per-chunk table and summary; tensor listing removed).
- `int8/`, `fp16/`: `bench.txt` (the gate's summary), `engine-quality.txt`, `rows.tsv.xz` (per-position rows).
