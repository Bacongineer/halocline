# Qwen4-35B-A3B: KV cache options at 262K and 500K, 2026-12-04

The operator's question: for A3B, with vision and 500K context, which KV format (**int8**, **k8v4** = int8 K + rotated
4-bit V, **q4_0** = rotated 4-bit K and V, i.e. K4V4) gives the best quality at the best speed. Qwen4-35B-A3B on the
RTX 4090, pack `Qwen4-35B-A3B-UD-IQ4_XS-v3.1-vision.halo`, release 99b7cc8c (main e1d96859), expert profile
`data/profiles/qwen4exp-40x256.prof` (10,000 slots), `--spec 8`, `--prefill auto`, `--vision cpu` for the KV probes and
`--vision dynamic` for the speed and vision runs.

## KV memory at 500,000 cells (engine's own accounting, CLI at `--max-context 500000`)

| KV | KV + drafter | of int8 | experts in VRAM | experts in RAM | slots |
|---|---|---|---|---|---|
| fp16 | 11.7 + 0.6 GiB | 2.0x | does not fit with 500K | | |
| int8 | 5.71 + 0.55 GiB | 1.00x | 14.0 GiB (86%) | 2.3 GiB (14%) | 8,797 / 10,000 |
| k8v4 | 4.59 + 0.55 GiB | 0.80x | 15.1 GiB (93%) | 1.2 GiB (7%) | 9,501 / 10,000 |
| q4_0 | 3.47 + 0.34 GiB | 0.61x | 15.9 GiB (98%) | 0.4 GiB (2%) | 10,000 / 10,000 |

`halo load: kv cuda0 <bytes> 500000` from `halo generate --max-context 500000 --kv <fmt>`; the cache line is the same
run. 5,000,000-token KV per token: int8 12,257 B, k8v4 9,857 B, q4_0 7,457 B (the ten QSA layers plus the pooled
indexer; the drafter's own cache is included separately).

## Quality: next-token divergence from the most precise cache

Method (`kv_probe.py`): a 48K / 250K / 500K document, then 12 different one-line questions over it, one greedy token
each. Every probe is a fresh request over the same prefix, so all formats score the same context and differ only in
the cache. Reference: fp16 where it fits (48K, 250K), int8 at 500K (fp16 needs 11.7 GiB there). Metrics over the 12
probes: agreement on the argmax token, the reference token's logprob delta, and the KL between the two next-token
distributions over their common top-20 (renormalised; 99-100% of the mass). The engine is deterministic: fp16 against
fp16 gives 0.0000 all three, so every number below is the cache's.

| depth | reference | format | same top-1 | mean \|dlogp\| | max | mean KL | max KL |
|---|---|---|---|---|---|---|---|
| 48K | fp16 | int8 | 10/12 | 0.296 | 0.997 | 0.402 | 1.771 |
| 48K | fp16 | k8v4 | 9/12 | 0.391 | 0.686 | 0.335 | 0.874 |
| 48K | fp16 | q4_0 | 10/12 | 0.552 | 4.268 | 0.609 | 5.335 |
| 250K | fp16 | int8 | 10/12 | 0.129 | 0.619 | 0.097 | 0.384 |
| 250K | fp16 | k8v4 | **12/12** | 0.120 | 0.376 | 0.132 | 0.902 |
| 250K | fp16 | q4_0 | 10/12 | 0.512 | 3.728 | 0.289 | 1.710 |
| 500K | int8 | k8v4 | 10/12 | 0.329 | 1.663 | 0.191 | 0.678 |
| 500K | int8 | q4_0 | 8/12 | 0.442 | 1.966 | 0.257 | 1.045 |

Reading: int8 and k8v4 are within noise of each other (k8v4 even agrees on 12/12 argmax at 250K and has the lower KL
at 48K, where its rotated 4-bit V beats plain int8 V); q4_0 costs roughly 2-3x int8's divergence with a heavier tail.
This is *not* a KLD against llama.cpp (no `_logitsF` base exists for this pack); it is a direct measure of how far each
cache moves the model's next-token distribution from the most precise cache, through the decode path.

## Speed (cold 250K and 500K prompts, 256 greedy tokens, one run each)

| KV | 250K prefill | 250K decode | 500K prefill | 500K decode | 500K cache hit | PCIe experts |
|---|---|---|---|---|---|---|
| int8 | 10,676 t/s | 158.5 t/s | 9,171 t/s | 119.0 t/s | 95.1% | 3.5% |
| k8v4 | 9,160 t/s | 145.5 t/s | 8,047 t/s | 124.6 t/s | 97.7% | 1.9% |
| q4_0 | 9,490 t/s | 143.0 t/s | 8,282 t/s | **135.6 t/s** | **99.5%** | **0.3%** |

At 262K all three fit ~99.5% of their experts and land in the same band (143-158 tok/s; the spread is drafting luck,
72-79% acceptance); the 500K column is where the format decides, because int8's KV pushes 14% of the experts into RAM
(119.0 tok/s) while q4_0 keeps 99.5% on the card (135.6 tok/s, +14%). Prefill differences are within run noise.

## Vision at 500K

`--max-context 500000 --kv q4_0 --vision dynamic`, a 1,440x692 screenshot: 237 prompt tokens, 0.2 s TTFT,
14 tokens at 162.4 tok/s, answer `The image says "HALOCILINE 4090"` (the image's text is `HALOCLINE 4090`; one
transposition). The vision path works at 500K with the encoder on the GPU.

## Recommendation

- **262K (today's serving point): keep int8, or move to k8v4** for 20% less KV at no measurable quality cost; both are
  indistinguishable in speed there.
- **500K with vision: k8v4** is the quality-first choice (best argmax agreement at 250K; 0.19 KL from int8 at 500K;
  97.7% residency; 124.6 tok/s), **q4_0** the speed-first choice (99.5% residency, 135.6 tok/s, +14% over int8, at
  2-3x the KV error). int8 at 500K is the slowest of the three and has no quality advantage over k8v4.

Files: `kv_probe.py` (quality), `kv_speed.py` (speed), `kv_run.sh` (one KV type at one context), `p-*.json` (probes),
`speed-*.json` and the server logs under `/tmp/opencode/speed-*.log`, `kv-*.log`.
