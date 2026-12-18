# Mistral 5 validation, 2026-12-17

Run on aphotic (RTX 4090). Logs, row files, and raw logits stay in
`/home/tcrypt/mistral-validate` and `/mnt/models/halocline/kld-bases/mistral5`.

Status: research only. The operator does not plan to use or deploy this model; these results stay
as a reference for future kernel work.

## Quality base and 20-chunk scores

The checkpoint stores routed experts as MXFP4 codes, and no other engine runs this architecture on SM89.
The base is a self-reference from the BF16-trunk + MXFP4-expert control binary
(`8e65cc0410da0ece9815d5eeeb35db7cc7e0e3755e4b5517bd2ca358f787070a`).

- 20-chunk base: `/mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base-c20.kld`,
  2,673,950,580 bytes, sha256 `928f59648250368131f5b288c7f7df304b47517e4de3ed332cc721f880c72f52`.
- Raw fp32 logits cover chunks 000-019 in `/mnt/models/halocline/kld-bases/mistral5/raw-100` (512 MiB each).
  Chunks 020-099 are not generated yet.
- Control rows from the frozen raw logits: KLD mean -0.00000, top-1 100.00%, PPL 6.9276 (base PPL 6.9246).
- MXFP8 trunk (`Mistral-5-Nano-MXFP4-mtp-mxfp8.halo`): KLD mean 0.00372 (SE 0.00030), top-1 97.27%,
  PPL 6.9273. Trunk size 8.28 GiB vs 9.46 GiB; 162 expert slots per layer at 8K.
- `--kv fp8`: KLD mean 0.00140 (SE 0.00022), top-1 98.65%, PPL 6.9281. Cache size 1.571 GiB at 262K
  with MTP vs 2.8125 GiB BF16; 148 expert slots per layer at 4K.
- Runs used `tools/ppl_gate.py`, T=1, `--spec 0`, 20 chunks. Full 100-chunk scoring is open.

## Parity, identity, and vision

- Kernel parity tests pass: router, indexer, prefill rows and grouped MXFP4, and FP8 cache kernels.
- Greedy identity on `conv`, `struct`, and `prose` matches the old control for `--spec 0`, `--spec 4`,
  and forced-rejection `--spec 4 --draft-vocab` on the integrated, prefill, and prefill2 builds.
- Known-answer vision check passes on the integrated build at spec 0 and spec 4:
  `red_square.png` returns `Red`, `three_bars.png` returns `3`; 262K vision load fits with 703-745 MiB free.
- The FP8 GPU test first crashed on a null vector write in the test; commit `c8313d9` fixes the test.

## Speed measurements

23,535-token prompt, `--max-new 1 --max-context 262144 --spec 0`:

| Build | Prefill | Tok/s | Expert slots/layer |
|---|---:|---:|---:|
| Integrated `4c49393` baseline | 257,263 ms | 91.5 | 120 |
| Grouped 256-row `e0410f9` | 205,210 ms | 114.7 | 118 |
| Adaptive 2048-row auto `d1c162c` | 205,321 ms | 114.6 | 108 |

- Both the 2048-row block and the cache-friendly expert plan kept the 23K prefill at 205 s.
- Branch `halo-mistral-profile` at `75ae8a5` adds `HALO_MISTRAL_PROFILE` phase timings and an opt-in
  `HALO_MISTRAL_TC` tensor-core projection path. The card did not run either path yet. The profiler stays
  off by default; the tensor-core path rounds activations to BF16 and changes arithmetic, so it needs a
  KLD arm before adoption.
- Warm spec-0 decode is about 41 tok/s. Spec-4 verification costs 65-141 ms per window; acceptance was
  13/30 on conv, 15/33 on struct, and 1/69 on prose, so spec 4 runs slower than spec 0.
- Frequency-ranked draft vocab files (`draft-vocab-top32768.bin`, `draft-vocab-top65536.bin`) gave the same
  acceptance counts as the default leading 32K rows.

## Open work

- Run phase profiling on the card, then profile and KLD-check the tensor-core projection arm.
- Add CUDA graphs and remove remaining decode host waits.
- Finish the 100-chunk base and run 100-chunk KLD arms.
