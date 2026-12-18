# 2026-12-17 GPU validation on aphotic (Berth leases, staged release b73a2f3)

All GPU work ran sequentially under `berth run --as mistral-vision-validate` / `mistral-mxfp8-validate --priority foreground --wait 60s`, with `--max-context 8192` unless noted. No live console service or port 9785/8106 was touched; leases released and GPU back to 1 MiB used. Artifacts remain on aphotic under `/home/tcrypt/mistral-validate/vision/` and `/home/tcrypt/mistral-validate/mxfp8/`; no artifacts or packs were deleted.

## Vision: staged release b73a2f3 FAILED, fixed worktree binary PASSED

1. Staged release `halo-mistral-integrate-b73a2f3`, vision pack, `--vision dynamic --spec 0`, port 8107:
   - `/health` loaded, `images=true`; server log `vision=gpu0`; engine log: `halocline: 1081 tensors, 9.46 GiB on the GPU; experts 46.22 GiB (mapped file)`, `vision encoder ready: Pixtral 30 layers, 2048 hidden`, `expert cache: 148 slots per layer (4144 slots, 12.90 GiB)`, `703 MiB of VRAM free`.
   - `mistral5_vision_check.py`: BOTH images returned 64 `<unk>` tokens (`red_square` expected Red, `three_bars` expected 3) -> `CHECK_SPEC0_RC=1`.
   - Prompt expansion reached the engine (71 tokens for the 6x6 grid image; 108 for the 12x6 image), prefill 20.6 s / 1.6 s, decode ~50 tok/s, expert cache hit 99.9%.
   - Peak `nvidia-smi` memory during request: 23656 MiB.
   - `--spec 4` on the same pack: same `<unk>` failure on both images (`CHECK_SPEC4_RC=1`); 141 slots/layer, 745 MiB free, peak 23614 MiB. Spec 0 vs spec 4 comparison blocked by the encode bug.
   - Root cause: `softmax_rows_kernel` in `src/models/mistral5/vision_cuda.cu` reduced per-lane maxima with `warp_sum` instead of a warp max. `sh_max` became the sum, `exp(s - sh_max)` underflowed to 0, `sh_sum = 0`, `1/0 = Inf`, `P = 0 * Inf = NaN`; NaN logits sampled token 0 (`<unk>`) repeatedly.
2. Fix committed on `halo-mistral-vision`: add `warp_max` and use it for the softmax max reduction. Rebuilt on omarchy; fixed binary sha256 `c399c3e912ed6c54b8066707e0794cd0a90b9b98afd3c69e13528e729375e214`; copied with release serve into `/home/tcrypt/mistral-validate/release-fixed` (staged release itself untouched).
   - `/health` loaded, images on; engine log `715 MiB of VRAM free with everything loaded`.
   - `mistral5_vision_check.py`: `red_square.png: content='Red' ok=True`, `three_bars.png: content='3' ok=True`, `CHECK_FIXED_RC=0`, 16 s for both requests (first image 6.5 s, second 5.0 s incl. image encode + prefill).
   - Peak `nvidia-smi` memory: 23644 MiB.
3. INFO media words verified with the staged release engine directly (`--serve --model vision-pack --vision --max-context 8192`):
   `INFO ... kv=bf16 ... drafter=mtp media_max_tokens=3080 media_max_frames=0`, `READY 8192 stop`,
   `ENC OK 36 6 6 1441` for `red_square.png` (grid 6x6, 36 embedding rows, 1441 ms), `.sve` 442388 bytes.
4. Text-only default unchanged (staged release, text pack, no `--vision`, port 8108): `/health` `images=false`, `loaded=true`; chat "What is the capital of Italy? Answer briefly." -> content `Rome.`, reasoning text as expected; engine log `prompt 25 tokens = 1.59 s, 31 generated in 1.52 s`, hit 82.4%.
5. `--vision-external` refused: `VISION_EXTERNAL_RC=1`, exact error `halo: error: mistral5: --vision-external is not supported; use --vision (dynamic)`.

## MXFP8 pack

- Load: `1193 tensors, 8.28 GiB on the GPU` (BF16 pack: `1081 tensors, 9.46 GiB`), experts 46.22 GiB mapped.
- 8,192 context (`--spec 4`, port 8110): `expert cache: 154 slots per layer (4466 slots, 13.90 GiB)`, `761 MiB of VRAM free`; `/health` loaded. Chat "What is the capital of Italy?" -> `Rome.`; server timings 25 prompt tokens 9.0 s, 25 generated 6.3 tok/s; drafts `draft_n=17, draft_n_accepted=9` (engine log 7/15 + 2/2); hit 83.4%. Batched prefill and `--spec 4` accept/load work.
- 262,144 context (`--spec 0`, port 8111): `/health` loaded ctx=262144; engine log `expert cache: 133 slots per layer (3724 slots, 11.59 GiB)`, `771 MiB of VRAM free`. Fits.
- BF16 vs MXFP8 greedy logits on prompt ids `2599,9056,1398,10188,1460` (5 tokens), `--max-new 8 --max-context 8192 --greedy --diag-logits`, `--spec 0`:
  - BF16: load cold 105 s total; `batched prefill 4 tokens in 3277 ms`, `prompt 3529 ms, 8 tokens in 1258 ms`; tokens `13125 1046 1879 9056 1398 26048 1460 19639`; expert cache 148 slots/layer (4144 slots, 12.90 GiB).
  - MXFP8: 12 s total (page cache warm); `batched prefill 4 tokens in 2198 ms`, `prompt 2508 ms, 8 tokens in 1647 ms`; tokens `13125 1046 13125 1460 1263 11205 1320 1327`; expert cache 161 slots/layer (4508 slots, 14.03 GiB), +12% cache slots vs BF16 at this context.
  - Token diff: first two greedy tokens identical, then diverge (`TOKEN_DIFF_RC=1`).
  - Logits diff (`mxfp8_logit_diff.py`, 262144): `rows 8 first-row KL 0.00200 (top1 13125 vs 13125) all-rows mean KL 6.27992 top-1 agreement 25.00%`. Row 0 is the strict same-input distribution distance; later rows follow each pack's own continuation. Diagnostic only; no 100-chunk KLD eval was run.
- Not validated/done here: 262K generate request, image prompt with `--spec 4` on the fixed binary, full 100-chunk KLD gate. Staged release needs rebuilding with the vision fix before vision or vision+spec4 acceptance.
