Results: PASS on the RTX 4090 at head 88e3a0b (2026-12-19, 450 W); see Result marker below.

# Verifier staging card coverage (PR #189)

This directory prepares the card run for PR #189 ("Reuse verifier staging and read committed PLE
histories directly"). It covers solo and batch verify windows with PLE active, expert cache misses,
and the head form available from the local packs. It was prepared on CPU only; no GPU run was made.

## Head-form facts and the remaining gap

`include/halo/models/qwen4exp/decode/native_head.hpp:33-37` and
`src/models/qwen4exp/decode/native_head.cpp:96-118` define three read paths for `output.weight`:

- Q6_K (ggml type 14): `NativeHead::load` packs `vproxy_` when
  `q6k_vhead_supported(n_in, n_out, 1)` is true (`native_head.cpp:105-115`).
  That check needs `n_in == 10 * 256 == 2560`, `n_out % 16 == 0` and `n_out <= 262144`
  (`src/models/qwen4exp/kernels/q6k_head.cu:25,771-772`).
- Q8_0 (ggml type 8): `NativeHead::load` sets `planes_ = true` when
  `q80p_supported(n_in, 1)` is true (`native_head.cpp:96-102`), which needs
  `n_in == 80 * 32` or `64 * 32` and `ncols` 1..8 (`src/models/qwen4exp/kernels/q80_vhead.cu:739`).
  `vproxy_` stays null.
- Any other type in `native_mmvq_supported()` (`src/kernels/cuda/native_mmvq.cu:2016-2021`):
  `vproxy_` stays null and `planes_` stays false.

The verifier turns that into the two head forms at
`src/models/qwen4exp/decode/verify/lifecycle.cpp:262-270`:

- `proxy = head_ != nullptr && head_->vproxy() != nullptr`.
- Proxy form: `staging_` excludes `logit_count * sizeof(float)` and `head_logits_` is a separate
  `b.take<float>(logit_count)` (`lifecycle.cpp:266-270`); `vhead_scratch_` and `head_from_d_` are
  carved (`lifecycle.cpp:279-281`), and the window calls `q6k_vhead` (`record_head.cpp:69-70`).
- No-proxy form: `head_logits_ = reinterpret_cast<float*>(staging_)` (the alias,
  `lifecycle.cpp:270`), and `staging_` also serves the PLE key q8 buffer (`ple_q8_`) and PLE window
  scratch (`ple_win_`) at `lifecycle.cpp:268-269`. For Q8_0 heads `planes()` also carves
  `vhead_scratch_` and `head_keep_d_` (`lifecycle.cpp:283-286`), and `record_head.cpp:75-79` picks
  `q80p_vhead` / `q80p_mmvq`; other non-Q6_K types fall through to `native_mmvq`
  (`record_head.cpp:81`; type 13 Q5_K has the `q5k_head_mmvq` branch at `record_head.cpp:67-68`).

Local pack metadata (`meta` section `tensors["output.weight"]`):

| Pack | `output.weight` | Head form | PLE | Expert bytes |
| --- | --- | --- | --- | --- |
| `QFN-UD-IQ4_XS-draft64.halo` | Q6_K, type 14, shape `[2560, 248320]` | proxy (`vproxy` non-null; `head_logits_` separate) | `qwen4exp.ple.layers [1]`, `blk.1.ple_*` present | 60.38 GB |
| `QFN-UD-IQ3_XXS-draft64.halo` | Q6_K, type 14, shape `[2560, 248320]` | proxy (`vproxy` non-null; `head_logits_` separate) | `qwen4exp.ple.layers [1]`, `blk.1.ple_*` present | 50.29 GB |

Both `n_in = 2560` and `n_out = 248320` satisfy `q6k_vhead_supported`, so both local packs create
`vproxy_` and only exercise the proxy form. Neither local pack reaches the no-proxy alias branch
(`lifecycle.cpp:266-270`). No flag disables `vproxy_` for a Q6_K head; the branch is selected only
by `output.weight` type and shape.

To cover the no-proxy alias form, use a pack whose `output.weight` is Q8_0 (type 8) or another
natively supported non-Q6_K type (for example Q5_K, type 13). The qwen4exp NVFP4 checkpoint
converter writes the head as Q8_0 (`tools/convert/convert.py` header lines 34-36 and its
`CheckpointDense` path); a GGUF with a Q8_0 or Q5_K `output.weight` also produces one through
`tools/convert/convert.py --gguf`. Run the same script on that pack with
`--expect-head no-proxy`. That second pack is not present under
`/home/sam/projects/halocline/models/` at preparation time.

## Why the flags hit each condition

The prepared command uses:

```text
--serve --model PACK --batch 2 --prompt-cache 0
--max-context 8192 --spec 8 --suffix-draft 0 --prefill 512
--expert-cache 512 --adapt-swaps 0 --mmap-experts
--expert-profile data/profiles/qwen4exp-48x512.prof
--decode-timing
```

Solo and batch verify windows:

- `--spec 8`: speculative decoding runs verify windows of at most 8 tokens
  (`src/program/cli/help.cpp:130-135`). `load/model.cpp:54-57` requires `--spec T` for packs whose
  experts run in verify windows, and allows `--serve --spec 0`. With `--spec 8` the serve verifier
  is initialized with `max_t = max(spec, batch, 2) = 8` (`serve/verify.cpp:29`).
- Solo requests use the `GEN` path: `QfnRequest::run_window` calls `cv->run(T, ...)`
  (`serve/qfn_decode.cpp:186`), which launches the captured solo window graph
  (`decode/verify/execution.cpp:58-136`). The pack's MTP drafter loaded for the spec path
  (`load/sessions.cpp:192`), and `--suffix-draft 0` leaves window sizing to MTP only.
- Batch requests are admitted by `BGEN` (`program/serve/commands.cpp:64,139-150`); while any slot is
  active, dispatch calls `next_batch_window()` (`commands.cpp:39-42`), which is `batch_step()`
  (`serve/batch.cpp:34-80`). `batch_step` builds one row set per active slot (`rows[S] = b` at
  `batch.cpp:72`) and calls `ver.run_slot_segs(...)` (`batch.cpp:236`). `--batch 2` / `--slots 2`
  creates two slot sessions (`load/sessions.cpp:68-130`, slot 0 is the solo session at
  `sessions.cpp:101`); `serve/verify.cpp:34-40` gives the verifier both slot sessions.
  With the pack's MTP drafter, `batch_spec` is true (`batch.cpp:457`), so the batch summary logs
  `slots/window` and `rows/window` (`batch.cpp:441-443`).
- `--spec 0` also exercises the verify path in `--serve`: `normalize_speculation_options` sets
  `o.spec = 1` and comments that every step is a one-token window through the verify path
  (`src/models/qwen4exp/cli/options.cpp:134-150`); `serve/verify.cpp:29` still sizes the verifier
  for at least 2 tokens, and `batch_step` still puts one row per active slot into
  `run_slot_segs`. We use `--spec 8` so solo windows can be multi-column and MTP drafting is active.
- The script sends solo `GEN` for both prompts first, then concurrent `BGEN` for slots 0 and 1, and
  compares every slot's greedy token list with its solo list.

PLE active:

- Both local packs carry `qwen4exp.ple.layers [1]` and the six `blk.1.ple_*` tensors.
  `load/vision.cpp:19-127` opens the PLE table and wires `ss.ple`; `load/sessions.cpp:59-66` refuses
  start unless `ss.ple.ready()` and logs `PLE on, table ... rows`.
- The verifier reads `ss.ple.ready()` in the solo window (`decode/verify/execution.cpp:87`), the
  batch window (`decode/verify/batch_execution.cpp:60`) and the layer recorder
  (`decode/verify/record.hpp:50`), and runs PLE at layer 1 (`decode/verify/record_layer.cpp:54,75,94`).
  With PLE on, `staging_` is used for `ple_q8_` and `ple_win_` (`lifecycle.cpp:263-269`).

Expert cache misses:

- `--expert-cache 512` keeps a small VRAM tier against 48 layers x 512 experts = 24,576 pairs
  (`--expert-profile data/profiles/qwen4exp-48x512.prof`, loaded at `load/model.cpp:84-113`).
  `load/cache_fill.cpp:18-19` states that after the profile fill every non-profiled expert stays a
  CPU miss; `load/cache_size.cpp:184-199` sizes the profile slots from the requested cache budget.
- `--adapt-swaps 0` stops adaptive swaps from replacing the profile placement
  (`serve/tiers.cpp:205-206` only allocates the routing usage table when `adapt_swaps > 0`), so
  misses are stable across solo and batch requests.
- `--mmap-experts` opts out of the resident RAM copy that `resolve_model_options` otherwise enables
  with a profile (`cli/options.cpp:51-53`; help `program/cli/help.cpp:216-227`). This host has 62 GiB
  total RAM (~55 GiB available); the experts alone are 50.3 GiB (IQ3_XXS) or 60.4 GiB (IQ4_XS), so
  the resident copy is not a reliable default. The VRAM misses are caused by the small
  `--expert-cache`, not by the choice of RAM complement: `--resident-experts` would serve the same
  misses from pinned RAM if the host had enough RAM.
- Solo evidence: `--decode-timing` logs `halo decode timing: ... per layer-window: CPU experts X
  (Y entries), VRAM hits Z, PCIe W` per request (`serve/qfn_finish.cpp:14-25`), and
  `halo serve: decode expert cache hit rate: P% (hits/lookups)` (`program/serve/request_finish.cpp:16-19`);
  the `DONE` line also carries hits and lookups. The script checks CPU experts > 0 and
  hits < lookups for each solo request.
- Batch evidence: `serve/batch.cpp:423-428` logs `halo batch: N windows, avg R rows, ... per
  layer-window: CPU experts C, VRAM hits H, PCIe P` when the batch slots go idle. The script checks
  windows > 0, CPU experts > 0, both slots admitted (`halo batch: slot N takes ...`), and the
  `halo batch spec` slots/window > 1.0 (proof that at least one batch window held both slots).

## Exact card commands

Run from the PR #189 checkout (`/home/sam/halopr2-notes/wt/189`, branch `rec189` at `45e1026`,
which is the `fork/qwen4exp/verifier-staging` head). Build the PR binary with `BUILD_TESTING=ON`
as usual, then run the driver from the repository root. Use `build/bin/halocline` from this
checkout, not an installed binary from another branch.

```sh
cd /home/sam/halopr2-notes/wt/189
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
ninja -C build halocline
python3 -B branches/halo-mistral/evals/2026-12-19/verifier-staging/run_card_coverage.py \
    build/bin/halocline \
    --model /home/sam/projects/halocline/models/QFN-UD-IQ4_XS-draft64.halo \
    --tokens 16 --prompts prose,conv \
    --log-dir /tmp/verifier-staging-189 \
    --report /tmp/verifier-staging-189/report.json
```

The smaller `QFN-UD-IQ3_XXS-draft64.halo` pack is an equivalent proxy-form alternative (same
`output.weight` Q6_K type 14, same PLE metadata, 50.3 GiB of experts instead of 60.4 GiB); run the
same command with `--model /home/sam/projects/halocline/models/QFN-UD-IQ3_XXS-draft64.halo`.
Both give the proxy head form only.

The driver exits 0 only when solo and batch greedy outputs match, every checked log condition is
present, no `halo ...: error:` line and no CUDA error pattern appears, and the engine exits 0 after
`QUIT`. It exits 1 on a wrong output or a missing/contradictory condition, and 2 on engine failure.
For a pack that provides the no-proxy head form (Q8_0 or another non-Q6_K native head), run the
same command with `--expect-head no-proxy`; the run then covers `lifecycle.cpp:270`'s
`head_logits_ = staging_` alias. With `--expect-head any`, the script prints which head form the
run covered and which one remains uncovered.

The driver reuses `tools/batch_identity.py`'s `run_batch` BGEN protocol helper and
`tools/model_file.py`'s `ModelFile` metadata reader. `tools/batch_identity.py` alone can be used
as a token-identity-only fallback, but it starts the engine twice and does not check the PLE,
expert-miss, batch-window or head-form log lines.

## Result marker

Results: PASS. Card run on the RTX 4090 at 450 W at head `88e3a0b` (exit 0, 29.7 s, no error lines):
- solo verify windows: 7 and 10 windows (avg T 3.00), drafts 10/12 and 8/15, hit rates 11.9%/9.6% (expert misses); 16 tokens each.
- batch verify windows: 11 windows, avg 3.55 rows, 1.55 slots/window, 1.82 tokens/window/slot, drafts 14/22, CPU experts 23.66/layer-window, VRAM hits 4.00; batch slots 0/1 token streams identical to their solo runs.
- PLE active: `PLE on, table 320001536 rows`.
- Head form: proxy (Q6_K output weight with vproxy, `q6k_vhead`); `head_logits_` separate buffer.

Gap: the no-proxy head form (`head_logits_ = reinterpret_cast<float*>(staging_)`, lifecycle.cpp:270) is NOT covered by this run: both local packs carry the Q6_K type-14 proxied head and no flag disables it. The script takes `--expect-head no-proxy` for a Q8_0/Q5_K-head pack when available.
