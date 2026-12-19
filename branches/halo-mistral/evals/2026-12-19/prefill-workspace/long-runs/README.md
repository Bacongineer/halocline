# Long-context gate runs for PR #117 (2026-12-19, card RTX 4090 450 W)

REF: main `4275fc5` (`buildmain`, sha 6710cb12). NEW: branch `fix117` at `8d3b432` (`build117`, sha 754be3c1).
Pack: `/home/sam/projects/halocline/models/QFN-UD-IQ4_XS-draft64.halo`. Profile:
`data/profiles/qwen4exp-48x512.prof` (passed explicitly to both arms). One fresh `halocline --serve` process per run; the
driver sends one `GEN` request over stdin (same protocol as `tools/longctx/engine.py`, extended to keep `PP`, `PL` and
`P` logprob rows). All runs are greedy (`temperature=0`), 8 new tokens, `logprobs=5`, `--spec 0`, `--adapt-swaps 0`,
`--prompt-cache 0 --prompt-cache-every 0`, `--gpu 0`.

Prompt: `data/bench/prefill.ids` as the bench builds it: before (6) + fixed nonce (4) + body (16,647) x 4 + after (19)
= **66,617 tokens** (`sha256 b78c42ac86aafbea...`, max id 248,069 < logit_bias 248,320). Over 64K, multi-chunk.

## Exact card command

Run from the worktree `/home/sam/halopr2-notes/wt/117` with the card idle (only `kwin_wayland` in
`nvidia-smi --query-compute-apps`; the script checks this before every run and aborts if busy):

```
python3 branches/halo-mistral/evals/2026-12-19/prefill-workspace/long-runs/run_long_runs.py \
  --out /home/sam/halopr2-notes/long-runs-117 \
  --pack /home/sam/projects/halocline/models/QFN-UD-IQ4_XS-draft64.halo \
  --ref-bin /home/sam/halopr2-notes/buildmain/bin/halocline \
  --new-bin /home/sam/halopr2-notes/build117/bin/halocline
```

CPU-only syntax validation (no engine start, no GPU use):

```
python3 branches/halo-mistral/evals/2026-12-19/prefill-workspace/long-runs/run_long_runs.py --validate-cpu
```

That checks the binary SHA prefixes, `--help` for each binary, each scenario's flags through `--gpu-plan` under
`CUDA_VISIBLE_DEVICES=-1` (JSON rejection at `gpu 0: no GPU is visible` proves the flags parsed), and prompt fit
(`prompt + max_new + 8 <= --max-context`).

## Scenarios and engine flags

Common flags for every run: `--model PACK --gpu 0 --spec 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0
--expert-profile PROFILE`. `--serve` is passed before them.

| Scenario | Runs (fresh process each) | Scenario flags | Purpose |
|---|---|---|---|
| `long64k` | REF, NEW | `--kv int8 --max-context 131072 --expert-cache 2000 --prefill 4096 --resident-experts` | >64K prompt, 17 fixed chunks; compare greedy tokens and top-5 logprobs, record prefill speed/TTFT |
| `kv_stream` | REF, NEW | `--kv int8 --kv-resident 20480 --max-context 262144 --expert-cache 2000 --prefill 4096 --resident-experts` | streamed KV at the engine's minimum `--kv-resident 20480` (`qsa_kv_resident_min()`, help) on the same prompt |
| `cpu_spill` | REF, NEW | `--kv int8 --max-context 131072 --expert-cache 128 --prefill 4096 --mmap-experts --prefill-cpu-share 1.0` | small expert cache, file-backed (spill) experts, CPU prompt experts; checks `INFO spill_experts > 0`, small `INFO expert_slots` and `DONE file_mb > 0` |
| `abba262k` | REF, NEW, NEW, REF | `--kv int8 --max-context 262144 --expert-cache 2000 --prefill auto --resident-experts` | ABBA timing at `--max-context 262144`; same-build repeats also compared (REF1/REF2, NEW1/NEW2) |

Engine commands as the driver builds them (`BIN` = buildmain or build117, `PACK`/`PROFILE` as above):

```
BIN --serve --model PACK --gpu 0 --spec 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0 \
  --expert-profile PROFILE --kv int8 --max-context 131072 --expert-cache 2000 --prefill 4096 --resident-experts
BIN --serve --model PACK --gpu 0 --spec 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0 \
  --expert-profile PROFILE --kv int8 --kv-resident 20480 --max-context 262144 --expert-cache 2000 --prefill 4096 --resident-experts
BIN --serve --model PACK --gpu 0 --spec 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0 \
  --expert-profile PROFILE --kv int8 --max-context 131072 --expert-cache 128 --prefill 4096 --mmap-experts --prefill-cpu-share 1.0
BIN --serve --model PACK --gpu 0 --spec 0 --adapt-swaps 0 --prompt-cache 0 --prompt-cache-every 0 \
  --expert-profile PROFILE --kv int8 --max-context 262144 --expert-cache 2000 --prefill auto --resident-experts
```

Each run writes `OUT/<scenario>/<run>/{engine.log,stdout.log,run.json}`; the driver parses `PP`/`PL` lines (prefill
chunks and live blocks) from stdout, the engine's stderr log for `prompt chunk` / `prompt ... read in` / expert-tier /
`spill_experts` lines, and any `: error: ` / `ERR ` lines. `OUT/summary.json` holds the runs, comparisons, checks and
ABBA timing; the README results table below is rewritten from it. A non-ok run, a failed check, an output mismatch or an
engine error exits non-zero and names the reason.

## Expected fit on 24 GB

- `long64k` (`--max-context 131072`, int8 KV, cache 2000): expected to fit. Int8 KV at 131K is about 2 GiB, weights on
  the card with `--spec 0` about 3.7 GiB, profile-sized cache about 5.5-6 GiB, reserve/capture about 1 GiB; roughly
  12-13 GiB of 24 GB.
- `kv_stream` (`--max-context 262144`, `--kv-resident 20480`): expected to fit. Only 20,480 cells per QSA layer stay in
  VRAM (about 0.35 GiB); the rest of the ~4-5 GiB int8 KV stays in pinned RAM, which leaves more VRAM for experts.
- `cpu_spill`: expected to fit. Cache is ~0.15 GiB (about 150 slots); the prompt path cannot borrow from it and
  allocates its own chunk buffers (a few GiB), KV at 131K ~2 GiB, weights ~3.7 GiB; roughly 9-10 GiB.
- `abba262k` (`--max-context 262144`, int8 KV whole in VRAM, cache 2000): expected to fit (about 15-16 GiB: weights
  ~3.7, int8 KV ~4-5, cache ~5.5-6, reserve/capture ~1). If the engine refuses the start on 24 GB, the script records
  `status: refused` with the engine's error line (for example `no VRAM is left for the expert cache: ...`) instead of
  crashing, continues remaining runs and exits non-zero. In that case rerun the ABBA arm with streamed KV:
  `--abba-resident 20480` (adds `--kv-resident 20480` to the ABBA flags).
- Before the card run the exact free-VRAM plan cannot be printed CPU-only: `--gpu-plan` under
  `CUDA_VISIBLE_DEVICES=-1` stops at `gpu 0: no GPU is visible` (it needs NVML/CUDA free memory for the memory
  section), so `--validate-cpu` verifies flag parsing and the pack metadata only.

## Tool limitations

- `tools/longctx/longctx_gate.py` needs `.kld` bases from `tools/depth_kld` (built with llama.cpp); no bases are present
  in this checkout/worktree and building them is a separate step. This driver reuses the same engine protocol and
  pack, with prompts built from `data/bench/prefill.ids`, and compares greedy tokens plus top-5 logprobs rather than
  depth-KLD rows. `ppl_gate --diff` is being run separately.
- Engine `--gpu-plan` cannot produce its `memory` object under `CUDA_VISIBLE_DEVICES=-1`; the validation mode checks
  the JSON error and parsed `spec`/`max_context` only.
- PLE stays on its default `--ple-io direct` (the `--ple-io ram` mode locks the whole n-gram table in RAM, which does
  not fit beside the resident expert copy on this host); this matches the 2026-12-19 prefill-workspace screening.
- Logprob comparison uses the engine's printed 6-decimal `P` rows (`logprobs=5`); the pass bar is tokens equal, top-5
  ids equal and max abs dlogp <= 1e-4 (`--lp-tol`). Raw logs are retained for re-inspection.

## Results

Pending; this table is filled by `run_long_runs.py` from `summary.json`.

<!-- results:start -->
| Scenario | Run | Arm | Status | PP chunks | Prompt tokens | Prompt ms | Prefill tok/s | TTFT s | Note |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| all | - | - | pending | - | - | - | - | - | - |
<!-- results:end -->
