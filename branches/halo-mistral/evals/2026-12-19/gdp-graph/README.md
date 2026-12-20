# GDP single-token graph replay: direct versus replay

Protocol for branches/halo-mistral/GDP-GRAPH.md. Ran on the card at head `649b006`; results were recorded in commit `2c5d15e`. Every
row below records the `HALO_MISTRAL_TC` state and the `kv_fp8` state of the run, because both change the kernels
baked into the capture (the projection path switches with `HALO_MISTRAL_TC`).

Card: NVIDIA GeForce RTX 4090, 24564 MiB. The serving engine holds about 23.4 GiB of it, so the window must free
the slot first. Power limit before each measured arm: `nvidia-smi -q -d POWER | grep -E 'Power Limit|Draw'`
and `nvidia-smi -pl <W>` to restore the standing limit; record the limit value in every result row.

## Arms and order

Direct arm D is the recorded command plus `--diag-no-gdp-graphs`; graph arm G is the same command without the
flag (the default, graphs on). The flag is the only difference between the arms.

ABBA order per pair (direct D, graph G): D G G D, one fresh session per pair, three pairs per configuration.

1. Greedy-token equality: 256 consecutive decoded tokens, identical prompt, `HALO_MISTRAL_TC` off and on. The
   token streams must be byte-identical; any divergence stops the evaluation (a capture would be reusing state
   the audit says is fixed).
2. State reset and fresh session: reset mid-stream and restart the session; streams must still match direct.
3. Steady-state latency: tokens 64..256 of each stream, ms/token per run; the pair median is the pair result.
4. Capture cost: the `gdp graph capture` log lines give the per-capture count; measure wall time of the first
   decoded token (the capture row) against the steady-state median.
5. Graph memory: `nvidia-smi --query-gpu=memory.used` before and after the captures, same process, no other work.

## Run

The engine binary is built with `HALO_MODELS=mistral5` (`branches/halo-mistral/README.md` uses `build-89`).
Stop the serving engine first; the script refuses a card with any GPU process other than `kwin_wayland`.
Set the standing power limit before measuring (`nvidia-smi -pl <W>` if needed); `--power-limit-w` is recorded
and checked against `nvidia-smi`, not applied.

CPU-only checks:

    python3 -m py_compile branches/halo-mistral/evals/2026-12-19/gdp-graph/run_gdp_graph_eval.py
    python3 branches/halo-mistral/evals/2026-12-19/gdp-graph/run_gdp_graph_eval.py --help

Card run (both `HALO_MISTRAL_TC=0` and `=1`; bf16 KV by default, pass `--kv fp8` for the FP8 KV/indexer state):

    python3 branches/halo-mistral/evals/2026-12-19/gdp-graph/run_gdp_graph_eval.py \
        --engine build-89/bin/halocline \
        --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
        --tokens 256 --pairs 3 \
        --out branches/halo-mistral/evals/2026-12-19/gdp-graph/run \
        --power-limit-w 350

The script starts a fresh engine process per run with `--spec 0 --prompt-cache 0` (one token per decode window;
every request starts at position 0) and differs only by `--diag-no-gdp-graphs` between the arms D and G.
`--out` must be a fresh or empty directory; the script writes `<run>.engine.log` and `<run>.protocol.log` per
run, plus `summary.json` and a generated `README.md` table. The serve protocol has no RESET command: arm 2
cancels a request mid-stream with `STOP` and sends the same prompt again; with `--prompt-cache 0` that request
starts at position 0 and the model's `reset_state()` clears the state, and the script requires `RESUME 0` and
`DONE reused 0` for every request. A fresh process covers the restart. The script reports raw numbers and never
computes or claims a speedup.

## Results

Status: ran on the card at head `649b006` and recorded at commit `2c5d15e` (RTX 4090, 450 W, bf16 KV, Mistral-5-Nano-MXFP4-mtp, 256 tokens, 3 pairs). Full table and per-run detail: `run/README.md`; raw data `run/summary.json`; logs `run/*.engine.log` and `run/*.protocol.log`.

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

Steady-state numbers are the median of per-pair medians over tokens 64..256; capture cost is the G first-decode median minus the G steady median (negative means the capture row was faster than the steady median); graph memory is G minus D after captures. Capture lines: 32 in G (layers 0..31), 0 in D, every run. Raw values only; no speed claim.

Decision criteria per the design doc: reject if graph launches, or expert-cache capacity lost to graph memory,
offset the savings. No speed claim.

## Corrections (2026-12-20)

Each D G G D group starts a fresh engine process for each run, not one per group.
The example uses 350 W. The recorded run used 450 W (`run/summary.json`).
Use a fresh output directory instead of `run/`.
The runner now checks each launch against the initial measured limit, even without `--power-limit-w`.

Arm 4 compares pooled medians, not isolated capture time.
Arm 5 subtracts D’s memory increase since READY from G’s increase since READY.
The repository contains the summary and table, not the engine or protocol logs.
