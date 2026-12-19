# GDP single-token graph replay: direct versus replay (pending the GPU window)

Protocol for branches/halo-mistral/GDP-GRAPH.md. Not run yet: the GPU is occupied by the serving engine. Every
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

Status: pending the GPU window. The script writes the completed table to `OUT/README.md` and the raw data to
`OUT/summary.json`; paste the completed rows here.

| Arm | TC | kv_fp8 | power limit (W) | tokens equal | ms/tok D | ms/tok G | capture cost (ms) | graph memory (MiB) |
|---|---|---|---|---|---|---|---|---|
| pending | | | | | | | | |

Decision criteria per the design doc: reject if graph launches, or expert-cache capacity lost to graph memory,
offset the savings. No speed claim.
