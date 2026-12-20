# GDP single-token graph replay: direct versus replay

See [the implementation](../../../GDP-GRAPH.md) and [the results](run/README.md).
The results come from `649b006`. Commit `2c5d15e` records the run.
The repository contains [the summary](run/summary.json) but not the original engine and protocol logs.

## Protocol

D adds `--diag-no-gdp-graphs`. G uses the default graph path.
The runner compares D and G separately for each `HALO_MISTRAL_TC` setting.
Each process uses `--spec 0 --prompt-cache 0`.

1. Compare the greedy token streams for the same prompt. Stop on divergence.
2. Send `STOP` during generation. Repeat the prompt in the same process, then in a new process.
   Check that each request starts at position zero and reuses no tokens.
3. Run three D G G D groups per setting. Start a new process for each of the four runs.
   Compare the medians of the group medians for tokens 64 through 256.
4. Count captures and compare the first interval with steady decoding. The first interval starts at `REUSED` and ends at the first `T`.
   Pool runs separately for D and G. Subtract the steady median from the first interval median.
   Both controls and graph runs show negative differences. This comparison does not isolate capture time.
5. Measure GPU memory after `READY` and after the one-token request in each process.
   Subtract the increase for D from the increase for G. This difference does not measure lost expert capacity.

## Reproduction

Build the `mistral5` engine as described in the [branch README](../../../README.md).
Reserve exclusive GPU access before the run. Use an empty output directory.
The runner checks the requested power limit but does not change it.
Before each launch it checks the initial measured limit, even without `--power-limit-w`.

    python3 branches/halo-mistral/evals/2026-12-19/gdp-graph/run_gdp_graph_eval.py \
        --engine build-89/bin/halocline \
        --model /mnt/models/halocline/packs/Mistral-5-Nano-MXFP4-mtp.halo \
        --max-context 8192 --tokens 256 --pairs 3 --kv bf16 \
        --out gdp-results-bf16 --power-limit-w 450

For FP8 KV, use `--kv fp8` and a separate output directory.
Keep the engine logs, protocol logs, `summary.json` and generated table together.
Record the binary and model digests, load and expert placement for each comparison.

## Recorded results

The RTX 4090 run used BF16 KV at 450 W. The runner did not yet enforce the initial limit before each launch.
Each G process recorded 32 captures for layers 0 through 31. D recorded none.
The 256-token streams matched within each TC setting, including after reset and restart.
The [per-run table](run/README.md) includes both timing controls and the memory readings.
The record does not establish fixed expert placement or a speed improvement.
