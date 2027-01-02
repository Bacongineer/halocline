# Expert placement on NemoChonk

A uses main. B uses the PR. Both use ISTA-DASLab IQ3_S in ABBA order for decode and eight-slot tests.
The fixed tests use an explicit input profile. The separate adaptive test changes both the swap policy implementation and the profile source.

## Single-card comparison at 450 W

Each arm starts a new process on one RTX 4090. The benchmark uses FP8 KV, `--spec 3` and `--draft-window 3`.
No expert spills to SSD. All arms start with the same profile and 5,400 GPU slots.
[Placement](placement.csv) includes the PCIe probe and resident RAM for each process.

For [decode](bench.csv), divide total decode milliseconds by total windows across the two runs of three prompts.
Passes per second equal 1,000 divided by that result. The benchmark disables adaptive swaps.
The three [eight-slot rates](batch.csv) average two runs in tokens/s. Each counts only the interval with all eight streams active.
Prime measures the mean read time for 16,490 prompt tokens. The [answer scores](answers.csv) count exact matches after case and whitespace normalization.

| Arm | ms/window | passes/s | Short 8 | Prose 8 | Mixed 8 | Prime ms | Solo | Batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 16.0266 | 62.396 | 365.71 | 299.93 | 347.96 | 5607.70 | 20/24 | 20/24 |
| B | 16.0488 | 62.310 | 734.84 | 401.85 | 659.97 | 5829.45 | 20/24 | 20/24 |

Only the eight-slot runs enable adaptive swaps, with a budget of 16. A reads an explicit profile.
B reads a fresh copy of those bytes through `--expert-profile-save`. Both B files changed and had consistent forward and inverse ranks after exit.
The adaptive runs produced different token sequences. B read the prime more slowly but decoded the overlapping groups faster.
The second B probe measured 11.9 GB/s against 26.8 GB/s elsewhere in the timing runs.
Do not attribute the rate difference to one mechanism or extrapolate it to fixed placement.

[The device log](gpu.jsonl.xz) includes `mistral5_expert_resize_test`. It checks expert order through shrink and regrowth, not the contents of every weight.
[Sanitizers](sanitizers.txt) cover the layered and segmented caches, file homes and repinning.

## Fixed placement and quality

[A and B](quality.txt) have identical scores on all 6,300 rows. All 48 answer sequences also match between A and B.
The answer check uses 24 tasks alone and the same tasks in batches. It tests a small key, not general capability.
Each quality run uses BF16 KV without drafting. Two halves cover 100 chunks of 128 tokens at temperature 1.
Each chunk contributes positions 64 through 126. The second half starts at chunk 50 in the combined tables.
The local reference uses a BF16 trunk and MXFP4 experts. It is neither a full BF16 model nor the release WikiText reference.

Both builds measured PPL 13.4069, mean KLD 0.06139 and top-1 agreement 87.51% against this reference.
The fixed result does not establish identity with adaptive swaps enabled.

## Reproduction

[Run record](run-record.txt) lists revisions, SHA-256 values, build settings and exclusions.
[Starts](starts.jsonl) records each command, load, GPU state and service recovery. Times use UTC except for the labeled service timestamps.
Each lease ended with a service restart and a successful smoke request. The service did not answer any benchmark request.
Host load and paging can affect timings. They do not enter the score calculation.

[CTest results](gpu.csv) include fixture setup. The two skipped tests need another GPU or a missing NVFP4 pack.
Each line in `gpu.jsonl.xz` and `runs.jsonl.xz` is a JSON pair of relative name and output text.
Path labels replace local directories. The `.tsv.xz` files contain the scored rows in chunk order.
Use `tools/ppl_gate.py --report FILE` or `tools/ppl_gate.py --diff A B` on those files.

Build `PR` and `BASE` in separate checkouts as shown below. Use the revisions and inputs in the run record.
Export absolute paths for both roots, `PYTHON`, `PROFILE` and a new `OUT` directory.
Set the pack paths in `DENSE`, `SPARSE` and `ISTA` with `export`.
Also export `FIXTURES`, `IDS`, `BASE_0` and `BASE_1`. Set `FIXTURES` to the [fixture checkout](https://github.com/Bacongineer/halocline/tree/7e491bc7df18c5f1d6f7835fc13b46f50845bfc9/evals/2027-01-01/mistral5-mixed-gguf) root.
Its measurement commands generate `IDS` and both local KLD files. Use the same frozen placement profile for each arm.
The profile, model files and KLD inputs are external. Other inputs can change rounding and speed.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$PYTHON"
cmake --build build --parallel 4
```

Use a free card with Compute Sanitizer on `PATH`. Run `bash steps.sh` from this directory.
The script replays each command in time order and saves raw outputs. It does not manage services.
