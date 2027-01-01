# NemoChonk mixed GGUF checks

[Host results](host.txt) compare the new converter tests on `2f3330ae3cf505785f69c8fe99cdc07b6ffa2254` with this change.
The CPU suite passed all 126 registered cases. Its converter suite skipped an unrelated A3B fixture.
The optional shared KV timing measurement did not run in that suite.

## Reproduction

Run these commands from the repository root with the test dependencies in `.venv`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWERROR=ON \
  -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel 3
.venv/bin/python -B -m unittest discover -s tools/convert -p test_mistral5_gguf.py -v
PYTHONDONTWRITEBYTECODE=1 PYTHON="$PWD/.venv/bin/python" tools/verify.sh build
```

Use [Xylolabs IQ3_XXS](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/4cbd4c25ac527ad3690c65b42f9c9e24bc73362f) with the [NemoChonk draft and BF16 projector](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137).
The projector input included the explicit tanh GELU setting from [Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json).
The [pack procedure](../../../docs/model-file.md#nemochonk-native-pack) describes the two layouts.
The host check compared each payload digest and the decoded metadata with a separately converted pack from the same inputs.

## CUDA instruction scope

The merge base with `halo-mistral` was `9fba0bbf73f2f3af5b0f026a02dcf7ffa3e5b930`.
The [SASS comparison](../../../gates/mistral5-mixed-gguf/) isolates this update from the previous draft head `2f3330ae`.
Ninja dependencies selected 28 of 125 CUDA objects, including all users of changed headers.
The previous head used the same compile commands with its own source paths.

```sh
d=gates/mistral5-mixed-gguf
python3 tools/halocline/sass_gate.py compare "$d/before.sass.txt" "$d/after.sass.txt"
python3 tools/halocline/sass_gate.py compare-funcs "$d/before.functions.txt" "$d/after.functions.txt"
```

Both commands return 1 for changed instructions. Only the existing batched projection kernels changed.
The new functions cover MXFP4 expert products and projection dispatch.
The function comparison found 2,100 identical, 20 changed, 86 new and no removed functions.
Separate compilations took 80.06 s for `iq_kernels.cu`, 2.71 s for `moe_mmq.cu` and 14.28 s for `mmq_mxfp4.cu`.
Each used its Ninja compile command with separate output and dependency files.

## GPU checks

One RTX 4090 ran at a 450 W limit with driver 620.85.02. The process used CPUs 2–7 and 10–15.
The engine source was `d0c65b38e2e77519ae00570c91355d842158a26f`.
The follow-up changes only tests, evals and documentation.

| Arm | Engine | Pack | File bytes | Host embedding bytes |
|---|---|---|---:|---:|
| A | `2f3330ae` | ISTA-DASLab IQ3_S | 45021923566 | 1610612736 |
| B | `d0c65b38` | ISTA-DASLab IQ3_S | 45021923566 | 1610612736 |
| C | `d0c65b38` | Xylolabs IQ3_XXS | 46431209294 | 553648128 |

The [test ledger](gpu.txt) records each executable digest and the latest result for each test.
Of 152 GPU cases, 150 passed. The CPU fixture provider also passed.
`window_gemm_two_gpu` needs two cards. `generate_prompt_test` needs the Qwen3.8-FN-NVFP4 fixture.
Both skipped. All 22 Mistral5 cases passed, including the three pack checks with C and again with B.
Within other passing cases, the route test excluded 16 ties. The dense test excluded two unsupported one-tile shapes.
The cvec test omitted its second device. Two MoE tests omitted 30 optional glue checks.

The four targeted cases passed both Compute Sanitizer tools with zero errors.
The complete device MoE test passed under CTest but exceeded the 248 s worker limit under memcheck.
`--native-iq` runs the native device plan checks without the asynchronous mailbox tests.
Initcheck found uninitialized bytes when the test copied the whole plan, including inactive rows.
The fixture now fills the plan before each launch. The default test still runs all cases.

```sh
export HALO_MISTRAL5_PACK="$XYLO" HALO_QWEN35_PACK="$QWEN27B"
ctest --test-dir build -L gpu -j1 --no-tests=error --output-on-failure
HALO_MISTRAL5_PACK="$ISTA" ctest --test-dir build -R 'mistral5_(draft_restore|prefill_batch|sparse_bypass_gpu)_test' -j1 --no-tests=error
for tool in memcheck initcheck; do
  for test in native_prompt_group fused_native_parity colmajor_down; do
    compute-sanitizer --tool "$tool" --error-exitcode 99 "build/mistral5_${test}_test" || exit 1
  done
  compute-sanitizer --tool "$tool" --error-exitcode 99 build/mistral5_device_moe_gpu_test --native-iq || exit 1
done
```

The suite ran serially in five groups with fixture dependencies intact.
The [MXFP4 product](product.txt) uses 768 inputs, 4,096 outputs, 32 warmups and 512 calls timed with CUDA events.
The same weights stay hot. The rate counts two operations per multiply-add and excludes activation quantization.
The CPU reference dequantizes the weights and accumulates in double precision.
It reads FP16 scales for decode and FP32 scales for MMQ. Using decode scales for both failed the comparison.
The largest absolute error was below `4.87e-7`. Relative error uses a denominator floor of `0.01`.

## Quality

The [local check](quality.csv) used 100 distinct 128-token chunks from repository text at `d0c65b38`.
Each chunk starts with BOS. Positions 64 through 126 predict the next token through single-token decode.
The teacher used the Mistral 5 Nano checkpoint with its BF16 trunk, MXFP4 experts and 3,600 GPU slots.
All three arms used BF16 KV, no drafting and 5,400 GPU slots. Each used the same frozen expert profile.
The token bytes and special IDs matched across packs. All three arms used the same target IDs and reference rows.
The two 50-chunk files use the [branch quantizer](../../../branches/halo-mistral/scripts/kld_from_logits.py).
This is not the maintainer's [frozen WikiText check](../../../branches/halo-mistral/scripts/KLD_BASE.md) or an all-BF16 checkpoint.

| Arm | Rows | Perplexity | Mean KL | p99 KL | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| Reference | 6300 | 12.9644 | | | |
| A | 6300 | 13.4069 | 0.061389 | 0.385185 | 87.51% |
| B | 6300 | 13.4069 | 0.061389 | 0.385185 | 87.51% |
| C | 6300 | 13.2196 | 0.039179 | 0.236184 | 90.60% |

The table pools rows before computing each statistic. A and B produced identical score files, not necessarily identical raw logits.
C reduced mean KL by 36.2% relative to B on these inputs. This result does not predict instruction accuracy.
On the [24 fixed questions](answers.csv), A and B returned identical token IDs, with 20 correct alone and in batches.
C scored 19 alone and 20 with six slots. It wrote `3 + 8 = 11` instead of just `11`.
It answered `reason-04` correctly only in the batch. All 144 replies stopped naturally.

## Throughput

[Native bench](bench.csv) ran A B C C B A in one session at 450 W. Each launch started a new engine.
The three prompts use Tekken IDs, not the Qwen fixtures. All requests stopped naturally.
The table shows means of the two launches per arm. The structured prompt produced 191 tokens and accepted 127 of 128 drafts.

| Arm | Structured ms/window | Passes/s | Structured tokens/s | Conversation tokens/s | Prose tokens/s |
|---|---:|---:|---:|---:|---:|
| A | 16.622 | 60.16 | 176.79 | 128.14 | 96.62 |
| B | 16.569 | 60.35 | 177.35 | 121.86 | 96.75 |
| C | 17.748 | 56.34 | 165.56 | 108.41 | 91.63 |

Conversation and prose used sampling. Output lengths differed between packs.
The conversation gap between A and B reversed in a B A A B check.
One control there reported a 6.8 GB/s PCIe probe instead of 26.8 GB/s. Do not infer a build speedup.
Host reclaim and swap activity varied during loads. These are decode measurements, not load times.

[Concurrent runs](eight.csv) used A B C and C B A in two sessions at 450 W.
All arms kept 5,400 expert slots with swaps disabled. The other experts stayed in page-locked RAM.
A separate 6,000-slot trial moved experts to RAM on C, so it does not enter the comparison.
The eight short requests averaged 352.83, 354.58 and 327.24 aggregate tokens/s for A, B and C respectively.
Reading 16,490 fresh tokens averaged 5.618, 5.602 and 5.811 s respectively.
C was slower than B on both measures. These results do not measure adaptive serving.

The [workload](../../2026-12-26/mistral5-eight/workload.py) counts batch tokens only during full overlap after admission.
For batches, `read_ms` includes admission and `ms` ends at the first completed stream.
For solo cases, the engine reports prompt and decode time. The draft counts and ID hashes cover complete replies.
All 186 final responses stopped naturally. The intermediate `DONE` before `BADM` marks admission, not completion.
Every number sequence passed after parsing. Spacing and sampled prose varied, even within one arm.

## Measurement commands

Use absolute paths for each pack, the engine under test and a fixed `PROFILE`.
Use a new `OUT` directory for each launch. Set `WORK` to a new directory for the shared fixtures.
The [answer key](../../2026-12-29/nemochonk-review/answers.py) uses the repository tokenizer.
The profile digest identifies the placement input. A different profile can change rounding and speed.

```text
SHA-256
control     87e35c6b9f038ba171546c39f2c846e3135e0096e0e832c076b59bb1b6267d8f
candidate   1493fc22209c237c660c5c64dba23b11d0f381944f199311158ab01acd5a6716
bench       74cf6733f7d8a7d98d4178b632dfe4377f4d4e6df01699e68acba3442ff21175
profile     6fbb41bb8045aaaf133cdb362ad89d497470657265f39b15cf7fe5496673eb70
base0.kld   f8b0e56bc3c4bb2bb6280259263a6c7eb7cdcf9309584725fa503dbe800b5b14
base1.kld   fba140e422e998602d7de30f7da3531332f310f878125d3e7c5c910782dabf65
```

```bash
set -eu
d=evals/2027-01-01/mistral5-mixed-gguf
py=.venv/bin/python
mkdir "$WORK" "$OUT"
"$py" -B "$d/build.py" "$WORK" product teacher
"$WORK/product"
"$py" -B "$d/fixtures.py" fixtures "$XYLO" "$WORK/ids"
for i in 0 1; do
  ids="$WORK/ids/part$i.i32"
  "$WORK/teacher" "$CHECKPOINT" "$PROFILE" "$ids" "$WORK/$i.f32"
  "$py" -B "$d/fixtures.py" convert "$ids" "$WORK/$i.f32" "$WORK/base$i.kld"
done
```

Run these commands for each arm with the candidate bench and the indicated engine and pack.

```bash
common=(--engine "$ENGINE" --model "$PACK" --gpu 0 -o json)
flags=(--trunk bf16 --vision-weights on-demand --resident-experts --prefill 2048
       --expert-profile "$PROFILE" --expert-cache 5400 --adapt-swaps 0 --prompt-cache 0 --suffix-draft 0)
build/bin/halocline-bench "${common[@]}" --logs "$OUT/perf" -t conv,struct,prose --fixtures "$WORK/ids" \
  --seed 7 -- "${flags[@]}" --kv fp8 --max-context 16384 --spec 3 --draft-window 3
"$py" -B "$d/batch.py" "$ENGINE" "$PACK" "$PROFILE" "$OUT/trace"
for mode in solo batch; do
  "$py" -B evals/2026-12-29/nemochonk-review/answers.py run "$ENGINE" "$PACK" "$PROFILE" "$OUT/$mode" "$mode"
done
for i in 0 1; do
  build/bin/halocline-bench "${common[@]}" --logs "$OUT/part$i" --quality 50 --quality-t 1 \
    --kld-base "$WORK/base$i.kld" -- "${flags[@]}" --kv bf16 --max-context 4096 --spec 0
done
"$py" -B "$d/fixtures.py" score "$WORK/ids" "$OUT/part0/rows.tsv" "$OUT/part1/rows.tsv"
```
