# NemoChonk mixed GGUF checks

[Host results](host.txt) compare the new converter tests on `2f3330ae3cf505785f69c8fe99cdc07b6ffa2254` with this change.
The CPU suite passed all 126 registered cases. Its converter suite skipped an unrelated A3B fixture.
The optional shared KV timing measurement did not run. This check makes no GPU execution or speed claim.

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
