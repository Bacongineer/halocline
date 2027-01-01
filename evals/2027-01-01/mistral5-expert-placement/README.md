# Mixed-size expert placement

The [host checks](host.txt) use `31939a67385f172bc1b05f032a7dd65ba3ecefe3` as the base.
The adaptive swap fixture runs the actual queue and completion methods with host copies.
On the base, a large candidate discarded the only slot that a smaller candidate could use.
The reverse case allowed a small expert to replace a larger one. That exchange returns the wrong size of RAM slot.
The updated queue passes both cases and the existing copy, completion and error checks.

The layered test uses logical slots `0, 2, 3, 1, 4` in physical order.
After a shrink to three physical slots, layer 2 can still use logical slot 3.
The base refused that admission but accepted global placement in unmapped slot 1. The new checks reverse both results.
The host reproduction linked `expert_cache.cpp` and `expert_cache_per_layer_test.cpp` to host memory substitutes for CUDA and VMM.
It checks the actual mapping and admission logic, not driver behavior. The registered device test uses real CUDA memory.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel 4
ctest --test-dir build -R '^mistral5_(expert_group|adapt_swap)_test$' --output-on-failure --no-tests=error
PYTHONDONTWRITEBYTECODE=1 PYTHON="$PWD/.venv/bin/python" tools/verify.sh build
```

The Release build and all 146 CPU cases passed. Four nested converter fixtures skipped.
Only the platform boundary check failed. The base reported the same telemetry paths.
The base also fails with `WERROR=ON` on the unused `n_expert` parameter in Qwen prefill sizing.
No CUDA source changed. The device tests and model measurements have not run on this branch.
On a free card, check `expert_cache_per_layer_test`, `expert_cache_segmented_test` and `file_expert_homes_test` before the full GPU suite.
