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
No CUDA source changed. The [device checks](../mistral5-expert-device/) cover the GPU suite, sanitizers and model comparisons.

## Saved profiles and cache regrowth

[Lifecycle checks](lifecycle.txt) compare the new tests on `893f208272dad67766856324587afc8008672c92` with the fixes here.
The adapter test writes a learned profile and checks which file reaches the model.
It covers an absent file, an empty file and an explicit input profile.

[The host fixture](resize_host.py) compiles the Mistral shrink method with `src/core/expert_cache.cpp`.
It substitutes host memory for CUDA allocations and records which experts have RAM copies.
Physical slots correspond to logical slots `0, 2, 1, 3` in that order.
The cases cover success, refusal of the first or second unmap, and a failed handle release after unmapping.
Only slots that lost their backing belong in the refill queue. An existing RAM copy must survive a failed shrink.

Use the build above. For the historical comparison, use `adapter_vision_test.cpp` and `resize_host.py` from `d183e050`.
Copy them to the same paths on the parent.
Run these commands from each repository root:

```sh
cmake --build build --target mistral5_adapter_vision_test --parallel 2
ctest --test-dir build -R '^mistral5_adapter_vision_test$' --no-tests=error --output-on-failure
python3 evals/2027-01-01/mistral5-expert-placement/resize_host.py /opt/cuda/targets/x86_64-linux/include
```

The host fixture does not run a driver or validate the refilled weights.
On a free GPU, use a supported Mistral 5 Nano pack for the separate device regression.
The test compares the saved expert order before and after a shrink and regrowth without intervening requests.

```sh
HALO_MISTRAL5_PACK=/path/to/model.halo ctest --test-dir build -R '^mistral5_expert_resize_test$' --no-tests=error --output-on-failure
```

## Lazy regrowth (2027-01-01)

[Regrowth results](regrowth.txt) distinguish two failures.
On `107ff0c6`, shrink loses the slot mapping before it can record the refill.
On `d183e050`, shrink records both slots. Lazy growth then clears both records even when no slot returns.
The current fixture checks zero, partial and full growth. It shrinks the empty slots again, then fills both after regrowth.
The device test above checks ordinary regrowth, not the lazy sequence.

Run the current host fixture as above. For the older revisions, set `OLD` to a separate checkout of either revision.
`--base` adapts the fixture declarations and calls to the older method signature. It leaves the assertions and engine unchanged.

```sh
F="$PWD/evals/2027-01-01/mistral5-expert-placement/resize_host.py"
(cd "$OLD" && python3 "$F" /opt/cuda/targets/x86_64-linux/include --base)
```
