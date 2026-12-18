# Decode packed MXFP4 pairs without changing the pack

Design only. [llama.cpp draft #34534](https://github.com/ggml-org/llama.cpp/pull/34534) explores packed lookups on HIP. Its results do not establish an Ada speedup. The local starting point is `e2m1x2_permute` in `include/halo/kernels/narrow_bf16.cuh`.

### Implementation plan

- Inspect the generated instructions for `e2m1` in `mxfp4.cu` and `mxfp4_group.cu`. Stop if the compiler already emits an equivalent sequence.
- Prototype a shared pair decoder using byte permutations. Decode both nibbles from the byte each lane already owns. Convert the exact unscaled values to float before applying the existing scale arithmetic.
- Preserve signed zero, UE8M0 scaling, lane ownership and accumulation order. Avoid a pack rewrite, activation quantization or a new reduction tree.
- Keep the activation clamp, BF16 rounding points and expert combination unchanged. Evaluate independently of row tiling.

### Checks

Compare all packed bytes and scale edge cases against the scalar decoder. Check output bits on real expert shapes. Compare per-function SASS, register use and kernel time before measuring decode throughput. Reject the change if spills or extra conversions erase the savings.
