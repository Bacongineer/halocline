# Grouped MoE verification

Source: `322e3a8bcc282acfb725fbfe8be307caf3d28050` on `halo-mistral` base `20d1888`.
The build used Linux x64, GCC 16.2.1, CUDA 13.5.79 and Release sm_89.
The RTX 4090 used driver 620.85.02 with a 450 W power limit.

- [Host JUnit](verify-host.xml): all six Mistral CPU tests passed.
- [GPU JUnit](verify-gpu.xml): the prefill and grouped verification tests both passed. Neither skipped.

The GPU fixture compared grouped MXFP4 with the per-row kernel at two, three and four rows.
The fixture builds its own cache tables. It does not test the engine's cache updates.
No pack, model quality check or speed measurement was involved.

The GPU tests ran serially under one exclusive Berth lease. The worker returned zero.
The first release check saw the lease in `releasing` and returned an error.
The next check found no lease and unchanged service states.

## Reproduction

Run from the source root with `nvcc` on PATH. Use a fresh build directory.
Run the last command only inside an exclusive Ada lease.

```sh
steps=branches/halo-mistral/evals/2026-12-20/verify-dispatch/steps.sh
sh "$steps" build build
CUDA_VISIBLE_DEVICES=-1 sh "$steps" host build
sh "$steps" gpu build
```

The script checks JUnit membership and rejects failures and skips. The reports appear in the build directory.

## Executable SHA-256

```text
b8f19c627ad3a38606c125624fda4c2d19693f4abdd184cdd59c4039637aa470  mistral5_grouped_moe_parity_test
4162815253035d99ae10882728ac6dabb94699e5f6ac21d75e1e11d0788d69e6  mistral5_grouped_moe_parity_gpu_test
326a137062ce0e0544ef9f1f7a5a73820dc97e6f515fb6cf8ab12e5df9f1ded5  mistral5_prefill_parity_test
```
