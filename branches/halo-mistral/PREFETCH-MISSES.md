# Selective read-ahead for Mistral experts

Add `--prefetch-misses` to a Mistral command to test this experimental option. It is off by default.

```sh
build-89/bin/halocline --model Mistral-5-Nano-MXFP4-mtp.halo --tokens 1,2,3 --max-context 8192 --prefetch-misses
```

After routing, each grouped MoE layer requests read-ahead for up to 64 distinct experts in plan order. The plan excludes experts that stay in the GPU cache or enter it during this block. The remaining experts use scratch space. The limit applies separately to each layer and block, not to the whole prompt.

The engine skips these requests for pinned mappings. The single-row path does not use the grouped plan. The operating system can ignore a request. Hints can add system calls and disk traffic even when the pages already reside in memory.

Run `ctest --test-dir build-89 -R mistral5_expert_group_test` to check selection on the CPU. This test does not establish a speed gain or GPU output identity.
