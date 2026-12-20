# Selective read-ahead for Mistral experts

Add `--prefetch-misses` to a Mistral command to test this experimental option. It is off by default.

```sh
build-89/bin/halocline --model Mistral-5-Nano-MXFP4-mtp.halo --tokens 1,2,3 --max-context 8192 --prefetch-misses
```

After routing, each grouped MoE layer requests read-ahead for up to 64 distinct experts in plan order. The plan excludes experts that stay in the GPU cache or enter it during this block. The remaining experts use scratch space. The limit applies separately to each layer and block, not to the whole prompt.

The limit bounds the hint count only. It does not bound the block's reads: a block streams its misses through the scratch area in chunks, one chunk carries at most 32 missed blobs, and a long prefill block can span many chunks with more than 64 distinct misses. Blobs past the limit arrive through the block's own reads, one page fault at a time.

The engine skips these requests for pinned mappings. The single-row path does not use the grouped plan. The operating system can ignore a request. Hints can add system calls and disk traffic even when the pages already reside in memory.

Run `ctest --test-dir build-89 -R mistral5_expert_group_test` to check selection on the CPU. This test does not establish a speed gain or GPU output identity.

The planner checks every expert ID, even when the hint limit is zero or the list is full. The group test checks both cases. It also checks that the final chunk retains the misses beyond the hint limit.

The [reported decode comparison](https://github.com/T-Crypt/halocline/pull/127#issuecomment-7875450349) showed no gain. It did not compare cold starts with and without hints. For that comparison, check the actual slots per layer in the engine log. Mistral sizes the cache from free VRAM, so `--expert-cache` alone does not fix placement.
