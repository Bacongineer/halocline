# Prove grouped MoE parity on Mistral 5 verify windows

Design PR for tests and fixtures only. Scope: `src/models/mistral5` and its tests. Base: commit 20d1888 on `halo-mistral`.
The tree must be clean at that commit. This file is the only change in the design pass.

Rules for the whole PR:

- Do not change any default.
- Do not add an env var or a flag.
- Do not add a second validator.
- Do not make or report speed claims. Report parity results only.
- Run Mistral suites only. Do not touch other models or their tests.

## 1. Result this PR must produce

Prove these statements with tests. Parity means: same input bytes give same output bits.

1. The grouped expert path and the per-row expert path produce bitwise equal `moe_latent_out_` rows.
   Test verify windows of 2, 3 and 4 rows.
2. The result does not depend on prefill. Do not call a prefill-size block in the new fixtures. Keep the prefill
   arms in `tests/models/mistral5/prefill_parity_test.cpp` unchanged.
3. The cache policy difference changes placement only. It changes no output bit. See section 3.
4. No unsafe slot eviction and no pointer aliasing. See section 4.
5. Parity also holds from warm cache state and under cache churn. See section 5.

The branch already claims bitwise equality. `src/models/mistral5/expert_group.hpp:1-9` states it. The comment at
`model.cpp:1577-1580` repeats it. This PR tests that claim on the window sizes that the claim covers today.

## 2. Current code anchors

Line numbers match commit 20d1888. Re-check each line before you rely on it.

Path choice, in `src/models/mistral5/model.cpp`:

- `decode_window`: model.cpp:1137. The verify window enters at model.cpp:1150 through `forward_rows`.
- `forward_rows` guard: model.cpp:1858. `T > 1` marks a verify window capture at model.cpp:1144-1149.
- Branch point: model.cpp:2067-2076. `use_grouped_moe(slots_per_layer_, T)` selects grouped. The `else` loop at
  model.cpp:2070-2075 is the per-row path.
- Rule: `use_grouped_moe` at `src/models/mistral5/expert_group.hpp:174`. Grouped runs when
  `slots_per_layer > 0 && rows > 1`. So windows of 2..4 rows take the grouped path. Single-row decode keeps
  the per-row path.
- Window size cap: `kMaxWindow = 4` at model.cpp:70. `max_window()` clamps `spec_` at model.cpp:1206-1208. The
  adapter rejects `--spec` above 4 at `src/models/mistral5/adapter.cpp:104`.
- Prefill floor: `kMinPrefillRows = 256` at model.cpp:64. A prefill block never has 2..4 rows. That is why the
  window test can be separate from prefill.

Grouped path, `run_grouped_moe`, `model.cpp:1581`:

- Geometry guard: model.cpp:1582.
- Plan build, heat add, resident pick: model.cpp:1583-1593.
- Hit counters, cache contents before the block loads: model.cpp:1595-1600.
- Evict cached non-resident experts: model.cpp:1602-1612.
- Admit new resident experts, free-slot scan, blob copy, stamp, pointer table: model.cpp:1613-1631. The blob copy
  uses `cudaMemcpyAsync` on `stream_` at model.cpp:1625-1626.
- Reorder for cache, entry staging, copies: model.cpp:1633-1647.
- Chunk plan call: model.cpp:1648-1649 with `kGroupEntries` and `kGroupScratchBlobs`.
- Chunk loop: model.cpp:1651-1682. Scratch map resets per chunk at model.cpp:1653. The scratch blob copy is at
  model.cpp:1667-1668. The per-entry blob pointer is at model.cpp:1673.
- Combine in selection order: the `mxfp4_expert_combine` call near the end of `run_grouped_moe` (around
  model.cpp:1683).

Per-row path, `model.cpp`:

- `prepare_experts`: model.cpp:1690. Free-slot scan at model.cpp:1699-1704. LRU eviction at model.cpp:1705-1714.
  Map write and blob copy at model.cpp:1715-1722. Pointer write at model.cpp:1724. The no-cache branch at
  model.cpp:1726-1734 streams 10 blobs through `expert_blobs_`.
- `run_routed_ffn`: model.cpp:1738. Pointer copy at model.cpp:1742. Kernel at model.cpp:1745.

Cache state, members in `model.cpp:2175-2185`. The arrays are `expert_cache_`, `slots_per_layer_`,
`expert_ptrs_dev_`, `host_ptrs_`, `slot_expert_` and `expert_slot_`. The counters are `slot_stamp_`,
`expert_heat_`, `use_clock_`, `hits_` and `lookups_`.

- Slot and heat arrays are assigned at model.cpp:1095-1097. Slot count comes from free VRAM at model.cpp:1079-1104.
  A session gets the cache only when slots per layer reach `kTopK`.
- Buffers: `expert_blobs_` scratch at model.cpp:1039. `expert_ptrs_dev_` at model.cpp:1041. Group device arrays at
  model.cpp:1044-1046. `host_ptrs_` at model.cpp:1047. Group host arrays at model.cpp:1049-1051. `R` equals
  `prefill_rows_` at model.cpp:1002.
- Constants: `kMoeLayers = 28` (model.cpp:60), `kMaxRows = 8` (model.cpp:63), `kGroupEntries = 2048`
  (model.cpp:68), `kGroupScratchBlobs = 32` (model.cpp:69), `kExperts = 512` (model.cpp:76), `kTopK = 10`
  (model.cpp:77), `kBlobBytes = 3342336` (model.cpp:93).

Host helpers, `src/models/mistral5/expert_group.hpp`:

- `build_expert_group_plan`: :39. `add_expert_group_heat`: :70. `select_resident_experts`: :82. `chunk_expert_group_plan`: :139.
  `reorder_expert_group_plan_for_cache`: :107. `combine_expert_partials_ref`: :177. All are pure host code. They
  need no GPU.

Existing tests:

- `tests/models/mistral5/expert_group_test.cpp`, ctest `mistral5_expert_group_test`, host only
  (`CMakeLists.txt:179-183`). It covers plan order, the fallback rule, combine order, heat, resident choice,
  reorder and chunk bounds.
- `tests/models/mistral5/prefill_parity_test.cpp`, ctest `mistral5_prefill_parity_test`, GPU
  (`CMakeLists.txt:207-211`). Its grouped block checks grouped kernels against `mxfp4_expert_ffn` bitwise. It
  uses T = 4, 3 blobs, and hand-made chunks of 20 entries. It does not use the production chunker constants. It
  has no warm state, no churn and no placement arms.

Gap this PR closes: the window case, the production constants, warm state, churn, placement arms, and the two
cache bookkeeping rules, all under test.

## 3. How to isolate the cache-policy difference

The grouped path picks residents with LFU heat. The per-row path evicts by LRU stamp. The two rules leave the
cache in different shapes after the same blocks. That is expected. It is not a defect. The defect would be an
output that depends on cache shape.

Isolate it this way:

1. Fix the arithmetic inputs. Use the same activations, the same gate weights and the same expert ids in every
   arm. Fix the expert blob bytes too. Use one seeded blob set in every arm.
2. Change only the cache history and the placement of the same blobs. Arm A: cold cache. Arm B: warm from
   per-row blocks first. Arm C: warm from grouped blocks first. Arm D: churn, see section 5.
3. Require one bitwise answer across arms. Compare with a `same_bits` loop like
   `prefill_parity_test.cpp:28-34`.
4. Do not compare cache contents across paths. Do not compare `hits_` or `lookups_` across arms. Their meaning
   differs per path. Model.cpp:1595-1600 counts a grouped block before its loads. Model.cpp:1735 counts each
   per-row use. Keep counters out of the parity contract.
5. If one arm differs, bisect in this order: one layer, then one block, then the FFN section only. The cache arm
   is the only variable. A cross-arm difference is a placement bug, not a policy bug.

## 4. How to detect unsafe eviction and pointer aliasing

Check these invariants after each block. The host fixture checks them on the mirror state. The GPU fixture
recomputes each expected pointer and compares.

- I1, bijection: for each layer, every expert names at most one slot and every slot names at most one expert.
  `expert_slot_[layer * kExperts + e] = s` holds exactly when `slot_expert_[layer * slots_per_layer_ + s] = e`.
  Occupied slots never exceed `slots_per_layer_`.
- I2, provenance: every blob pointer in the per-entry table names one allowed source. That source is the
  resident slot of the entry's own expert. A scratch index also qualifies when the current chunk binds it to
  that same expert.
  Recompute each expected value from the plan. Compare against the table. The table build is at
  model.cpp:1655-1673.
- I3, no mid-block overwrite: every write into `expert_cache_` or `expert_blobs_` is a `cudaMemcpyAsync` on
  `stream_` (model.cpp:1625-1626, 1667-1668, 1720-1721, 1729-1730). Every kernel that reads them also runs on
  `stream_`. A second stream that touches blob memory is a defect. Add a grep check for `cudaMemcpyAsync` calls
  that name `expert_cache_` or `expert_blobs_` and inspect every hit.
- I4, scratch reuse across chunks: `scratch_slot` resets per chunk at model.cpp:1653. Chunk 2 may bind scratch
  index 0 to an expert different from the one chunk 1 had there. Force that collision in the GPU fixture. Require
  bitwise parity. A mismatch means a stale `hb[i]` from a previous chunk reached a kernel.
- I5, region disjointness: `expert_cache_` and `expert_blobs_` come from separate allocations (model.cpp:1039 and
  the cache allocation in model.cpp:1079-1104). In the fixture, keep the resident region and the scratch region in
  separate allocations with poisoned guard gaps. After each block, check that no byte in a gap changed. Also place
  one blob at two different bases. Outputs must match. That catches stride or offset arithmetic errors.
- I6, eviction order: the grouped eviction at model.cpp:1602-1612 frees slots before the admit copies at
  model.cpp:1625-1626 overwrite them. The per-row eviction at model.cpp:1705-1714 clears the old expert's map
  entry before the new mapping. Assert I1 after each sequence that mixes both paths: grouped block, single-row
  block, grouped block.

The mirror host fixture models the four arrays, the clock and both rules. It replays block sequences and checks
I1 and I2 after every block. The mirror is a fixture, not production code. A later PR may move the bookkeeping
from `run_grouped_moe` and `prepare_experts` into `expert_group.hpp`. That same fixture would then drive the
extracted code.
That extraction touches shared code. It is outside this PR. Open a separate issue for the decision.

## 5. Warm state and cache churn coverage

Warm state means: blocks ran before, so cache shape differs at the first measured block. Build it on the host by
replaying warm-up blocks. Build it on the GPU by pre-filling the mirror state and choosing resident pointers.

### Warm-state arms

All arms use the same fixed inputs per block. All compare bitwise.

- W1 cold. Empty mirror state. The first block is the measured block, with T in {2,3,4}. Baseline parity.
- W2 warm per-row. Run per-row blocks first, then the measured grouped block, with the same ids. Catches output that depends on LRU stamps left by model.cpp:1629.
- W3 warm grouped. Run grouped blocks first, then the measured block again. Catches output that depends on heat growth across blocks.
- W4 churn. Alternate hot and cold id sets so admits and evictions run every block, with T in {2,3,4}. Catches eviction desync and aliasing under I1 to I6.
- W4b tight slots. Use `slots_per_layer_ = kTopK = 10` in the mirror. One T=4 block selects 40 distinct ids. The chunker must split into two chunks with bypass counts 32 and 8. Covers the production bypass limit at model.cpp:1663.
- W5 scratch collision. Chunk 1 and chunk 2 bind scratch index 0 to different experts. Catches a stale pointer across chunks under I4.
- W6 placement. Run the same block with every expert moved between resident positions and scratch positions. Catches output bound to an address under I5.

Note on end-to-end churn: the real `slots_per_layer_` comes from free VRAM at load time
(model.cpp:1079-1104). A test cannot set it. Do not claim controlled churn end to end. Controlled churn lives in
the host mirror and the GPU fixture. An optional observation run may serve greedy with `--spec 4` and compare
accepted tokens with `--spec 0` on a fixed prompt set. Report it as observation. It is not part of the parity
contract. Keep it out of any pass claim.

### Implementation plan

Actual anchors are in sections 2 to 5. Do not edit anchors into production code as part of this PR. Production
files change only if a fixture catches a defect.

Files:

1. New host test: `tests/models/mistral5/expert_cache_state_test.cpp`. It includes
   `models/mistral5/expert_group.hpp`. It holds the mirror cache model from section 4. It runs arms W1-W4b.
   Register it beside `mistral5_expert_group_test` at `CMakeLists.txt:179-183`. Copy that block. Name the test
   `mistral5_expert_cache_state_test`. Keep `halo_cpu_test` and `TIMEOUT 60`.
2. New GPU test: `tests/models/mistral5/verify_window_parity_test.cpp`. It copies the fixture style of
   `prefill_parity_test.cpp` (seeded rng, `check`, `same_bits`). It drives `build_expert_group_plan`,
   `add_expert_group_heat`, `select_resident_experts`, `reorder_expert_group_plan_for_cache` and
   `chunk_expert_group_plan`. Use `kGroupEntries` and `kGroupScratchBlobs` for the first three calls. It then
   runs `mxfp4_expert_w1_group` and `mxfp4_expert_w2_group`. It finishes with `mxfp4_expert_combine`. The
   reference is the per-row loop
   with `mxfp4_expert_ffn`, as in `prefill_parity_test.cpp` grouped block. It runs arms W1-W6. Register beside
   `mistral5_prefill_parity_test` at `CMakeLists.txt:207-211`. Use `halo_gpu_test` and `TIMEOUT 180`.
3. No change to `model.cpp`, `expert_group.hpp`, defaults, flags or env vars.

Order of work:

1. Write the host mirror and its invariants. Run W1.
2. Write the first negative fixture, both parts below.
3. Run the controls. They must be red in the intended way before anything else.
4. Add arms W2-W4b. Check each arm's selected test name appears in ctest output.
5. Add the GPU fixture with W1 and W5 first, then W2-W4, W6 and the poison-gap check.
6. Run all four mistral suites. Record verbatim results.

First negative fixture:

- Part A, host. Feed the mirror one corrupted block. Make two entries of different experts point at one scratch
  index inside one chunk. The I2 provenance check must report a violation. Assert that it reports. If the checker
  stays silent, fix the checker. Do not continue.
- Part B, GPU. Run the W1 inputs, then run a deliberate alias arm: two entries of different experts share one
  blob. The comparison against the per-row reference must report a bit mismatch. Wrap it as an expected-failure
  control. The control passes only when the mismatch is detected.
- Record both as the falsification evidence for the suite. Then run every production arm. If a production arm
  fails against unmodified code, that is a real defect. Keep the failing assertion. Stop and report to the issue
  tracker
  with the block, layer, expert, slot and both pointer values. Do not weaken a comparison. Do not skip the arm.

Build and test commands, run them in this order:

```sh
cmake -S . -B build-89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5
ninja -C build-89 mistral5_expert_group_test mistral5_expert_cache_state_test
ctest --test-dir build-89 -R "mistral5_(expert_group|expert_cache_state)_test" --output-on-failure
```

On a machine with a free RTX 4090. Stop or switch the `Halocline-Mistral-5-Nano` fleet entry first. The engine
holds 23.4 GiB of VRAM. See `branches/halo-mistral/README.md`.

```sh
ninja -C build-89 mistral5_prefill_parity_test mistral5_verify_window_parity_test
ctest --test-dir build-89 -R "mistral5_(prefill_parity|verify_window_parity)_test" --output-on-failure
ninja -C build-89 halocline
python3 tools/check_model_layering.py
tools/check_cu_includes.sh
```

Check the ctest selection is non-empty. The output must name each new test. A green run of zero selected tests is
a failure. Do not run benches. Do not add timing to any report.

Decision conditions. Stop and report to the issue tracker when:

- A production arm shows a bit mismatch.
- An invariant I1 to I6 fails on a production arm.
- You need a seam in `model.cpp`, a new flag, or a default change to continue.
- You need to edit an existing assertion in `prefill_parity_test.cpp` or `expert_group_test.cpp`.
- You want to extract the session cache bookkeeping into `expert_group.hpp`. That touches shared code. It needs
  a separate decision.
- The eviction or residency policy itself must change. That is a behavior decision, not test work.

Stop conditions. Stop the task and hand back when:

- The unmodified tree at commit 20d1888 does not build.
- The GPU is busy, or free VRAM is below the fit note in `branches/halo-mistral/README.md`.
- A path in this plan overlaps an open PR.
- The work grows past the files listed here.

Report format:

- Files changed, one line each.
- Each arm with its observed result and the ctest-selected test names.
- The two negative-control results, verbatim.
- Any defect with block, layer, expert, slot and pointer values.
- Residual risks. End-to-end churn is uncontrolled. Counters are outside the contract. The mirror is
  a fixture copy, not the production state machine.
- No speed numbers.
