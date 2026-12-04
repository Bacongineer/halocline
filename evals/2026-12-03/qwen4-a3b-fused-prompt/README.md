# A3B fused prompt experts: attempt, 2026-12-03/04

Status: **not shipped.** The shape-variant scaffolding, the Q4_K down decode and the A3B test case are written
(`attempt.patch`, `moe_fused_iq.cuh`), the Q4_K down is exact against an independent decode, and the A3B gate/up is
the existing kernel at 2048/512. The parity test's end-to-end number is 4.4e-2 against the double reference where MMQ
is 1.5e-2, so the change stays off and `main` keeps MMQ at A3B.

## What was built

- `moe_fused_iq.cu` split into `moe_fused_iq.cuh` (bodies, widths from `HALO_DIMS`) plus `moe_fused_iq_fn.cu`
  (Flash-Next) and `moe_fused_iq_a3b.cu` (A3B, IQ4_XS gate/up and Q4_K down only), with `moe_fused_iq.cpp` picking
  the active shape (`dims.hpp`, the `s2_expert_grouped` pattern). Compiles in about 5 s per variant.
- Q4_K down: block decode (6-bit scale/min via `get_scale_min_k4`, the low/high nibble halves), the affine epilogue
  `A * d_x * dot + B * d_x * sum(codes)` with `A = d*sc`, `B = -dmin*m`, and the H record's code sum in the 8 spare
  bytes of its 80-byte block record (offset 72), computed in the gate/up epilogue. A3B-only: Q4_K's 256-value
  super-block does not divide Flash-Next's 640.
- The gates (`fused_ring()` in `layout.cpp`, `fused_ok` in `experts.hpp`) removed for A3B.
- `prefill_fused_iq_test` runs one case per shape (Flash-Next 2560/640/top 10, A3B 2048/512/top 8) and gained the
  Q4_K pair; its MMQ arm's gate/up row stride was hardcoded 1280 and is now `2 * FF` (an A3B test bug).

## Verified

- The Q4_K decode matches ggml's `dequantize_row_q4_K` for all 256 values of a random block (independent Python).
- For any row: `dm[row][0] == exact(weights, H row)` (double, from the dumped H) to the last digit, e.g. row 0
  22.1984 both. So the down kernel is exact given H.
- The gate/up kernel's H matches a host recomputation to its int8 rounding (e.g. -63.865 against -62.577, a 2% int8
  step at a block max of 64).
- Flash-Next's arms still pass unchanged; the Q4_K arm's MMQ value is 1.469e-2 (in line with the other formats).
- No memory errors (`compute-sanitizer memcheck`), no shared-memory hazards (`racecheck`), deterministic under
  `CUDA_LAUNCH_BLOCKING=1` once the routing's slot order is accounted for (`group()`'s rows are not in a fixed order;
  H row k is the k-th slot, not the k-th token, so two runs' H buffers are not comparable byte for byte).

## Open

The fused arm's end-to-end error against the double reference is 4.367e-2 (worst row 9.3e-2) against MMQ's
1.469e-2. The down is exact and H is a 2% int8 rounding of the exact H, so either the A3B gate/up's H is coarser
than MMQ's q8_1 H for this pack (both are per-32 int8) or the test's exact-from-H arm is not comparing the rows it
thinks (it reported 4.1e-2 against the same H that the down reproduces exactly, which is contradictory). Next step is
a host-side H comparison per row with the slot order pinned, then a KLD gate on the real pack; do not enable the A3B
fused path before both pass.

The A3B prefill baseline (MMQ) for the before/after comparison is in `../qwen4-a3b-prefill-ab/before-a3b.json`.

## Where the next pass starts (concrete)

1. `prefill_fused_iq_test --no-ref --only=Q4_K` with the sentinel memset on `fb.ha` (the patch's test already has it):
   the routing's slot order is nondeterministic by design (`group()`'s atomic fill), so H row k is the k-th *slot*,
   not the k-th token. Pin it: dump `fb.slot` and compare each pair against a host H computed from that pair's token,
   or sort both sides by slot before comparing. The earlier "4.1e-2 fused vs exact-from-H" number came from comparing
   rows across two runs and is not trustworthy; the end-to-end number (4.367e-2 against MMQ's 1.469e-2) is.
2. If H is right, the remaining suspect is the gate/up's int8 activation format at 2048 wide (`quantize_act_native`
   per-32 max) against MMQ's q8_1. Compare the two paths' H for the same token and the same weights directly; the
   fused GU should be within a code of MMQ's H, not a few percent.
3. Only then enable the A3B gate (`fused_ring()` and `fused_ok`) and run the KLD/identity gate of ticket 27PNFRV
   item 7 on the real pack. The prefill baseline to beat is `../qwen4-a3b-prefill-ab/before-a3b.json`.
