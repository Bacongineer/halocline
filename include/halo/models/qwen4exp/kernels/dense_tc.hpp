// include/halo/models/qwen4exp/kernels/dense_tc.hpp - dense projections of a verify window on int8 tensor cores.
//
// y[c][r] = sum over the row's 32-value blocks of the format's float term on the block's exact integer dot with
// column c's q8_1 codes (mma.sync, 16 rows x 8 columns per tile).  Terms per block:
//   Q4_K / Q5_K   d8 * (d * sc * dot - dmin * m * sum)      (sum: the block's q8_1 code sum)
//   Q6_K          d * d8 * (sc0 * dot0 + sc1 * dot1)        (the two 16-value halves)
//   IQ4_XS        d * d8 * (ls - 32) * dot
//   IQ3_S         d * d8 * (1 + 2 * sc) * dot
//   Q3_K          d * d8 * ((sc0 - 32) * dot0 + (sc1 - 32) * dot1)   (the two 16-value halves)
//   Q2_0          d * d8 * dot                              (d per 64 values)
//   Q8_0          d * d8 * dot                              (the block's int32 dot is exact)
// The terms are the native kernels' math with fewer roundings, not their bits.  Every column is summed in one order
// fixed by the shape (n_in, n_out) alone, so a column's value does not depend on how many columns ride along or where
// it sits.
//
// Weights are the GGUF row-major blocks; x_q8_1 holds ncols (1..8) columns of n_in / 32 q8_1 blocks.  n_in must be a
// multiple of 512, x_q8_1 16-byte aligned.  Needs thread-block clusters.
#pragma once

#include <cstddef>

namespace halo::kernels {

bool dense_tc_supported(int ggml_type, int n_in) noexcept;
/// The same for this call's shape and weights (IQ3_S is not taken: its one-tile path needed bulk copies, sm_90).
bool dense_tc_supported(int ggml_type, int n_in, int n_out, const void* weights) noexcept;

void dense_tc(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* stream);

/// A kernel on the stream meant to bring the 16-byte aligned `bytes` at w into L2.  Its bulk prefetches needed sm_90,
/// so on sm_89 it does nothing yet (roadmap: Ada's prefetch.global.L2, or drop the callers, behind an A/B).
void dense_tc_l2_prefetch(const void* w, std::size_t bytes, void* stream);

/// Which verify projections take dense_tc for every window width (bits): 1 GDN qkv, 2 GDN z, 4 GDN out, 8 QSA q,
/// 16 QSA out, 32 QSA k/v.
int dense_tc_mask();
/// The weight types dense_tc takes: Q4_K, Q5_K, Q6_K, IQ4_XS, Q3_K, Q2_0, Q8_0 (IQ3_S is refused by dense_tc_supported).
bool dense_tc_type_on(int ggml_type) noexcept;

}  // namespace halo::kernels
