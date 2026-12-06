// include/halo/kernels/bf16_proj.hpp - one entry for every BF16 projection (GGML type 30: the UD-Q8_K_XL tiers keep
// attention, GDN, indexer and shared-expert projections in BF16).
//
// Default: bf16_gemv_fp32_mmvf_multi, llama.cpp's MMVF on the fp32 activations (no activation rounding: the lossless
// product).  With bf16_tc_set(true) (the engine's --bf16-tc), shapes the tensor-core kernel takes run on
// mma.sync m16n8k16 BF16 x BF16 with fp32 accumulate: the activations are rounded to BF16 (round to nearest even)
// first, so it is a lossy option, reported as such.  Either product gives a column the same bits whatever the number
// of columns in the call, which the verify windows need.
#pragma once

#include <cstdint>

namespace halo::kernels {

/// y[j][r] = sum_k w[r][k] * x[j][k] for columns j < n_tok (1..8): w [n_out][n_in] BF16 row-major, x [n_tok][n_in]
/// fp32, y [n_tok][n_out] fp32.  Enqueued on `stream`; no allocation (graph capture safe).
void bf16_proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream);

/// --bf16-tc: the tensor-core product for the shapes it takes (bf16_tc_supported), MMVF for the rest.  Set once at
/// load, before any projection runs.
void bf16_tc_set(bool on);
bool bf16_tc_on();
/// The tensor-core kernel's shapes: n_in a multiple of 128, n_out of 16, 1..8 columns.
bool bf16_tc_supported(int n_in, int n_out, int n_tok);
/// The tensor-core product itself (for the parity test): rounds x to BF16, fp32 accumulate.  false: unsupported shape.
bool bf16_tc_mm(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream);

}  // namespace halo::kernels
