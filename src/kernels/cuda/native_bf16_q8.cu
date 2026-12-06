// src/kernels/cuda/native_bf16_q8.cu - native_mmvq for BF16 weights (GGML type 30): the native-dense callers hand every
// projection its q8_1 activations, so a BF16 matrix (the UD-Q8_K_XL tiers keep attention, GDN and shared-expert
// projections in BF16) runs on the same arguments as the quantized ones.
//
// y[j * n_out + r] = sum_b d(x_j, b) * sum_i bf16(w[r][32 b + i]) * q(x_j, b, i), fp32 throughout.  A warp per row:
// lane L reads 16 bytes (8 weights, a quarter of one q8_1 block) per step, L + 32 steps along the row; its products
// with the block's 8 codes are summed in order, scaled by the block's d, and added to the lane's total; the lanes
// meet in the xor tree.  The weights are read once for all columns.  A column's arithmetic does not depend on how
// many columns the call has.
//
// Where a caller holds the fp32 activations, bf16_gemv_fp32_mmvf_multi (llama.cpp's MMVF) is the better product:
// no activation rounding.  This kernel is the fallback every native-dense caller can take.
#include "halo/kernels/native_mmvq.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace halo::kernels {
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

constexpr int kWarps = 8;   // rows per CTA

__device__ __forceinline__ float bf(uint32_t w, int hi) {
    return __uint_as_float(hi ? (w & 0xffff0000u) : (w << 16));
}

template <int NC>
__global__ void __launch_bounds__(kWarps * 32) bf16_q8_kernel(const uint16_t* __restrict__ w, const Q81* __restrict__ x,
                                                              float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;              // q8_1 blocks per column
    const int steps = n_in / 256;          // 32 lanes x 8 weights
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) row * n_in);
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    for (int s = 0; s < steps; ++s) {
        const int c8 = s * 32 + lane;      // the lane's 8 weights: values 8 c8 .. 8 c8 + 7
        const uint4 q = __ldcs(wr + c8);
        const float f[8] = {bf(q.x, 0), bf(q.x, 1), bf(q.y, 0), bf(q.y, 1), bf(q.z, 0), bf(q.z, 1), bf(q.w, 0), bf(q.w, 1)};
        const int b = c8 >> 2, o = (c8 & 3) * 8;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const Q81* blk = x + (size_t) j * nb + b;
            // two 4-byte loads: a q8_1 block is 36 bytes with its codes at offset 4, so qs + o is only 4-byte aligned
            const int* qv = reinterpret_cast<const int*>(blk->qs + o);
            const int2 v = make_int2(qv[0], qv[1]);
            const float d = __low2float(blk->ds);
            float p = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) p = fmaf(f[i], (float) (int8_t) (v.x >> (8 * i)), p);
#pragma unroll
            for (int i = 0; i < 4; ++i) p = fmaf(f[4 + i], (float) (int8_t) (v.y >> (8 * i)), p);
            acc[j] = fmaf(d, p, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) y[(size_t) j * n_out + row] = v;
    }
}

template <int NC>
void launch(const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    bf16_q8_kernel<NC><<<(unsigned) ((n_out + kWarps - 1) / kWarps), kWarps * 32, 0, s>>>(
        (const uint16_t*) w, (const Q81*) x, y, n_in, n_out);
}

}  // namespace

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 256 != 0 || n_out <= 0 || ncols < 1 || ncols > 8 || !weights || !x_q8_1 || !y)
        throw std::invalid_argument("native BF16 MMVQ: n_in a positive multiple of 256, n_out > 0, 1..8 columns");
    const auto s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: launch<1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: launch<2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch<3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch<4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch<5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch<6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch<7>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: launch<8>(weights, x_q8_1, y, n_in, n_out, s); break;
    }
}

}  // namespace halo::kernels
