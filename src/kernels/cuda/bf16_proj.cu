// src/kernels/cuda/bf16_proj.cu - see include/halo/kernels/bf16_proj.hpp.
//
// The tensor-core product (--bf16-tc).  A CTA owns 16 output rows; its 8 warps split n_in into 8 equal ranges (whole
// k16 steps).  Per k16 step a warp loads its A fragment (16 rows x 16 values of w, 4-byte words: every 32-byte sector
// it touches is used whole) and its B fragment (the 8 columns' 16 values of x, rounded to BF16; columns >= n_tok are
// zero) and issues one mma.sync m16n8k16 with fp32 accumulate, steps in ascending order.  The warps' 16 x 8 partial
// sums meet in shared memory and are added in warp order.  A column's value depends only on its own x and w: the
// mma keeps columns apart and the zero columns add nothing, so it is the same for any n_tok.
#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/bf16_gemv.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace halo::kernels {
namespace {

constexpr int kRows = 16, kCols = 8, kWarps = 8;
std::atomic<bool> g_tc{false};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const uint32_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return a | (b << 16);
}

__global__ void __launch_bounds__(kWarps * 32) bf16_tc_kernel(const uint16_t* __restrict__ w,
                                                              const float* __restrict__ x, float* __restrict__ y,
                                                              int n_in, int n_out, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float part[kWarps][kRows][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;                   // the fragment's group and thread in group
    const int r0 = blockIdx.x * kRows;
    const int span = n_in / kWarps, k_begin = warp * span, k_end = k_begin + span;
    const uint16_t* wa = w + (size_t) (r0 + g) * n_in;       // rows g and g + 8 of the tile
    const uint16_t* wb = wa + (size_t) 8 * n_in;
    const bool col_on = g < n_tok;                            // B column g
    const float* xc = x + (size_t) (col_on ? g : 0) * n_in;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = k_begin; k < k_end; k += 16) {
        const int ka = k + t * 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wa + ka);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wb + ka);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wa + ka + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wb + ka + 8);
        uint32_t b0 = 0, b1 = 0;
        if (col_on) {
            const float2 v0 = *reinterpret_cast<const float2*>(xc + ka);
            const float2 v1 = *reinterpret_cast<const float2*>(xc + ka + 8);
            b0 = pack_bf16(v0.x, v0.y);
            b1 = pack_bf16(v1.x, v1.y);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    part[warp][g][t * 2] = c[0];
    part[warp][g][t * 2 + 1] = c[1];
    part[warp][g + 8][t * 2] = c[2];
    part[warp][g + 8][t * 2 + 1] = c[3];
    __syncthreads();
    if (threadIdx.x < kRows * kCols) {
        const int row = threadIdx.x / kCols, col = threadIdx.x % kCols;
        if (col < n_tok) {
            float s = part[0][row][col];
#pragma unroll
            for (int i = 1; i < kWarps; ++i) s += part[i][row][col];
            y[(size_t) col * n_out + r0 + row] = s;
        }
    }
#endif
}

}  // namespace

void bf16_tc_set(bool on) { g_tc.store(on); }
bool bf16_tc_on() { return g_tc.load(); }

bool bf16_tc_supported(int n_in, int n_out, int n_tok) {
    return n_in > 0 && n_in % (kWarps * 16) == 0 && n_out > 0 && n_out % kRows == 0 && n_tok >= 1 && n_tok <= kCols;
}

bool bf16_tc_mm(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    // 4-byte w words and 8-byte x pairs: the rows start where the arena and the slab put them (256-byte aligned)
    if (!bf16_tc_supported(n_in, n_out, n_tok) || ((uintptr_t) w & 3) != 0 || ((uintptr_t) x & 7) != 0) return false;
    bf16_tc_kernel<<<(unsigned) (n_out / kRows), kWarps * 32, 0, (cudaStream_t) stream>>>(w, x, y, n_in, n_out, n_tok);
    return true;
}

void bf16_proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    if (g_tc.load() && bf16_tc_mm(w, x, y, n_in, n_out, n_tok, stream)) return;
    bf16_gemv_fp32_mmvf_multi(x, n_in, w, y, n_out, n_in, n_out, n_tok, stream);
}

}  // namespace halo::kernels
