// src/models/mistral5/kernels/proj_rows.cu - BF16 trunk projection over a large prefill block, bitwise per column.
//
// One warp computes one output element using the exact accumulation tree of the small-row MMVF kernel:
// the block size B = mmvf_block_size(n_in) determines the logical thread assignment of weight pairs (pairs p =
// logical_t + B*i ascending); a physical warp lane l holds the WLOG = B / 32 logical accumulators t = w*32 + l.
// The warp reduces each logical warp with the same xor tree, selects the WLOG warp sums into lanes 0..WLOG-1
// (zero above) and reduces again, which is exactly the old two-stage warp/block reduction.
//
// The block tiles BN = 8 output rows by NT = 8 tokens.  The eight warps own the eight output rows and each keeps
// 8 x WLOG accumulators for the eight tokens.  Every K tile of B pairs loads the 8-token x tile and the 8-row
// weight tile into shared memory once, so x traffic falls by BN and weight traffic by NT while each column keeps
// the small-row order bit for bit.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::f32_from_bf16;

constexpr int kBN = 8;
constexpr int kNT = 8;

__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int BLOCK_SIZE>
__global__ void __launch_bounds__(256) bf16_proj_rows_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                            float* __restrict__ y, int n_in, int n_out, int n_tok) {
    constexpr int WLOG = BLOCK_SIZE / 32;
    extern __shared__ unsigned char smem[];
    float2* xt = reinterpret_cast<float2*>(smem);                            // [kNT][BLOCK_SIZE]
    uint32_t* wt = reinterpret_cast<uint32_t*>(xt + kNT * BLOCK_SIZE);      // [kBN][BLOCK_SIZE]
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int o0 = (int) blockIdx.x * kBN;
    const int t0 = (int) blockIdx.y * kNT;
    const int pairs = n_in / 2;
    const int tiles = (pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float acc[kNT][WLOG];
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
        for (int w = 0; w < WLOG; ++w) acc[j][w] = 0.0f;
    for (int tile = 0; tile < tiles; ++tile) {
        const int pbase = tile * BLOCK_SIZE;
        for (int idx = tid; idx < kNT * BLOCK_SIZE; idx += 256) {
            const int j = idx / BLOCK_SIZE, off = idx - j * BLOCK_SIZE;
            const int p = pbase + off, t = t0 + j;
            float2 v = make_float2(0.f, 0.f);
            if (t < n_tok && p < pairs) v = reinterpret_cast<const float2*>(x + (size_t) t * (size_t) n_in)[p];
            xt[idx] = v;
        }
        for (int idx = tid; idx < kBN * BLOCK_SIZE; idx += 256) {
            const int o = idx / BLOCK_SIZE, off = idx - o * BLOCK_SIZE;
            const int p = pbase + off, row = o0 + o;
            uint32_t v = 0;
            if (row < n_out && p < pairs)
                v = reinterpret_cast<const uint32_t*>(w + (size_t) row * (size_t) n_in)[p];
            wt[idx] = v;
        }
        __syncthreads();
        const int row = o0 + warp;
        if (row < n_out) {
#pragma unroll
            for (int w = 0; w < WLOG; ++w) {
                const int off = w * 32 + lane;
                const int p = pbase + off;
                if (p < pairs) {
                    const uint32_t weight = wt[warp * BLOCK_SIZE + off];
                    const float w0 = f32_from_bf16((uint16_t) weight);
                    const float w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
                    for (int j = 0; j < kNT; ++j) {
                        if (t0 + j < n_tok) {
                            const float2 input = xt[j * BLOCK_SIZE + off];
                            acc[j][w] = __fmaf_rn(w0, input.x, acc[j][w]);
                            acc[j][w] = __fmaf_rn(w1, input.y, acc[j][w]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    const int row = o0 + warp;
    if (row >= n_out) return;
#pragma unroll
    for (int j = 0; j < kNT; ++j) {
        const int t = t0 + j;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < WLOG; ++w) {
            const float ws = mmvf_warp_sum(acc[j][w]);
            if (lane == w) v = ws;
        }
        v = mmvf_warp_sum(v);
        if (lane == 0 && t < n_tok) y[(size_t) t * (size_t) n_out + (size_t) row] = v;
    }
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step)
        out[i] = ::halo::kernels::bf16_from_f32(x[i]);
}

}  // namespace

void f32_to_bf16(const float* x, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks64 = (n + 255) / 256;
    const unsigned blocks = (unsigned) (blocks64 > 65535 ? 65535 : blocks64);
    f32_to_bf16_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, out, n);
}

void bf16_proj_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || n_tok <= 0) return;
    const int block = mmvf_block_size(n_in);
    const dim3 grid((unsigned) ((n_out + kBN - 1) / kBN), (unsigned) ((n_tok + kNT - 1) / kNT));
    const cudaStream_t st = (cudaStream_t) stream;
#define HALO_M5_PROJ_CASE(N) \
    if (block == N) { \
        const size_t shmem = (size_t) kNT * N * sizeof(float2) + (size_t) kBN * N * sizeof(uint32_t); \
        bf16_proj_rows_kernel<N><<<grid, 256, shmem, st>>>(w, x, y, n_in, n_out, n_tok); \
        return; \
    }
    HALO_M5_PROJ_CASE(32);
    HALO_M5_PROJ_CASE(64);
    HALO_M5_PROJ_CASE(96);
    HALO_M5_PROJ_CASE(128);
    HALO_M5_PROJ_CASE(160);
    HALO_M5_PROJ_CASE(192);
    HALO_M5_PROJ_CASE(224);
    HALO_M5_PROJ_CASE(256);
#undef HALO_M5_PROJ_CASE
}

}  // namespace halo::models::mistral5::kernels
