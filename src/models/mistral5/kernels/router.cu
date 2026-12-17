// src/models/mistral5/kernels/router.cu - the Mistral MoE router: sigmoid scores + score-space bias, top-10,
// renormalise, scale 3.16, all on the device.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// One block per token row.  Shared: scores[n_expert], keys[n_expert], selected scores[k].  The selection is by
// rank (count of experts with a larger key, or an equal key and lower index), which is the stable descending
// order the CPU comparator's partial_sort produced.
__global__ void router_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert, int k,
                                   int32_t* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ float smem[];
    float* s_score = smem;
    float* s_key = smem + n_expert;
    float* s_sel = smem + 2 * n_expert;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const float* l = logits + (size_t) row * n_expert;
    for (int e = tid; e < n_expert; e += nt) {
        const float sc = 1.0f / (1.0f + expf(-l[e]));
        s_score[e] = sc;
        s_key[e] = sc + bias[e];
    }
    __syncthreads();
    for (int e = tid; e < n_expert; e += nt) {
        const float ke = s_key[e];
        int rank = 0;
        for (int f = 0; f < n_expert; ++f) {
            if (f == e) continue;
            const float kf = s_key[f];
            if (kf > ke || (kf == ke && f < e)) ++rank;
        }
        if (rank < k) {
            ids[(size_t) row * k + rank] = e;
            s_sel[rank] = s_score[e];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.f;
        for (int i = 0; i < k; ++i) sum += s_sel[i];
        for (int i = 0; i < k; ++i) weights[(size_t) row * k + i] = s_sel[i] / sum * 3.16f;
    }
}

}  // namespace

void router_topk(const float* logits, const float* bias, int n_rows, int n_expert, int k, int32_t* ids, float* weights,
                 void* stream) {
    if (n_rows <= 0 || n_expert <= 0 || n_expert > 512 || k <= 0 || k > 64) {
        halo::log::error("halo mistral5", "router_topk: bad geometry rows=%d experts=%d k=%d", n_rows, n_expert, k);
        std::abort();
    }
    const size_t shmem = (size_t) (2 * n_expert + k) * sizeof(float);
    router_topk_kernel<<<(unsigned) n_rows, 512, shmem, (cudaStream_t) stream>>>(logits, bias, n_expert, k, ids, weights);
    check("router_topk");
}

}  // namespace halo::models::mistral5::kernels
