#include "halo/kernels/sampler.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
using namespace halo::kernels;
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
int main(int argc, char**) {
    constexpr int nv = 262144, rows = 4;
    std::vector<float> l(nv * rows);
    std::mt19937 rng(48);
    std::normal_distribution<float> gaussian(0, 3.0f);
    for (auto& x : l) x = gaussian(rng);
    float* d;
    int* o;
    cudaStream_t stream;
    cudaEvent_t a, b;
    ck(cudaStreamCreate(&stream));
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    ck(cudaMalloc(&d, l.size() * 4));
    ck(cudaMalloc(&o, rows * 4 * 512));
    ck(cudaMemcpy(d, l.data(), l.size() * 4, cudaMemcpyHostToDevice));
    SamplerParams p[rows];
    const SamplerParams* pr[rows];
    for (int j = 0; j < rows; j++) {
        p[j].seed = 4607u + j * 22222u;
        p[j].top_k = 0;
        p[j].min_p = 0.005f;
        p[j].top_p = 1.f;
        pr[j] = p + j;
    }
    const int reps = argc == 1 ? 512 : 4;
    for (int r : {1, 4}) {
        for (int round = 0; round < (argc == 1 ? 8 : 1); round++) {
            ck(cudaEventRecord(a, stream));
            for (int i = 0; i < reps; i++) {
                for (int j = 0; j < r; j++) p[j].counter = uint64_t(j + 1) * 12345678911ull + i;
#ifdef CANDIDATE
                if (r > 1) {
                    if (!sample_independent_rows(d, r, nv, pr, o + i * r, stream)) return 3;
                    continue;
                }
#endif
                for (int j = 0; j < r; j++) sample_tokens(d + j * nv, 1, nv, nullptr, 0, *pr[j], o + i * r + j, stream);
            }
            ck(cudaEventRecord(b, stream));
            ck(cudaEventSynchronize(b));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, b));
            std::printf("us %d %d %.4f\n", r, round, ms * 1000 / reps);
        }
        std::vector<int> out(r * reps);
        ck(cudaMemcpy(out.data(), o, out.size() * 4, cudaMemcpyDeviceToHost));
        std::printf("ids %d", r);
        for (const auto v : out) {
            if (v < 0 || v >= nv) return 4;
            std::printf(" %d", v);
        }
        std::puts("");
    }
    ck(cudaFree(d));
    ck(cudaFree(o));
    ck(cudaEventDestroy(a));
    ck(cudaEventDestroy(b));
    ck(cudaStreamDestroy(stream));
}
