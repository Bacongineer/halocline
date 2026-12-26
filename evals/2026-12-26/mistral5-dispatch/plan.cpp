#include "halo/models/mistral5/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using namespace halo::models::mistral5;

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}

template<class T> T* alloc(const std::vector<T>& v) {
    T* p;
    check(cudaMalloc(&p, v.size() * sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ofstream out(argv[1], std::ios::binary);
    std::mt19937 rng(176);
    std::vector<int> res(512);
    std::vector<uint64_t> slots(512);
    std::vector<float> x(kDevMoeMaxRows * kDevMoeLatent);
    for (int e = 0; e < 512; ++e) slots[e] = 0x700000000000ull + 0x200000ull * e;
    for (auto& v : x) v = (int(rng() % 2048) - 1024) * 0.03125f;
    auto* ptrs = alloc(slots);
    auto* dx = alloc(x);
    auto* dr = alloc(res);
    auto* ids = alloc(std::vector<int>(kDevMoeMaxEntries));
    DeviceMoeLayerPlan *plan, host;
    MoeLayerMailbox *mb, *dev;
    check(cudaMalloc(&plan, sizeof(host)));
    check(cudaHostAlloc(&mb, sizeof(*mb), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&dev, mb, 0));
    cudaStream_t s;
    cudaEvent_t start, end;
    check(cudaStreamCreate(&s));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    bool warm = false;
    for (int rows = 1; rows <= 8; ++rows) {
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<int> picks(rows * 10);
            for (int i = 0; i < rows * 10; ++i)
                picks[i] = mode == 3 && i % 2 == 0 ? 5 : (i % 10 < 3 ? i % 10 : int(rng() % 509) + 3);
            for (int e = 0; e < 512; ++e) res[e] = mode == 0 || (mode != 2 && e % 4 != 3) ? e : -1;
            check(cudaMemcpy(dr, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(ids, picks.data(), picks.size() * 4, cudaMemcpyHostToDevice));
            check(cudaMemset(plan, 0x5A, sizeof(host)));
            std::memset(mb, 0xA5, sizeof(*mb));
            auto run = [&] { kernels::mxfp4_device_plan(ids, rows, 10, 512, 7, dr, ptrs, 512, plan, dev, dx, 768, s); };
            run();
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(&host, plan, sizeof(host), cudaMemcpyDeviceToHost));
            assert(host.n_entries == 10 * rows && mb->ready == 7 && mb->n_entries == host.n_entries);
            assert(host.n_vram + host.n_cpu == host.n_entries);
            assert(out.write(reinterpret_cast<const char*>(&host), sizeof(host)));
            assert(out.write(reinterpret_cast<const char*>(mb), offsetof(MoeLayerMailbox, partials)));
            if (mode > 1) continue;
            if (!warm) {
                for (int i = 0; i < 48000; ++i) run();
                warm = true;
            }
            float us[7];
            for (float& v : us) {
                check(cudaEventRecord(start, s));
                for (int i = 0; i < 256; ++i) run();
                check(cudaEventRecord(end, s));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&v, start, end));
                v *= 1000.f / 256;
            }
            std::sort(us, us + 7);
            std::printf("%s/%d %.4f\n", mode ? "mixed" : "resident", rows, us[3]);
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(s));
    check(cudaFreeHost(mb));
    for (void* p : std::vector<void*>{ptrs, dx, dr, ids, plan}) check(cudaFree(p));
}
