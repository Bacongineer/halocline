#include "halo/models/mistral5/kernels.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

using namespace halo::models::mistral5::kernels;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> T* alloc(size_t n, T value) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    std::vector<T> h(n, value);
    check(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ofstream bits(argv[1], std::ios::binary);
    constexpr int q = 3072, k = 9216, v = 4608, dim = 1536, state = 24 * 64 * 128, bytes = dim / 32 * 36;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(112);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    auto random = [&](int n) {
        auto* ptr = alloc<float>(n, 0.f);
        std::vector<float> h(n);
        for (auto& x : h) x = dist(rng);
        check(cudaMemcpy(ptr, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        return ptr;
    };
    auto* query = random(q * 8);
    auto* keys = random(k * 8);
    auto* values = random(v * 8);
    auto* gate = random(dim * 8);
    auto* decay = random(24 * 8);
    auto* beta = random(72 * 8);
    auto* weights = alloc<uint16_t>(dim, 0x3f80);
    auto* raw = alloc<float>(dim * 8, 0.f);
    auto* out = alloc<float>(dim * 8, 0.f);
    auto* packed = alloc<uint8_t>(bytes * 8, 0);
    auto* live = random(4 * state);
    auto* slots = alloc<float>(8 * state, 0.f);
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int t : {1, 2, 3, 4, 8, 0}) {
        GdpBatchSeg seg[4]{};
        for (int i = 0; i < 4; ++i) {
            auto& s = seg[i];
            s.qconv = query + q * i;
            s.kconv = keys + k * i;
            s.vconv = values + v * i;
            s.decay = decay + 24 * i;
            s.beta = beta + 72 * i;
            s.gate = gate + dim * i;
            s.state = live + i * state;
            s.gated = out + dim * i;
            s.rows = 1;
#ifdef CANDIDATE
            s.gated_q8 = packed + bytes * i;
#else
            s.raw = raw + dim * i;
#endif
        }
        const int n = t ? t : 4;
        auto launch = [&] {
            if (t) {
                gdp_recurrence_window(query, keys, values, decay, beta, weights, weights, 24, 128, 64, 3, t, 0, q, k, v,
                                      live, t > 1 ? slots : nullptr, t > 1 ? state : 0,
#ifdef CANDIDATE
                                      {gate, weights, eps, out, packed, nullptr}, dim, nullptr);
#else
                                      raw, dim, nullptr);
                if (t == 1) rmsnorm_gated_groups(raw, gate, weights, 24, 64, eps, out, nullptr, packed);
                else rmsnorm_gated_groups_window(raw, gate, weights, 24, 64, eps, t, dim, out, dim, nullptr, packed);
#endif
            } else {
#ifdef CANDIDATE
                gdp_recurrence_batch(seg, 4, weights, weights, 0, weights, eps, nullptr);
#else
                gdp_recurrence_batch(seg, 4, weights, weights, 0, nullptr);
                rmsnorm_gated_batch(seg, 4, weights, 24, 64, eps, dim, dim, 1, nullptr);
                halo::kernels::quantize_q8_1_rows(out, 4, dim, packed, nullptr);
#endif
            }
        };
        launch();
        auto save = [&](auto* ptr, int count) {
            std::vector<char> h(count * sizeof(*ptr));
            check(cudaMemcpy(h.data(), ptr, h.size(), cudaMemcpyDeviceToHost));
            assert(bits.write(h.data(), h.size()));
        };
        save(out, dim * n);
        save(packed, bytes * n);
        save(live, state * (t ? 1 : 4));
        if (t > 1) save(slots + state, state * (t - 1));
        if (t == 1) for (int j = 0; j < 18000; ++j) launch();
        float times[9];
        for (auto& us : times) {
            check(cudaEventRecord(begin));
            for (int i = 0; i < 512; ++i) launch();
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&us, begin, end));
            us *= 1000.f / 512;
        }
        std::sort(times, times + 9);
        std::printf("%d %.4f\n", t, times[4]);
    }
    check(cudaFree(raw));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}
