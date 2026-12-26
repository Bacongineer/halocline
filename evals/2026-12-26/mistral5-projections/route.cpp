#include "halo/models/mistral5/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

namespace k = halo::models::mistral5::kernels;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> T* alloc(const std::vector<T>& v) {
    T* d;
    check(cudaMalloc(&d, v.size() * sizeof(T)));
    check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ofstream out(argv[1], std::ios::binary);
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::mt19937 rng(7869);
    std::uniform_real_distribution<float> dist(-6.f, 6.f);
    std::vector<float> x(512 * 2048), bias(512);
    for (float& v : x) v = dist(rng);
    for (float& v : bias) v = 0.2f * dist(rng);
    auto* dx = alloc(x);
    auto* db = alloc(bias);
    auto* ids = alloc(std::vector<int32_t>(2048 * 10));
    auto* y = alloc(std::vector<float>(2048 * 10));
    auto save = [&](auto* d, size_t n) {
        std::vector<char> h(n * sizeof(*d));
        check(cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost));
        assert(out.write(h.data(), h.size()));
    };
    auto time = [&](const char* name, int rows, int calls, auto op) {
        float samples[9];
        for (auto& us : samples) {
            check(cudaEventRecord(start, s));
            for (int i = 0; i < calls; ++i) op();
            check(cudaEventRecord(end, s));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&us, start, end));
            us *= 1000.f / calls;
        }
        std::sort(samples, samples + 9);
        std::printf("%s/%d %.4f\n", name, rows, samples[4]);
    };
    for (int i = 0; i < 60000; ++i) k::router_topk(dx, db, 16, 512, 10, ids, y, s);
    for (int t : {1, 2, 3, 4, 8, 2048}) {
        time("router", t, t > 8 ? 16 : 512, [&] { k::router_topk(dx, db, t, 512, 10, ids, y, s); });
        save(ids, t * 10);
        save(y, t * 10);
    }
    std::vector<uint16_t> w(3072 * 640);
    for (auto& v : w) v = uint16_t((rng() % 1024 + 0x3b00) | (rng() & 0x8000));
    auto* dw = alloc(w);
    auto* dst = alloc(std::vector<float>(640 * 8));
    for (int t = 1; t <= 8; ++t) {
        for (bool small : {true, false}) {
            k::BF16BatchDesc d[3];
            int off = 0, count = 0;
            for (int n : small ? std::vector<int>{24, 72} : std::vector<int>{256, 256, 128}) {
                d[count++] = {dw + off * 3072, dst + off * 8, n};
                off += n;
            }
            time(small ? "controls" : "kv", t, 384, [&] { assert(k::bf16_proj_batch(dx, 3072, t, d, count, s)); });
            for (int i = 0; i < count; ++i) save(d[i].y, d[i].n_out * t);
        }
    }
    check(cudaStreamDestroy(s));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
