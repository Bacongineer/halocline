#include "halo/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace k = halo::kernels;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    assert(argc == 3);
    std::ifstream pack(argv[1], std::ios::binary);
    std::ofstream bits(argv[2], std::ios::binary);
    cudaStream_t stream;
    cudaEvent_t start, end;
    check(cudaStreamCreate(&stream));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    uint8_t *weights, *x;
    float* y;
    constexpr int limit = 152 << 20;
    check(cudaMalloc(&weights, limit));
    check(cudaMalloc(&y, 8 * 32768 * sizeof(float)));
    check(cudaMalloc(&x, 8 * 12288 / 32 * 36));
    std::vector<float> v(8 * 12288);
    for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(0.0123f * i) - std::cos(0.023f * i);
    std::string name;
    int width, count;
    bool warm = false;
    while (std::cin >> name >> width >> count) {
        assert(count > 0 && count <= 4 && width <= 12288);
        k::MmvqBatchDesc matrices[4];
        std::vector<uint8_t> host;
        int rows = 0;
        for (int i = 0; i < count; ++i) {
            int type, n;
            size_t off, bytes;
            assert(std::cin >> type >> n >> off >> bytes);
            assert(n > 0 && off && bytes == n * k::iq_row_bytes(type, width));
            const size_t pos = host.size();
            matrices[i] = {weights + pos, y + rows * 8, type, n};
            rows += n;
            host.resize(pos + bytes);
            pack.seekg(off);
            assert(pack.read((char*) host.data() + pos, bytes));
        }
        assert(rows <= 32768 && host.size() <= limit);
        const int copies = std::min<int>(limit / host.size(), 64);
        assert(copies * host.size() >= (96u << 20));
        for (int i = 0; i < copies; ++i)
            check(cudaMemcpy(weights + i * host.size(), host.data(), host.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(y, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        k::quantize_q8_1_rows(y, 8, width, x, stream);
        for (int t = 1; t <= 8; ++t) {
            auto run = [&](int copy) {
                auto* base = weights + copy * host.size();
                for (int i = 0, pos = 0; i < count; ++i) {
                    auto& m = matrices[i];
                    m.w = base + pos;
                    pos += m.n_out * k::iq_row_bytes(m.type, width);
                }
                assert(k::iq_mmvq_batch(x, width, t, matrices, count, stream));
            };
            run(0);
            check(cudaStreamSynchronize(stream));
            for (int i = 0; i < count; ++i) {
                std::vector<float> output(t * matrices[i].n_out);
                check(cudaMemcpy(output.data(), matrices[i].y, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
                assert(std::all_of(output.begin(), output.end(), [](float f) { return std::isfinite(f); }));
                assert(std::any_of(output.begin(), output.end(), [](float f) { return f != 0.f; }));
                assert(bits.write((const char*) output.data(), output.size() * sizeof(float)));
            }
            if (t > 4) continue;
            if (!warm) {
                for (int i = 0; i < 5000; ++i) run(i % copies);
                warm = true;
            }
            float times[7];
            const int calls = copies * 8;
            for (float& us : times) {
                check(cudaEventRecord(start, stream));
                for (int i = 0; i < calls; ++i) run(i % copies);
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&us, start, end));
                us *= 1000.f / calls;
            }
            std::sort(times, times + 7);
            std::printf("%s/%d %zu %.4f\n", name.c_str(), t, host.size(), times[3]);
        }
    }
    check(cudaFree(weights));
    check(cudaFree(y));
    check(cudaFree(x));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
    assert(warm);
}
