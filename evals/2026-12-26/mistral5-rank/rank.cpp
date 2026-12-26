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

using namespace halo::models::mistral5::kernels;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ofstream bits(argv[1], std::ios::binary);
    constexpr int k = 2048, pitch = 131072;
    std::vector<float> host(4 * pitch);
    std::mt19937 rng(8);
    std::uniform_real_distribution<float> dist(-2, 2);
    for (float& v : host) v = dist(rng);
    float* scores;
    int* ids;
    void* ws;
    cudaEvent_t begin, end;
    check(cudaMalloc(&scores, host.size() * sizeof(float)));
    check(cudaMemcpy(scores, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMalloc(&ids, 4 * k * sizeof(int)));
    check(cudaMalloc(&ws, indexer_topk_workspace_bytes()));
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    auto measure = [&](const char* label, int depth, auto launch) {
        float samples[7];
        for (float& us : samples) {
            check(cudaEventRecord(begin));
            for (int j = 0; j < 60; ++j) launch();
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&us, begin, end));
            us *= 1000.f / 60;
        }
        std::sort(samples, samples + 7);
        std::printf("%s/%d %.4f\n", label, depth, samples[3]);
    };
    for (int i = 0; i < 3000; ++i) indexer_topk(scores, 1, pitch, k, 1, k, ids, nullptr);
    check(cudaDeviceSynchronize());
    for (int rows : {1, 3, 4}) {
        for (int depth : {128, 512, 2048, 4096, 8192, 16384, 65536, pitch}) {
            const bool large = depth >= 16384;
            auto length = [=](int i) { return depth - (rows == 4 ? 17 : 1) * (rows - i - 1); };
#ifdef CANDIDATE
            TopkBatch batch{};
            for (int i = 0; i < rows; ++i) batch.row[i] = {scores + pitch * i, length(i)};
#endif
            auto launch = [&] {
                if (rows == 4) {
#ifdef CANDIDATE
                    indexer_topk_sessions(batch, rows, k, ids, large ? ws : nullptr, nullptr);
#else
                    for (int i = 0; i < rows; ++i) {
                        if (large && length(i) >= 16384)
                            indexer_topk_ws_host(scores + i * pitch, 1, pitch, length(i), 1, k, ids + i * k, ws, nullptr);
                        else
                            indexer_topk(scores + i * pitch, 1, pitch, length(i), 1, k, ids + i * k, nullptr);
                    }
#endif
                } else if (large) {
                    indexer_topk_ws_host(scores, rows, pitch, length(0), 1, k, ids, ws, nullptr);
                } else {
                    indexer_topk(scores, rows, pitch, length(0), 1, k, ids, nullptr);
                }
            };
            check(cudaMemset(ids, -1, 4 * k * sizeof(int)));
            launch();
            std::vector<int> out(rows * k);
            check(cudaMemcpy(out.data(), ids, out.size() * sizeof(int), cudaMemcpyDeviceToHost));
            for (int i = 0; i < rows; ++i) {
                const int n = std::min(k, length(i));
                for (int j = 0; j < n; ++j) assert(out[i*k+j] >= 0 && out[i*k+j] < length(i));
                assert(bits.write(reinterpret_cast<const char*>(out.data() + i * k), n * sizeof(int)));
            }
            measure(rows == 1 ? "one" : rows == 3 ? "verify" : "four", depth, launch);
        }
    }
    std::vector<uint8_t> data(132 * pitch);
    for (int i = 0; i < pitch; ++i) {
        auto* row = data.data() + 132 * i;
        for (int j = 0; j < 128; ++j) row[j] = (rng() % 127) | (rng() & 128);
        const float scale = 0.1f + std::abs(dist(rng));
        std::memcpy(row + 128, &scale, 4);
    }
    uint8_t* cache;
    check(cudaMalloc(&cache, data.size()));
    check(cudaMemcpy(cache, data.data(), data.size(), cudaMemcpyHostToDevice));
    auto* query = cache + data.size() - 528;
    for (int i = 0; i < 512; ++i) data[i] = (rng() % 127) | (rng() & 128);
    check(cudaMemcpy(query, data.data(), 512, cudaMemcpyHostToDevice));
    check(cudaMemcpy(scores + pitch, host.data(), 4 * sizeof(float), cudaMemcpyHostToDevice));
    for (int depth : {128, 4096, 32768, 65536}) {
        for (bool ring : {false, true}) {
            const int cell = 2 * (depth + 15) + depth - 4;
            check(cudaMemcpy(ids, &cell, 4, cudaMemcpyHostToDevice));
            auto launch = [&] {
                if (ring)
                    mtp_indexer_scores_fp8_ring_dyn(query, scores + pitch, cache, ids, 1, depth, depth + 15, scores,
                                                    ids + 1, nullptr);
                else
                    indexer_scores_fp8(query, scores + pitch, cache, depth, 4, 128, scores, nullptr);
            };
            check(cudaMemset(scores, 0xff, depth * sizeof(float)));
            launch();
            std::vector<float> out(depth);
            check(cudaMemcpy(out.data(), scores, depth * sizeof(float), cudaMemcpyDeviceToHost));
            assert(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }));
            assert(bits.write(reinterpret_cast<const char*>(out.data()), depth * sizeof(float)));
            measure(ring ? "ring" : "fp8", depth, launch);
        }
    }
    check(cudaFree(cache));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    check(cudaFree(ws));
    check(cudaFree(ids));
    check(cudaFree(scores));
}
