#include "halo/models/mistral5/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace k = halo::models::mistral5::kernels;
void ok(cudaError_t e) { assert(e == cudaSuccess); }

template<class T> T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    const size_t bytes = h.size() * sizeof(T);
    ok(cudaMalloc(&d, bytes));
    ok(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
    return d;
}

template<class F> void compare(const char* name, int width, size_t bytes, int n, F run) {
    cudaEvent_t start, end;
    ok(cudaEventCreate(&start));
    ok(cudaEventCreate(&end));
    std::vector<uint8_t> expected(bytes), actual(bytes);
    uint8_t* d = upload(expected);
    for (int arm = 0; arm < 2; ++arm) {
        ok(cudaMemset(d, 0x5a, bytes));
        run(arm, d);
        ok(cudaMemcpy(arm ? actual.data() : expected.data(), d, bytes, cudaMemcpyDeviceToHost));
    }
    assert(actual == expected && std::any_of(actual.begin(), actual.end(), [](uint8_t x) { return x != 0x5a; }));
    std::printf("%s %d", name, width);
    for (int arm : {0, 1, 1, 0, 0, 1, 1, 0}) {
        for (int i = 0; i < 4; ++i) run(arm, d);
        ok(cudaEventRecord(start));
        for (int i = 0; i < n; ++i) run(arm, d);
        ok(cudaEventRecord(end));
        ok(cudaEventSynchronize(end));
        float ms;
        ok(cudaEventElapsedTime(&ms, start, end));
        std::printf(" %.3f", 1000 * ms / n);
    }
    std::puts("");
    ok(cudaFree(d));
    ok(cudaEventDestroy(start));
    ok(cudaEventDestroy(end));
}

int main() {
    constexpr int sessions = 8, max = 500000, prefix = 5120, ring = 4096, row = 528, stride = 2048 * row;
    std::vector<uint8_t> keys((size_t) max * 132), query(sessions * 512);
    std::vector<float> weights(sessions * 4);
    for (int i = 0; i < max; ++i) {
        for (int j = 0; j < 128; ++j) keys[i * 132 + j] = ((j * 19 + i * 13) % 126) | ((i + j) & 1) * 128;
        const float scale = 0.01f + (i % 113) * 0.0005f;
        std::memcpy(keys.data() + i * 132 + 128, &scale, 4);
    }
    for (int i = 0; i < sessions * 512; ++i) query[i] = (i * 7) % 126;
    for (int i = 0; i < sessions * 4; ++i) weights[i] = (i - 7) * 0.013f;
    auto* q = upload(query);
    auto* w = upload(weights);
    k::Fp8ScoreBatch scores{};
    for (int i = 0; i < sessions; ++i) scores.row[i].cache = upload(keys);
    for (int depth : {512, 16384, 128000, 500000}) {
        for (int r = 0; r < sessions; ++r) scores.row[r].length = depth - 9 * r;
        compare("score", depth, sessions * depth * sizeof(float), depth < 20000 ? 100 : 16, [&](bool batch, uint8_t* d) {
            auto* out = reinterpret_cast<float*>(d);
            if (batch) k::indexer_scores_fp8_sessions(q, w, scores, sessions, out, depth, nullptr);
            else for (int i = 0; i < sessions; ++i)
                k::indexer_scores_fp8(q + i * 512, w + i * 4, scores.row[i].cache, scores.row[i].length, 4, 128,
                                      out + i * depth, nullptr);
        });
    }
    for (auto& r : scores.row) ok(cudaFree(const_cast<uint8_t*>(r.cache)));
    ok(cudaFree(q));
    ok(cudaFree(w));
    constexpr int cells = 32768, end = cells + prefix;
    uint8_t *host = nullptr, *alias = nullptr;
    ok(cudaHostAlloc(&host, (size_t) sessions * cells * row, cudaHostAllocMapped));
    ok(cudaHostGetDevicePointer(&alias, host, 0));
    std::vector<uint8_t> dev(sessions * (prefix + ring) * row);
    std::vector<int32_t> tags(sessions * ring), ids(sessions * 2048);
    for (int r = 0; r < sessions; ++r) {
        auto* h = host + (size_t) r * cells * row;
        for (int i = 0; i < cells * row; ++i) h[i] = (i * 3 + i / row + 13 * r) & 255;
        for (int i = end - ring; i < end; ++i) {
            const int slot = i & (ring - 1);
            tags[r * ring + slot] = i;
            std::memcpy(dev.data() + (r * (prefix + ring) + prefix + slot) * row, h + (i - prefix) * row, row);
        }
    }
    auto* gpu = upload(dev);
    auto* tag = upload(tags);
    for (int cold : {0, 25, 100}) {
        for (int i = 0; i < (int) ids.size(); ++i)
            ids[i] = i % 100 < cold ? prefix + (i * 13) % (cells - ring) : end - 1 - (i * 17) % ring;
        auto* idx = upload(ids);
        k::Fp8GatherBatch gather{};
        compare("gather", cold, sessions * stride, 40, [&](bool batch, uint8_t* d) {
            for (int r = 0; r < sessions; ++r) {
                auto& x = gather.row[r];
                x = {gpu + r * (prefix + ring) * row, alias + r * cells * row, tag + r * ring,
                     idx + r * 2048, d + r * stride, 2048};
                if (!batch) k::gather_kv_rows_fp8_split_batch_ring(x.dev, x.host, prefix, ring, x.tags, x.ids,
                                                                  x.count, 1, x.dst, stride, nullptr);
            }
            if (batch) k::gather_kv_fp8_sessions(gather, sessions, prefix, ring, nullptr);
        });
        ok(cudaFree(idx));
    }
    compare("recent", ring, end * row, 64, [&](bool batch, uint8_t* d) {
        if (batch) k::stage_kv_fp8_recent(gpu, alias, prefix, ring, tag, end - ring, end, d, nullptr);
        else ok(cudaMemcpyAsync(d + (end - ring) * row, alias + (cells - ring) * row, ring * row, cudaMemcpyDefault));
    });
    ok(cudaFree(gpu));
    ok(cudaFree(tag));
    ok(cudaFreeHost(host));
}
