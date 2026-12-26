#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include "halo/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <type_traits>
#include <vector>

namespace m = halo::models::mistral5::kernels;
namespace k = halo::kernels;

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class T> T* device(size_t n, const T* src = nullptr) {
    T* ptr;
    check(cudaMalloc(&ptr, n * sizeof(T)));
    if (src) check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

template<class F, class T>
void measure(const char* label, int rows, int width, F launch, T* output, size_t n, std::ofstream& bits) {
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    check(cudaMemset(output, 0xff, n * sizeof(T)));
    launch();
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), output, n * sizeof(T), cudaMemcpyDeviceToHost));
    if constexpr (std::is_same_v<T, float>) {
        assert(std::all_of(host.begin(), host.end(), [](float x) { return std::isfinite(x); }));
    } else {
        assert(std::all_of(host.begin(), host.end(), [width](int x) { return x >= 0 && x < width; }));
    }
    assert(bits.write((const char*) host.data(), n * sizeof(T)));
    float samples[7];
    for (float& us : samples) {
        check(cudaEventRecord(begin));
        for (int rep = 0; rep < 40; ++rep) launch();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&us, begin, end));
        us *= 1000.f / 40;
    }
    std::sort(samples, samples + 7);
    std::printf("%s/%d/%d %.3f\n", label, rows, width, samples[3]);
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}

int main(int argc, char** argv) {
    assert(argc == 4);
    std::ofstream bits(argv[3], std::ios::binary);
    constexpr int depth = 65536, heads = 16, dim = 256, top = 2048, max_rows = 8;
    constexpr int up = 1351680, stride = up + 1204224, experts = max_rows * 10;
    std::vector<uint8_t> blobs((size_t) experts * stride);
    std::ifstream pack(argv[1], std::ios::binary);
    pack.seekg(std::stoll(argv[2]));
    assert(pack.read((char*) blobs.data(), blobs.size()));
    auto* w = device(blobs.size(), blobs.data());
    std::mt19937 rng(918);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> x(max_rows * heads * dim);
    for (auto& v : x) v = dist(rng);
    auto* q = device(x.size(), x.data());
    std::vector<uint16_t> cache(depth * dim * 2);
    for (auto& v : cache) v = k::bf16_from_f32(dist(rng));
    auto* keys = device(cache.size(), cache.data());
    std::vector<int> indices(max_rows * top);
    for (auto& i : indices) i = rng() % depth;
    auto* ids = device(indices.size(), indices.data());
    auto* out = device<float>(max_rows * depth);
    auto* scratch = device<float>(max_rows * heads * top);
    auto* selected = device<int>(max_rows * top);
    auto* workspace = device<uint8_t>(m::indexer_topk_workspace_bytes());
    auto* xq = device<uint8_t>(max_rows * 24 * 36);
    auto* hq = device<uint8_t>(experts * 128 * 36);
    auto* h = device<float>(experts * 4096);
    k::quantize_q8_1_rows(q, max_rows, 768, xq, nullptr);
    for (int i = 0; i < 2000; ++i)
        m::indexer_scores_rows(q, q, 512, 4, 0.04419417f, keys, depth, 0, 3, 4, 128, out, depth, nullptr);
    check(cudaDeviceSynchronize());
    for (int rows : {1, 3, 4, 8}) {
        for (int n : {4096, depth}) {
            measure("index", rows, n, [&] {
                if (rows == 1) m::indexer_scores(q, q, 0.04419417f, keys, n, 4, 128, out, nullptr);
                else m::indexer_scores_rows(q, q, 512, 4, 0.04419417f, keys, n, 0, rows, 4, 128, out, n, nullptr);
            }, out, rows * n, bits);
            measure("topk", rows, n, [&] {
                m::indexer_topk_ws_host(out, rows, n, n, 0, top, selected, workspace, nullptr);
            }, selected, rows * top, bits);
        }
        for (int n : {128, 512, top}) {
            measure("attention", rows, n, [&] {
                m::sparse_attn(q, keys, keys + depth * dim, ids, n, rows, heads, dim, 0.0625f, out, nullptr, 0, scratch);
            }, out, rows * heads * dim, bits);
        }
        for (int repeats : {1, rows}) {
            const int tasks = rows * 10 / repeats, entries = rows * 10;
            std::vector<uint64_t> ptr(tasks);
            std::vector<int> start(tasks), count(tasks, repeats), tokens(entries);
            for (int t = 0; t < tasks; ++t) {
                ptr[t] = (uint64_t) (w + t * stride);
                start[t] = t * repeats;
                for (int j = 0; j < repeats; ++j) tokens[t * repeats + j] = (t + j) % rows;
            }
            auto* p = device(tasks, ptr.data());
            auto* st = device(tasks, start.data());
            auto* nt = device(tasks, count.data());
            auto* tok = device(entries, tokens.data());
            auto* num = device(1, &tasks);
            auto* ent = device(1, &entries);
            measure("W1", rows, tasks, [&] {
                assert(k::iq_native_single_w1_grouped_dev(21, 330, p, st, nt, tok, num, entries, xq, h, entries, nullptr));
            }, h, entries * 4096, bits);
            assert(k::iq_native_act_quant_grouped_dev(h, ent, entries, hq, nullptr));
            measure("W2", rows, tasks, [&] {
                assert(k::iq_native_single_w2_grouped_dev(18, 1568, up, p, st, nt, num, entries, hq, out, entries, nullptr));
            }, out, entries * 768, bits);
            check(cudaFree(p)); check(cudaFree(st)); check(cudaFree(nt)); check(cudaFree(tok));
            check(cudaFree(num)); check(cudaFree(ent));
            if (rows == 1) break;
        }
    }
    check(cudaFree(w)); check(cudaFree(q)); check(cudaFree(keys)); check(cudaFree(ids)); check(cudaFree(out));
    check(cudaFree(scratch)); check(cudaFree(xq)); check(cudaFree(hq)); check(cudaFree(h));
    check(cudaFree(selected)); check(cudaFree(workspace));
    bits.close();
    assert(bits.good());
}
