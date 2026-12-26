#include "halo/kernels/cpu/iq_avx512.hpp"
#include "models/mistral5/cpu_expert.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sched.h>
#include <vector>

namespace cpu = halo::kernels::cpu;
using namespace halo::models::mistral5;
using Clock = std::chrono::steady_clock;
constexpr int latent = 768, hidden = 4096;

void select_rows(bool use_candidate);
constexpr int order[] = {0, 1, 1, 0, 0, 1, 1, 0};

struct Layer {
    int up, down, b1, b2;
    size_t offset;
};

void affinity(int n) {
    int threads = 0;
    for (const auto& d : std::filesystem::directory_iterator("/proc/self/task")) {
        cpu_set_t mask;
        assert(!sched_getaffinity(std::stoi(d.path().filename().string()), sizeof(mask), &mask));
        assert(CPU_COUNT(&mask) == n);
        if (n == 1) assert(CPU_ISSET(8, &mask));
        else for (int c : {2,3,4,5,6,7,10,11,12,13,14,15}) assert(CPU_ISSET(c, &mask));
        ++threads;
    }
    assert(threads == n);
}

int main(int argc, char** argv) {
    assert(argc == 6);
    const bool pooled = std::string(argv[2]) == "pool";
    const int experts = std::stoi(argv[3]), samples = std::stoi(argv[4]);
    assert(experts >= 32 && experts <= 512 && samples > 0);
    std::ifstream pack(argv[1], std::ios::binary);
    std::ofstream bits(argv[5], std::ios::binary);
    std::mt19937 rng(9813);
    std::normal_distribution<float> rand(0, 0.8f);
    AlignedFloatVector x(8 * hidden), y(80 * hidden);
    for (float& v : x) v = rand(rng);
    std::vector<uint8_t> xq(8 * kCpuNativeXqBytes), hq(80 * kCpuNativeHqBytes);
    for (int t = 0; t < 8; ++t)
        cpu::quantize_q8_K_activate_avx512(x.data() + t * hidden, hq.data() + t * kCpuNativeHqBytes, hidden);
    assert(cpu_native_quant_x(x.data(), 8, xq.data()));
    CpuExpertPool pool(11, pooled);
    assert(!pooled || (pool.usable() && pool.workers() == 11));
    AlignedFloatVector reference(y.size());
    std::vector<uint8_t> hidden_ref(hq.size());
    auto record = [&](int n, int arm, int entries) {
        assert(std::all_of(y.begin(), y.begin() + n, [](float f) { return std::isfinite(f); }));
        assert(std::any_of(y.begin(), y.begin() + n, [](float f) { return f != 0.f; }));
        const size_t bytes = (size_t) entries * kCpuNativeHqBytes;
        if (arm == 0) {
            std::copy_n(y.begin(), n, reference.begin());
            std::copy_n(hq.begin(), bytes, hidden_ref.begin());
        } else {
            assert(!std::memcmp(y.data(), reference.data(), n * sizeof(float)));
            assert(!std::memcmp(hq.data(), hidden_ref.data(), bytes));
            assert(bits.write((const char*) y.data(), n * sizeof(float)));
            if (bytes) assert(bits.write((const char*) hq.data(), bytes));
        }
    };
    Layer l;
    int cases = 0;
    while (std::scanf("%d %d %d %d %zu", &l.up, &l.down, &l.b1, &l.b2, &l.offset) == 5) {
        const size_t up = (size_t) l.b1 * 3 * hidden, stride = up + (size_t) l.b2 * 16 * latent;
        std::vector<uint8_t> weights(experts * stride + 4096);
        pack.seekg(l.offset);
        assert(pack.read((char*) weights.data(), experts * stride));
        if (!pooled) {
            affinity(1);
            for (bool first : {true, false}) {
                const int type = first ? l.up : l.down, in = first ? latent : hidden, rows = first ? hidden : latent;
                const auto* base = weights.data() + (first ? 0 : up);
                const size_t rb = (first ? up : stride-up) / rows;
                const void* src[8];
                float* dst[8];
                for (int i = 0; i < 8; ++i) {
                    src[i] = first ? xq.data() + i * kCpuNativeXqBytes : hq.data() + i * kCpuNativeHqBytes;
                    dst[i] = y.data() + i * rows;
                }
                for (int nt = 1; nt <= 8; ++nt) {
                    for (int e = 0; e < 5; ++e) {
                        auto* w = base + e * stride;
                        const int cut = 17 + 61 * e;
                        for (int arm : {0, 1}) {
                            select_rows(arm);
                            std::fill_n(y.begin(), rows * nt, NAN);
                            if (!arm) cpu::iq512_rows(type, w, rb, in, src, nt, dst, 0, rows);
                            else {
                                cpu::iq512_rows(type, w, rb, in, src, nt, dst, 0, cut);
                                cpu::iq512_rows(type, w, rb, in, src, nt, dst, cut, rows);
                            }
                            record(rows * nt, arm, 0);
                        }
                    }
                    if (nt > 3 && nt != 8) continue;
                    std::printf("row%d.%d.%d", type, in, nt);
                    for (int arm : order) {
                        select_rows(arm);
                        const auto start = Clock::now();
                        for (int e = 0; e < experts; ++e)
                            cpu::iq512_rows(type, base + e * stride, rb, in, src, nt, dst, 0, rows);
                        const auto dt = Clock::now() - start;
                        std::printf(" %.3f", std::chrono::duration<double, std::micro>(dt).count() / experts);
                    }
                    std::puts("");
                }
            }
        } else {
            const CpuNativeFmt fmt{l.up, l.down, (size_t) l.b1 * 3, (size_t) l.b2 * 16, up, xq.data()};
            int32_t rows[80];
            for (int i = 0; i < 80; ++i) rows[i] = i % 8;
            for (int groups : {1, 4, 8, 16, 24}) {
                for (int mixed : {0, 1}) {
                    if (mixed && groups < 4) continue;
                    std::vector<CpuGroup> jobs(groups);
                    const CpuTiles tiles{groups >= 8 ? 512 : 256, 64};
                    auto run = [&](int j) {
                        int off = 0;
                        for (int i = 0; i < groups; ++i) {
                            const int n = mixed && i % 4 == 1 ? 2 + (i % 3 == 0) : 1;
                            const auto* ptr = weights.data() + ((j + 12) * groups + i) % experts * stride;
                            jobs[i] = {ptr, rows + off, n, y.data() + off * latent, nullptr, hq.data() + off * kCpuNativeHqBytes};
                            off += n;
                        }
                        const auto start = Clock::now();
                        assert(pool.start_native(jobs, tiles, fmt));
                        if (j == -5) affinity(12);
                        pool.wait();
                        return std::pair{std::chrono::duration<double, std::micro>(Clock::now() - start).count(), off};
                    };
                    for (int j = 0; j < 8; ++j) {
                        for (int arm : {0, 1}) {
                            select_rows(arm);
                            std::fill(y.begin(), y.end(), NAN);
                            std::fill(hq.begin(), hq.end(), arm ? 0x5a : 0xa5);
                            const int n = run(j).second;
                            record(n * latent, arm, n);
                        }
                    }
                    std::printf("pool%d.%d.%d.%d", l.up, l.down, groups, mixed);
                    std::vector<double> times(samples);
                    for (int arm : order) {
                        select_rows(arm);
                        for (int j = -12; j < samples; ++j) {
                            const double us = run(j).first;
                            if (j >= 0) times[j] = us;
                        }
                        for (double v : times) std::printf(" %.3f", v);
                    }
                    std::puts("");
                }
            }
        }
        ++cases;
    }
    assert(cases > 0);
}
