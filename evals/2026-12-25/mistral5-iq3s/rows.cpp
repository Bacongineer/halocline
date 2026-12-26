#include "halo/kernels/cpu/iq_avx512.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <vector>

namespace halo::kernels::control {
extern decltype(cpu::iq512_rows) iq512_rows;
}
namespace cpu = halo::kernels::cpu;

int main(int argc, char** argv) {
    assert(argc == 3);
    cpu_set_t mask;
    assert(!sched_getaffinity(0, sizeof(mask), &mask) && CPU_COUNT(&mask) == 1 && CPU_ISSET(8, &mask));
    constexpr int experts = 144, latent = 768, hidden = 4096;
    constexpr size_t up = latent * hidden / 256 * 110, down = latent * hidden / 256 * 98;
    constexpr size_t stride = up + down;
    std::vector<uint8_t> weights(stride * experts + 4096);
    std::ifstream pack(argv[1], std::ios::binary);
    pack.seekg(std::stoll(argv[2]));
    assert(pack.read((char*) weights.data(), stride * experts));
    decltype(cpu::iq512_rows)* dot[] = {halo::kernels::control::iq512_rows, cpu::iq512_rows};
    for (int type : {21, 18}) {
        const int width = type == 21 ? latent : hidden, rows = type == 21 ? hidden : latent;
        const size_t rb = (type == 21 ? up : down) / rows;
        const auto* w = weights.data() + (type == 21 ? 0 : up);
        std::vector<float> x(width), ref(rows * 8), got(rows * 8);
        std::vector<uint8_t> q(8 * (width / 256) * 292);
        const void* act[8];
        float* out[2][8];
        for (int t = 0; t < 8; ++t) {
            for (int i = 0; i < width; ++i) x[i] = sinf(0.013f * (t + 7) * i) + cosf(0.57f * (t + 1) * (i + 1));
            auto* dst = q.data() + (width / 256) * 292 * t;
            act[t] = dst;
            if (type == 21) cpu::quantize_q8_K_avx512(x.data(), dst, width);
            else cpu::quantize_q8_K_activate_avx512(x.data(), dst, width);
            out[0][t] = ref.data() + rows * t;
            out[1][t] = got.data() + rows * t;
        }
        for (int nt = 1; nt <= 8; ++nt) {
            for (int e = 0; e < experts; ++e) {
                const auto* ptr = w + stride * e;
                dot[0](type, ptr, rb, width, act, nt, out[0], 0, rows);
                dot[1](type, ptr, rb, width, act, nt, out[1], 0, 257);
                dot[1](type, ptr, rb, width, act, nt, out[1], 257, rows);
                assert(std::all_of(ref.begin(), ref.begin() + nt * rows, [](float v) { return std::isfinite(v); }));
                assert(!std::memcmp(got.data(), ref.data(), nt * rows * sizeof(float)));
            }
            if (nt != 1 && nt != 3 && nt != 8) continue;
            std::printf("%d %d", type, nt);
            using Clock = std::chrono::steady_clock;
            for (int pass = 0; pass < 12; ++pass) {
                const int arm = (pass ^ (pass >> 1)) & 1;
                const auto start = Clock::now();
                for (int e = 0; e < experts; ++e)
                    dot[arm](type, w + e * stride, rb, width, act, nt, out[arm], 0, rows);
                const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                std::printf(" %.3f", us / experts);
            }
            std::puts("");
        }
    }
}
