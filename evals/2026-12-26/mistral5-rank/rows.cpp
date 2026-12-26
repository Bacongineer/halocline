#include "halo/kernels/cpu/iq_avx512.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sched.h>
#include <vector>

namespace halo::kernels::control {
extern decltype(cpu::iq512_rows) iq512_rows;
extern decltype(cpu::quantize_q8_K_avx512) quantize_q8_K_avx512;
extern decltype(cpu::quantize_q8_K_activate_avx512) quantize_q8_K_activate_avx512;
}
namespace a = halo::kernels::control;
namespace b = halo::kernels::cpu;

template<class F> void sample(const char* name, int n, F call) {
    std::printf("%s", name);
    for (int pass = 0; pass < 12; ++pass) {
        const int arm = (pass ^ (pass >> 1)) & 1;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) call(arm, i);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        std::printf(" %.4f", us / n);
    }
    std::puts("");
}

int main(int argc, char** argv) {
    assert(argc == 3);
    cpu_set_t mask;
    assert(!sched_getaffinity(0, sizeof(mask), &mask) && CPU_COUNT(&mask) == 1);
    std::mt19937 rng(7919);
    std::normal_distribution<float> dist(0.f, 6.f);
    constexpr int n = 4096, count = 144, stride = 1818624, rb = 16 * 82;
    std::vector<float> input(n * 128);
    for (float& x : input) x = dist(rng);
    std::vector<uint8_t> ref(n * 128 / 256 * 292), got(ref.size());
    for (bool activate : {false, true}) {
        auto before = activate ? a::quantize_q8_K_activate_avx512 : a::quantize_q8_K_avx512;
        auto after = activate ? b::quantize_q8_K_activate_avx512 : b::quantize_q8_K_avx512;
        before(input.data(), ref.data(), input.size());
        after(input.data(), got.data(), input.size());
        assert(got == ref);
        sample(activate ? "activate/4096" : "quant/768", 8192, [&](int arm, int i) {
            (arm ? after : before)(input.data() + n * (i % 128), arm ? got.data() : ref.data(), activate ? n : 768);
        });
    }
    std::vector<uint8_t> weights(stride * count + 4096);
    std::ifstream pack(argv[1], std::ios::binary);
    pack.seekg(std::stoll(argv[2]));
    assert(pack.read(reinterpret_cast<char*>(weights.data()), stride * count));
    const void* inputs[8];
    float* outputs[2][8];
    std::vector<float> x(768 * 8), y(x.size());
    for (int j = 0; j < 8; ++j) {
        inputs[j] = got.data() + 292 * 16 * j;
        outputs[0][j] = x.data() + j * 768;
        outputs[1][j] = y.data() + j * 768;
    }
    for (int t = 1; t <= 8; ++t) {
        auto dot = [&](int arm, int i) {
            (arm ? b::iq512_rows : a::iq512_rows)(22, weights.data() + stride * i + 811008, rb, n, inputs, t,
                                                  outputs[arm], 0, 768);
        };
        for (int i = 0; i < count; ++i) {
            dot(0, i);
            dot(1, i);
            assert(std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }));
            assert(!std::memcmp(x.data(), y.data(), t * 768 * sizeof(float)));
        }
        if (t == 1 || t == 3 || t == 8) {
            char name[24];
            std::snprintf(name, sizeof name, "IQ2_S/%d", t);
            sample(name, count, dot);
        }
    }
}
