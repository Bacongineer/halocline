// Compare compatible VNNI and selected dispatch with unchanged IQ4_NL arithmetic.
#include "halo/ggml/ggml.h"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/kernels/cpu/iq_avx2.hpp"
#include "halo/kernels/cpu/native_expert.hpp"
#include "halo/models/qwen4exp/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main() {
    namespace cpu = halo::kernels::cpu;
    if (!cpu::cpu_avx2_ok()) return 77;
    constexpr int H = cpu::H, FF = cpu::FF, NT = cpu::MAXT;
    cpu::NativeFmt format;
    std::string error;
    if (!cpu::native_fmt(GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, H, FF, format, error)) return 1;
    const bool evex = cpu::cpu_avx512_ok();
    std::mt19937 random(719);
    std::vector<uint8_t> weights(format.d_row * H);
    std::vector<std::vector<uint8_t>> acts(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
    std::vector<float> input(FF);
    int checked = 0;
    for (int mode = 0; mode < 5; ++mode) {
        for (uint8_t& value : weights) value = mode == 1 ? 255 : mode == 2 ? 0 : static_cast<uint8_t>(random());
        for (size_t off = 0; off < weights.size(); off += ggml_type_size(GGML_TYPE_IQ4_NL)) {
            const uint16_t scale = static_cast<uint16_t>(0x2800 + (random() & 255));
            std::memcpy(weights.data() + off, &scale, 2);
        }
        for (int t = 0; t < NT; ++t) {
            for (float& value : input) {
                value = mode == 3 ? ((random() & 1) ? 1.f : -1.f) :
                        static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 123.f;
            }
            cpu::native_quant_h(format, input.data(), acts[t].data());
            if (mode == 4) {
                // Quantizer underflow can write -128 only with a zero block scale.
                for (int block = 0; block < FF / 32; ++block) {
                    auto* bytes = acts[t].data() + block * ggml_type_size(GGML_TYPE_Q8_0);
                    bytes[0] = bytes[1] = 0;
                    std::memset(bytes + 2, 0x80, 32);
                }
            }
        }
        for (int nt = 1; nt <= NT; ++nt) {
            const void* act[NT];
            std::vector<std::vector<float>> reference(nt, std::vector<float>(H)), got(nt, std::vector<float>(H));
            float *a[NT], *b[NT];
            for (int t = 0; t < nt; ++t) {
                act[t] = acts[t].data();
                a[t] = reference[t].data();
                b[t] = got[t].data();
            }
            cpu::iq4nl256_down_rows_base(weights.data(), format.d_row, FF, act, nt, a, 0, H);
            for (int path = 0; path < (evex ? 2 : 1); ++path) {
                const auto fn = path ? cpu::iq4nl256_down_rows_evex : cpu::iq4nl256_down_rows;
                fn(weights.data(), format.d_row, FF, act, nt, b, 0, H);
                for (int t = 0; t < nt; ++t) {
                    if (!std::all_of(reference[t].begin(), reference[t].end(), [](float v) { return std::isfinite(v); }) ||
                        std::memcmp(a[t], b[t], H * sizeof(float))) return 1;
                    ++checked;
                    const void* one[] = {act[t]};
                    float* out[] = {b[t]};
                    fn(weights.data(), format.d_row, FF, one, 1, out, 0, H);
                    if (std::memcmp(a[t], b[t], H * sizeof(float))) return 1;
                    ++checked;
                }
                for (auto& values : got) std::fill(values.begin(), values.end(), std::nanf(""));
                for (int first = 0; first < H;) {
                    const int last = std::min(H, first + 1 + (first * 7 + nt) % 13);
                    fn(weights.data(), format.d_row, FF, act, nt, b, first, last);
                    first = last;
                }
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(a[t], b[t], H * sizeof(float))) return 1;
                    ++checked;
                }
            }
        }
    }
    std::printf("iq4nl_evex_test: %d exact comparisons, EVEX supported=%d\n", checked, evex);
    return 0;
}
