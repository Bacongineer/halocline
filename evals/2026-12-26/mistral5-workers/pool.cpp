#include "models/mistral5/cpu_expert.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

using namespace halo::models::mistral5;
using Clock = std::chrono::steady_clock;

void check_threads() {
    int count = 0;
    for (const auto& dir : std::filesystem::directory_iterator("/proc/self/task")) {
        cpu_set_t mask;
        assert(sched_getaffinity(std::stoi(dir.path().filename().string()), sizeof(mask), &mask) == 0);
        assert(CPU_COUNT(&mask) == 12);
        for (int i : {2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15}) assert(CPU_ISSET(i, &mask));
        ++count;
    }
    assert(count == 12);
}

int main(int argc, char** argv) {
    assert(argc == 4);
    constexpr int up = 1351680, stride = up + 1204224, n = 128, latent = 768;
    std::vector<uint8_t> weights(n * stride + 4096);
    std::ifstream input(argv[1], std::ios::binary);
    input.seekg(std::stoll(argv[2]));
    assert(input.read(reinterpret_cast<char*>(weights.data()), n * stride));
    CpuExpertPool pool(11, true);
    assert(pool.usable() && pool.workers() == 11);
    std::ofstream bits(argv[3], std::ios::binary);
    std::vector<float> x(latent * 4), output(20 * latent);
    std::vector<uint8_t> xq(kCpuNativeXqBytes * 4), hq(kCpuNativeHqBytes * 20);
    for (int i = 0; i < latent * 4; ++i) x[i] = std::sin(i * 0.023f) + std::cos(i * 0.04f);
    assert(cpu_native_quant_x(x.data(), 4, xq.data()));
    const CpuNativeFmt fmt{21, 18, 3 * 110, 16 * 98, up, xq.data()};
    int32_t rows[20];
    for (int i = 0; i < 20; ++i) rows[i] = i % 4;
    for (int groups : {1, 3, 6, 8, 12, 16}) {
        const int step1 = groups < 8 ? 256 : 512;
#ifdef CANDIDATE
        const int step2 = 64;
#else
        const int step2 = groups < 8 ? 64 : 128;
#endif
        std::vector<CpuGroup> jobs;
        std::vector<double> us;
        for (int i = -30; i < 240; ++i) {
            jobs.clear();
            for (int g = 0; g < groups; ++g) {
                auto* wt = weights.data() + ((i + 30) * groups + g) % n * stride;
                auto* dst = hq.data() + g * kCpuNativeHqBytes;
                jobs.push_back({wt, rows + g, 1, output.data() + g * latent, nullptr, dst});
            }
            const auto start = Clock::now();
            assert(pool.start_native(jobs, {step1, step2}, fmt));
            if (i == -5) check_threads();
            pool.wait();
            if (i >= 0) us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
            if (i % 16 == 0) {
                assert(std::all_of(output.begin(), output.begin() + groups * latent, [](float a) { return std::isfinite(a); }));
                assert(bits.write(reinterpret_cast<const char*>(output.data()), groups * latent * sizeof(float)));
            }
        }
        std::sort(us.begin(), us.end());
        std::printf("%d %.3f %.3f %.3f\n", groups, us[120], us[228], us[237]);
    }
}
