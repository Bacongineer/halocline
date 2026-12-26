#include "models/mistral5/cpu_expert.hpp"
#include "models/mistral5/expert_group.hpp"
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sched.h>

using namespace halo::models::mistral5;
using Clock = std::chrono::steady_clock;

void check_threads() {
    int n = 0;
    for (const auto& dir : std::filesystem::directory_iterator("/proc/self/task")) {
        cpu_set_t mask;
        assert(!sched_getaffinity(std::stoi(dir.path().filename().string()), sizeof(mask), &mask));
        assert(CPU_COUNT(&mask) == 12);
        for (int i : {2,3,4,5,6,7,10,11,12,13,14,15}) assert(CPU_ISSET(i, &mask));
        ++n;
    }
    assert(n == 12);
}

void rank(int count) {
    std::mt19937 rng(19);
    std::vector<AdaptCandidate> inputs, work;
    for (int i = 0; i < count; ++i) inputs.push_back({1.5f + (rng() % 400) * 0.02f, i / 512, i % 512});
    work.reserve(count);
    std::printf("rank %d", count);
    int ref = 0;
    for (int arm : {0,1,1,0,0,1,1,0}) {
        int sum = 0;
        const auto start = Clock::now();
        for (int it = 0; it < 4096; ++it) {
            work = inputs;
            work[it % count].usage += float(it % 7);
            if (arm) std::make_heap(work.begin(), work.end());
            else std::sort(work.begin(), work.end(), [](const auto& a, const auto& b) { return b < a; });
            for (int j = 0; j < 16; ++j) {
                const auto& c = arm ? work.front() : work[j];
                sum += c.layer * 512 + c.expert;
                if (arm) {
                    std::pop_heap(work.begin(), work.end());
                    work.pop_back();
                }
            }
        }
        const auto elapsed = Clock::now() - start;
        if (!ref) ref = sum;
        assert(ref == sum);
        std::printf(" %.3f", std::chrono::duration<double, std::micro>(elapsed).count() / 4096);
    }
    std::puts("");
}

int main(int argc, char** argv) {
    assert(argc == 2);
    for (int n : {32,128,512,2048}) rank(n);
    constexpr int up = 1351680, stride = up + 1204224, experts = 128, latent = 768;
    std::vector<uint8_t> weights(experts * stride + 4096);
    std::ifstream pack(argv[1], std::ios::binary);
    pack.seekg(4357881856);
    assert(pack.read(reinterpret_cast<char*>(weights.data()), experts * stride));
    CpuExpertPool pool(11, true);
    assert(pool.usable() && pool.workers() == 11);
    std::vector<float> input(8 * latent);
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(i * 0.023f) + std::cos(i * 0.04f);
    std::vector<uint8_t> xq(8 * kCpuNativeXqBytes), hq(80 * kCpuNativeHqBytes);
    assert(cpu_native_quant_x(input.data(), 8, xq.data()));
    const CpuNativeFmt fmt{21,18,330,1568,up,xq.data()};
    int32_t rows[80];
    for (int i = 0; i < 80; ++i) rows[i] = i % 8;
    AlignedFloatVector output(80 * latent), reference;
    for (int n : {8,12,16,24,32}) {
        std::printf("pool %d", n);
        std::vector<CpuGroup> jobs(n);
        for (int width : {256,512,512,256,256,512,512,256}) {
            std::vector<double> times;
            for (int rep = -12; rep < 96; ++rep) {
                int off = 0;
                for (int g = 0; g < n; ++g) {
                    const int size = g % 5 == 0 ? 2 : 1;
                    jobs[g] = {weights.data() + ((rep + 12) * n + g) % experts * stride, rows + off, size,
                               output.data() + off * latent, nullptr, hq.data() + off * kCpuNativeHqBytes};
                    off += size;
                }
                const auto start = Clock::now();
                assert(pool.start_native(jobs, {width,64}, fmt));
                if (rep == -1) check_threads();
                pool.wait();
                const auto elapsed = Clock::now() - start;
                if (rep == -1) {
                    if (reference.empty()) reference = output;
                    assert(!std::memcmp(output.data(), reference.data(), off * latent * sizeof(float)));
                    assert(std::all_of(output.begin(), output.begin() + off * latent, [](float a) { return std::isfinite(a); }));
                }
                if (rep >= 0) times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
            }
            std::sort(times.begin(), times.end());
            std::printf(" %.2f/%.2f", times[48], times[91]);
        }
        reference.clear();
        std::puts("");
    }
}
