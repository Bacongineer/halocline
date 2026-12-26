#include "models/mistral5/cpu_expert.hpp"
#include "halo/kernels/cpu/iq_avx512.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sched.h>
#include <string>
#include <vector>

using namespace halo::models::mistral5;
using Clock = std::chrono::steady_clock;
namespace cpu = halo::kernels::cpu;
constexpr size_t up = 1351680, stride = up + 1204224;

// Change the arm only between completed batches. Both paths use the same workers and addresses.
int arm;
extern "C" decltype(cpu::iq512_rows) control_rows, candidate_rows;
void cpu::iq512_rows(int type, const uint8_t* w, size_t rb, int n, const void* const* x, int nt,
                     float* const* out, int r0, int r1) {
    (arm ? candidate_rows : control_rows)(type, w, rb, n, x, nt, out, r0, r1);
}

struct Batch {
    int tile, delayed;
    std::string sizes;
    int first;
};

void affinity() {
    int n = 0;
    for (const auto& d : std::filesystem::directory_iterator("/proc/self/task")) {
        cpu_set_t mask;
        assert(!sched_getaffinity(std::stoi(d.path().filename().string()), sizeof(mask), &mask));
        assert(CPU_COUNT(&mask) == 12);
        for (int i : {2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15}) assert(CPU_ISSET(i, &mask));
        ++n;
    }
    assert(n == 12);
}

int main(int argc, char** argv) {
    assert(argc == 5);
    const int rounds = std::stoi(argv[3]), experts = std::stoi(argv[4]);
    assert(rounds > 0 && rounds % 2 == 0 && experts >= 32 && experts <= 512);
    std::vector<uint8_t> weights(experts * stride + 4096);
    std::ifstream pack(argv[1], std::ios::binary);
    pack.seekg(4357881856);
    assert(pack.read((char*) weights.data(), experts * stride));
    std::ifstream input(argv[2]);
    int lane, tile, delayed, pos = 0;
    std::string counts;
    std::array<std::vector<Batch>, 4> batches;
    while (input >> lane >> tile >> delayed >> counts) {
        assert(lane >= 0 && lane < 4 && (tile == 256 || tile == 512) && (delayed == 0 || delayed == 1));
        assert(counts.size() <= (size_t) experts && counts.find_first_not_of("12345678") == std::string::npos);
        int entries = 0;
        for (char c : counts) entries += c - '0';
        assert(entries <= 80);
        batches[lane].push_back({tile, delayed, counts, pos});
        pos = (pos + counts.size()) % experts;
    }
    CpuExpertPool pool(11, true);
    assert(pool.workers() == 11 && pool.active_workers() == 11 && pool.usable());
    AlignedFloatVector x(768 * 8), y(768 * 80), reference(y.size());
    for (int i = 0; i < 768 * 8; ++i) x[i] = std::sin(i * 0.013f) + std::cos(i * 0.17f);
    std::vector<uint8_t> xq(8 * kCpuNativeXqBytes), hq(80 * kCpuNativeHqBytes), hqref(hq.size());
    assert(cpu_native_quant_x(x.data(), 8, xq.data()));
    const CpuNativeFmt fmt{21, 18, 330, 1568, up, xq.data()};
    int32_t ids[80];
    for (int i = 0; i < 80; ++i) ids[i] = i % 8;
    std::vector<int> perm(experts);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(733);
    std::shuffle(perm.begin(), perm.end(), rng);
    auto run = [&](const Batch& b, int shift, bool check) {
        CpuGroup jobs[80];
        const int groups = b.sizes.size();
        int off = 0;
        for (int i = 0; i < groups; ++i) {
            const int n = b.sizes[i] - '0';
            const int which = perm[(b.first + i + shift) % experts];
            jobs[i] = {weights.data() + which * stride, ids + off, n, y.data() + off * 768, nullptr,
                       hq.data() + off * kCpuNativeHqBytes};
            off += n;
        }
        const CpuTiles shape = arm == 3 ? native_decode_tiles(21, 18, groups, b.tile == 512) : CpuTiles{b.tile, 64};
        const auto start = Clock::now();
        assert(pool.start_native({jobs, (size_t) groups}, shape, fmt));
        if (check) affinity();
        if (b.delayed) {
            while (Clock::now() - start < std::chrono::microseconds(6)) __builtin_ia32_pause();
        }
        pool.wait();
        return std::pair{std::chrono::duration<double, std::micro>(Clock::now() - start).count(), off};
    };
    for (int k = 0; k < 4; ++k) {
        const auto& suite = batches[k];
        assert(suite.size() == (k == 0 ? 96 : 192));
        for (const auto& batch : suite) {
            for (int a : {0, 1, 2, 3}) {
                arm = a;
                std::fill(y.begin(), y.end(), NAN);
                std::fill(hq.begin(), hq.end(), arm ? 0x55 : 0xaa);
                const int off = run(batch, 0, &batch == &suite.front()).second;
                if (!arm) {
                    reference = y;
                    hqref = hq;
                }
                assert(std::all_of(y.begin(), y.begin() + off * 768, [](float f) { return std::isfinite(f); }));
                assert(std::any_of(y.begin(), y.begin() + off * 768, [](float f) { return f != 0; }));
                assert(!std::memcmp(y.data(), reference.data(), off * 768 * sizeof(float)));
                assert(!std::memcmp(hq.data(), hqref.data(), off * kCpuNativeHqBytes));
            }
        }
        std::array<int, 4> order{0, 1, 2, 3};
        for (int pass = 0; pass < rounds; ++pass) {
            if (pass % 2 == 0) std::shuffle(order.begin(), order.end(), rng);
            else std::reverse(order.begin(), order.end());
            for (int a : order) {
                arm = a;
                for (int j = 0; j < 14; ++j) run(suite[j], pass * 59 + 105, false);
                std::vector<double> us;
                us.reserve(suite.size());
                for (const auto& batch : suite) us.push_back(run(batch, pass * 59, false).first);
                std::printf("%d %d %d", k, pass, arm);
                for (double t : us) std::printf(" %.3f", t);
                std::puts("");
            }
        }
        std::fflush(stdout);
    }
}
