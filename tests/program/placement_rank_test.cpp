// Compile the production ranking methods against CPU-only state, without CUDA resources.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace halo::kernels::cpu {
struct Layout {
    std::vector<uint64_t> bytes;
    uint64_t blob_bytes(int64_t layer) const { return bytes.at(static_cast<size_t>(layer)); }
};
Layout layout;
const Layout& expert_layout() { return layout; }
}  // namespace halo::kernels::cpu

namespace halo::models::qwen4exp::serve {
struct QfnRuntime {
    struct Geometry { int64_t n_layers = 4, n_expert = 2; } g;
    struct Drive { struct Dispatch { std::vector<float> usage; } d; } drive;
    struct Swap { float gain; int32_t layer, in, out, lout; };
    std::vector<int32_t> host_res, prof_rank;
    float once_bar = 0.5f;
    void rank_swaps(std::vector<Swap>& swaps, bool across);
    void rank_once(std::vector<Swap>& swaps, size_t room);
};
#include "rank_swaps.inc"
}  // namespace halo::models::qwen4exp::serve

using Runtime = halo::models::qwen4exp::serve::QfnRuntime;

bool valid(const Runtime& runtime, const std::vector<Runtime::Swap>& swaps, float floor) {
    std::set<std::pair<int32_t, int32_t>> incoming, outgoing;
    for (const auto& swap : swaps) {
        const size_t in = static_cast<size_t>(swap.layer * runtime.g.n_expert + swap.in);
        const size_t out = static_cast<size_t>(swap.lout * runtime.g.n_expert + swap.out);
        if (halo::kernels::cpu::layout.blob_bytes(swap.layer) !=
                halo::kernels::cpu::layout.blob_bytes(swap.lout) ||
            runtime.host_res[in] >= 0 || runtime.host_res[out] < 0 || swap.gain < floor ||
            !incoming.emplace(swap.layer, swap.in).second || !outgoing.emplace(swap.lout, swap.out).second) {
            std::printf("Invalid replacement: layer %d expert %d -> layer %d expert %d; "
                        "gain %.9g floor %.9g usage %.9g -> %.9g\n",
                        swap.layer, swap.in, swap.lout, swap.out, swap.gain, floor,
                        runtime.drive.d.usage[in], runtime.drive.d.usage[out]);
            return false;
        }
    }
    return true;
}

int main() {
    Runtime runtime;
    auto& layout = halo::kernels::cpu::layout;
    layout.bytes = {64, 128, 64, 128};
    runtime.host_res = {0, -1, 1, -1, 2, -1, 3, -1};
    runtime.prof_rank = {0, 1, 2, 3, 4, 5, 6, 7};
    runtime.drive.d.usage = {0.1f, 1.6f, 0.2f, 9.f, 8.f, 5.f, 6.f, 2.f};
    std::vector<Runtime::Swap> swaps;
    runtime.rank_swaps(swaps, true);
    if (!valid(runtime, swaps, 1.5f)) return 1;
    if (std::none_of(swaps.begin(), swaps.end(), [](const auto& swap) {
            return swap.layer == 2 && swap.lout == 0;
        })) {
        std::printf("Missed a profitable same-size cross-layer replacement\n");
        return 1;
    }

    runtime.drive.d.usage = {0.1f, 0.6f, 0.2f, 1.4f, 0.3f, 1.0f, 0.4f, 0.7f};
    swaps.clear();
    runtime.rank_once(swaps, 1);
    if (!valid(runtime, swaps, runtime.once_bar) || swaps.size() != 1 ||
        swaps[0].layer != 1 || swaps[0].lout != 1) {
        std::printf("The secondary budget must select the best compatible gain across groups\n");
        return 1;
    }
    const auto before = swaps;
    runtime.rank_once(swaps, 0);
    if (swaps.size() != before.size()) return 1;

    std::mt19937 random(719);
    for (int trial = 0; trial < 160; ++trial) {
        runtime.g.n_layers = 2 + random() % 12;
        runtime.g.n_expert = 2 + random() % 8;
        const size_t count = static_cast<size_t>(runtime.g.n_layers * runtime.g.n_expert);
        layout.bytes.resize(static_cast<size_t>(runtime.g.n_layers));
        for (auto& bytes : layout.bytes) bytes = uint64_t{64} << (random() % 3);
        runtime.host_res.resize(count);
        runtime.prof_rank.resize(count);
        runtime.drive.d.usage.resize(count);
        std::iota(runtime.prof_rank.begin(), runtime.prof_rank.end(), 0);
        std::shuffle(runtime.prof_rank.begin(), runtime.prof_rank.end(), random);
        for (size_t i = 0; i < count; ++i) {
            runtime.host_res[i] = random() % 2 ? static_cast<int32_t>(i) : -1;
            // Quarter-step usage keeps threshold arithmetic exact in these layout tests.
            runtime.drive.d.usage[i] = static_cast<float>(random() % 100) / 4.f;
        }
        swaps.clear();
        runtime.rank_swaps(swaps, true);
        if (!valid(runtime, swaps, 1.5f)) return 1;
        const auto first = swaps;
        runtime.rank_swaps(swaps, true);
        if (swaps.size() != first.size()) return 1;
        for (size_t i = 0; i < swaps.size(); ++i) {
            const auto& a = swaps[i];
            const auto& b = first[i];
            if (std::tie(a.gain, a.layer, a.in, a.out, a.lout) !=
                std::tie(b.gain, b.layer, b.in, b.out, b.lout)) return 1;
        }
        const size_t room = random() % 5;
        const size_t primary = swaps.size();
        runtime.rank_once(swaps, room);
        if (swaps.size() > primary + room || !valid(runtime, swaps, runtime.once_bar)) return 1;
        runtime.rank_swaps(swaps, false);
        if (!valid(runtime, swaps, 1.5f)) return 1;
        for (const auto& swap : swaps) if (swap.layer != swap.lout) return 1;
    }
    std::printf("placement_rank_test: mixed sizes, shared budget, zero room, determinism, 160 layouts passed\n");
    return 0;
}
