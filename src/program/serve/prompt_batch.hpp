#pragma once

#include "state.hpp"
#include "halo/protocol.hpp"

namespace halo::program::serve {

constexpr int kDecodeChunk = 512;
constexpr double kDecodeShare = 0.5;
constexpr double kMixedTargetMs = 75.0;

struct MixedPrefill {
    bool routed;
    int fixed_rows = 0;
    double rows_per_ms = 0;

    struct Plan { int rows; double decode_share; };

    Plan plan(int readers, bool starting) const {
        if (!routed) {
            const int rows = rows_per_ms > 0 ? (int) std::clamp(rows_per_ms * kMixedTargetMs, 256.0, 2048.0) : kDecodeChunk;
            return {rows, kDecodeShare};
        }
        // Amortize expert reads, but keep the first tokens of a new stream responsive.
        const int pressure = starting ? 0 : std::min(readers - 1, 2);
        const double share = 1.0 / (2 + pressure);
        if (fixed_rows) return {fixed_rows, pressure == 2 ? 0.125 : share};
        if (starting) return {kDecodeChunk, kDecodeShare};
        const double target_ms = 150.0 + 75.0 * pressure;
        const double rows = std::clamp(rows_per_ms * target_ms, 512.0, 1024.0);
        return {256 * (int) std::round(rows / 256), share};
    }
};

struct PromptBatch {
    std::vector<Runtime::PromptSlice> reads;
    Clock::time_point read_after{};

    template<class Engine>
    bool step(Engine& engine, MixedPrefill* mixed = nullptr) {
        Runtime& rt = engine;
        auto& slots = rt.bs;
        if (std::none_of(slots.begin(), slots.end(), [](const auto& sl) { return sl.read_at >= 0; })) return true;
        const auto start = Clock::now();
        const bool critical = halo::platform::ram_guard_level() == halo::platform::RamLevel::Critical;
        bool decoding = false, starting = false;
        // Keep the mapped workspace with its current lead even when a lower slot joins.
        const int first = reads.empty() ? 0 : reads.front().slot;
        reads.clear();
        for (int i = 0; i < (int) slots.size(); ++i) {
            const int b = (first + i) % (int) slots.size();
            auto& sl = slots[(size_t) b];
            if (!sl.active) continue;
            if (sl.decoding()) {
                decoding = true;
                starting |= sl.produced < 64;
            } else if (sl.stop || critical || rt.stdin_lost.load()) {
                engine.end_prompt(b);
                sl = Runtime::BSlot{};
                halo::protocol::emit("BDONE %d 0 %s 0 0 0\n", b, critical ? "ram" : "cancel");
            } else {
                int64_t end = sl.p;
                for (int64_t mark : {sl.read_root, sl.read_turn, sl.read_check})
                    if (mark > sl.read_at) end = std::min(end, mark);
                reads.push_back({b, (int) (end - sl.read_at)});
            }
        }
        if (reads.empty() || (decoding && start < read_after)) return true;
        int left = (int) reads.size();
        int budget = engine.prompt_batch_rows();
        double decode_share = kDecodeShare;
        if (decoding && mixed) {
            const auto plan = mixed->plan(left, starting);
            budget = std::min(budget, plan.rows);
            decode_share = plan.decode_share;
        }
        if (budget < left) { rt.err = "insufficient prompt rows for the active slots"; return false; }
        // Give unused rows to longer reads regardless of which slot owns the next checkpoint.
        const int lead = reads.front().slot;
        std::sort(reads.begin(), reads.end(), [](const auto& a, const auto& b) { return a.rows < b.rows; });
        int total = 0;
        for (auto& part : reads) {
            part.rows = std::min(part.rows, (budget - total) / left--);
            total += part.rows;
        }
        const auto owner = std::find_if(reads.begin(), reads.end(), [lead](const auto& p) { return p.slot == lead; });
        std::iter_swap(reads.begin(), owner);
        if (!engine.read_prompts(reads)) return false;
        const auto now = Clock::now();
        for (const auto& part : reads) {
            auto& sl = slots[(size_t) part.slot];
            sl.read_at += part.rows;
            const bool root = sl.read_at == sl.read_root, turn = sl.read_at == sl.read_turn;
            const bool periodic = sl.read_at == sl.read_check;
            if (root || turn || (periodic && sl.read_at < sl.p)) {
                ConvCheckpoint ck;
                ck.ids.assign(sl.ids.begin(), sl.ids.begin() + sl.read_at);
                ck.source = root ? ConvCheckpoint::kRoot : turn ? ConvCheckpoint::kTurnEnd : ConvCheckpoint::kPeriodic;
                if (!engine.save_prompt(part.slot, ck)) return false;
                rt.ckd_finish();
                rt.checks.swap(sl.checks);
                rt.keep_check(std::move(ck));
                rt.checks.swap(sl.checks);
            }
            if (periodic) sl.read_check += rt.o.prompt_cache_every;
            halo::protocol::emit("BR %d %lld %.1f\n", part.slot, (long long) sl.read_at,
                                 std::chrono::duration<double, std::milli>(now - sl.t0).count());
            if (sl.read_at == sl.p) {
                engine.end_prompt(part.slot);
                sl.read_at = -1;
                sl.t0 = Clock::now();
            }
        }
        if (reads.size() > 1) halo::log::info("halo batch", "prefill %zu slots, %d rows", reads.size(), total);
        const double ms = std::chrono::duration<double, std::milli>(now - start).count();
        if (decoding && mixed && !mixed->fixed_rows && ms > 0.5 && (!mixed->routed || total == budget))
            mixed->rows_per_ms = total / ms;
        read_after = now + std::chrono::duration_cast<Clock::duration>((now - start) * decode_share);
        halo::core::progress_beat();
        return true;
    }
};

}  // namespace halo::program::serve
