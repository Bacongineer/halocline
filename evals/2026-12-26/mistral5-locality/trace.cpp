#include "models/mistral5/cpu_expert.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace halo::models::mistral5;
using Clock = std::chrono::steady_clock;

#define START "_ZN4halo6models8mistral513CpuExpertPool12start_nativeESt4spanIKNS1_8CpuGroupELm18446744073709551615EENS1_8CpuTilesERKNS1_12CpuNativeFmtE"
#define WAIT "_ZN4halo6models8mistral513CpuExpertPool4waitEv"
using Start = bool(CpuExpertPool*, std::span<const CpuGroup>, CpuTiles, const CpuNativeFmt&);
using Wait = void(CpuExpertPool*);
extern "C" Start real_start asm("__real_" START), trace_start asm("__wrap_" START);
extern "C" Wait real_wait asm("__real_" WAIT), trace_wait asm("__wrap_" WAIT);

struct Record {
    Clock::time_point start;
    int w1, w2, groups, rows, entries;
    int counts[80];
};
thread_local Record pending;

extern "C" bool trace_start(CpuExpertPool* pool, std::span<const CpuGroup> jobs, CpuTiles tiles, const CpuNativeFmt& fmt) {
    auto& r = pending;
    r.groups = 0;
    if (fmt.w1_type == 21 && fmt.w2_type == 18 && !jobs.empty() && jobs.size() <= 80) {
        r.w1 = tiles.w1;
        r.w2 = tiles.w2;
        r.rows = r.entries = 0;
        for (const auto& job : jobs) {
            r.entries += job.n;
            if (r.entries > 80) break;
            for (int j = 0; j < job.n; ++j) r.rows = std::max(r.rows, job.rows[j] + 1);
            r.counts[r.groups++] = job.n;
        }
        if (r.rows > 8 || r.entries > 80) r.groups = 0;
    }
    r.start = Clock::now();
    const bool ok = real_start(pool, jobs, tiles, fmt);
    if (!ok) r.groups = 0;
    return ok;
}

extern "C" void trace_wait(CpuExpertPool* pool) {
    const auto join = Clock::now();
    real_wait(pool);
    const auto done = Clock::now();
    auto& r = pending;
    if (!r.groups) return;
    char line[480];
    int n = std::snprintf(line, sizeof(line), "IQPAIR %d %d %d %d %.2f %.2f", r.w1, r.w2, r.rows, r.entries,
                          std::chrono::duration<double, std::micro>(join - r.start).count(),
                          std::chrono::duration<double, std::micro>(done - r.start).count());
    for (int i = 0; i < r.groups; ++i) n += std::snprintf(line + n, sizeof(line) - n, " %d", r.counts[i]);
    std::fprintf(stderr, "%s\n", line);
    r.groups = 0;
}
