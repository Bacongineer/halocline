#include <cupti.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace phases {
struct Span { uint64_t start, end; unsigned type; };
static std::vector<Span> spans, windows;
static std::mutex guard;
static size_t dropped;
static void check(CUptiResult s) {
    if (s == CUPTI_SUCCESS) return;
    const char* text = nullptr;
    cuptiGetResultString(s, &text);
    std::fprintf(stderr, "CUPTI error: %s\n", text);
    std::exit(8);
}
static uint64_t stamp() {
    uint64_t ns;
    check(cuptiGetTimestamp(&ns));
    return ns;
}
static void CUPTIAPI allocate(uint8_t** ptr, size_t* size, size_t* count) {
    *size = 8 << 20;
    *ptr = static_cast<uint8_t*>(std::calloc(1, *size));
    *count = 0;
    if (!*ptr) std::abort();
}
static void CUPTIAPI collect(CUcontext ctx, uint32_t stream, uint8_t* data, size_t, size_t length) {
    size_t lost = 0;
    check(cuptiActivityGetNumDroppedRecords(ctx, stream, &lost));
    std::lock_guard<std::mutex> lock(guard);
    dropped += lost;
    CUpti_Activity* record = nullptr;
    while (length) {
        auto rc = cuptiActivityGetNextRecord(data, length, &record);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(rc);
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            const auto& k = *reinterpret_cast<CUpti_ActivityKernel13*>(record);
            unsigned t = 2;
            if (std::strstr(k.name, "w1_kernel")) t = 0;
            if (std::strstr(k.name, "w2_kernel")) t = 1;
            if (std::strstr(k.name, "w1_group_kernel") || std::strstr(k.name, "w2_group_kernel")) t = 6;
            spans.push_back({k.start, k.end, t});
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const auto& m = *reinterpret_cast<CUpti_ActivityMemcpy7*>(record);
            const bool blob = m.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD && m.bytes == 3342336;
            spans.push_back({m.start, m.end, blob ? 3u : 4u});
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            const auto& m = *reinterpret_cast<CUpti_ActivityMemset5*>(record);
            spans.push_back({m.start, m.end, 5});
        }
    }
    std::free(data);
}
static void begin() {
    if (windows.empty()) {
        spans.reserve(2000000);
        check(cuptiActivityRegisterCallbacks(allocate, collect));
        for (auto kind : {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET})
            check(cuptiActivityEnable(kind));
    }
    windows.push_back({stamp(), 0, 0});
}
static void finish() {
    if (windows.empty()) return;
    check(cuptiActivityFlushAll(0));
    std::lock_guard<std::mutex> lock(guard);
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.start < b.start; });
    size_t i = 0, outside = 0;
    for (const auto& w : windows) {
        uint64_t ns[7]{}, last = w.start, busy = 0;
        unsigned calls[7]{};
        while (i < spans.size() && spans[i].start < w.end) {
            const auto& s = spans[i++];
            if (s.start < w.start || s.end > w.end || s.end < s.start) ++outside;
            ns[s.type] += s.end - s.start;
            ++calls[s.type];
            if (s.end > last) busy += s.end - std::max(last, s.start);
            last = std::max(s.end, last);
        }
        std::fprintf(stderr, "PHASE %llu %llu", (unsigned long long)(w.end - w.start), (unsigned long long)busy);
        for (int k = 0; k < 7; ++k) std::fprintf(stderr, " %u %llu", calls[k], (unsigned long long)ns[k]);
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "COVER %zu %zu %zu %zu %zu\n", windows.size(), spans.size(), dropped, outside, spans.size() - i);
}
}
