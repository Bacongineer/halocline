#include <nvml.h>

void nv(nvmlReturn_t rc) {
    if (rc != NVML_SUCCESS) {
        std::fprintf(stderr, "%s\n", nvmlErrorString(rc));
        std::exit(2);
    }
}

struct Snapshot {
    unsigned sm, mem;
    unsigned long long reasons;
    explicit Snapshot(nvmlDevice_t device) {
        nv(nvmlDeviceGetClockInfo(device, NVML_CLOCK_SM, &sm));
        nv(nvmlDeviceGetClockInfo(device, NVML_CLOCK_MEM, &mem));
        nv(nvmlDeviceGetCurrentClocksEventReasons(device, &reasons));
    }
};

template<class F> void measure(const char* label, size_t bytes, F launch) {
    nv(nvmlInit_v2());
    nvmlDevice_t device;
    nv(nvmlDeviceGetHandleByIndex_v2(0, &device));
    unsigned power = 0;
    nv(nvmlDeviceGetPowerManagementLimit(device, &power));
    if (power != 450000) std::exit(2);
    constexpr int reps = 128;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int batch = 0; batch < 64; ++batch) {
        for (int i = 0; i < reps; ++i) launch();
        check(cudaDeviceSynchronize());
    }
    for (int sample = 0; sample < 32; ++sample) {
        Snapshot a(device);
        check(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i) launch();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        Snapshot b(device);
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, end));
        if (!std::isfinite(ms) || ms <= 0) std::exit(1);
        const double us = ms * 1000.0 / reps;
        std::printf("%s %d %zu %.6f %.6f %u %u %llu %u %u %llu\n", label, sample, bytes, us,
                    bytes / (1000.0 * us), a.sm, a.mem, a.reasons, b.sm, b.mem, b.reasons);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    nv(nvmlShutdown());
}
