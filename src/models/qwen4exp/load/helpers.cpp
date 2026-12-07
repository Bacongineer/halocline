#include "halo/models/qwen4exp/shared_names.hpp"
#include "helpers.hpp"

namespace halo::models::qwen4exp::generate {

// A byte count in GiB with one decimal, rounded down (a safe limit must not round up past itself).
std::string gib_text(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f", std::floor((double) bytes / 1073741824.0 * 10.0) / 10.0);
    return buf;
}

// A start-ending failure: one `halo error:` line, which the server shows as the reason.  Returns the exit code.
int fatal_start_error(const std::string& text) {
    halo::log::error("halo", "%s", text.c_str());
    return 1;
}
// " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the error first)
std::string vram_free_note() {
    (void) cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

/// Calls `f` with the tensor name of every row of a pack index (the first field of each non-comment line).
bool for_each_index_name(const halo::core::FileRange& index, const std::function<void(const std::string&)>& f) {
    std::vector<uint8_t> raw;
    std::string err;
    if (!halo::core::read_range(index, raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        char name[256];
        if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%255s", name) != 1) continue;
        f(name);
    }
    return true;
}


int argmax(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = (int) i;
    return best;
}

// One line of sysfs, first line only, trailing newline dropped.  Leaves `out` empty when the file cannot be read.
static void read_sysfs_line(const char* path, char* out, size_t cap) {
    out[0] = 0;
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return;
    if (std::fgets(out, (int) cap, f) == nullptr) out[0] = 0;
    std::fclose(f);
    char* nl = std::strchr(out, '\n');
    if (nl != nullptr) *nl = 0;
}

// What the kernel reports about the device's PCIe function: the speed and width the link runs at now, and what the
// slot can carry.  `-1`/0 where sysfs has no answer; `text` is "16.0x16" for the log.
struct LinkReport {
    std::string text = "?";
    double running_gt = -1.0;
    double max_gt = -1.0;
    int running_width = 0;
    int max_width = 0;
};

static LinkReport read_link_report() {
    LinkReport r;
    char bus[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return r;
    }
    const std::string dir = halo::platform::pci_device_dir(bus);   // empty where the OS lists no such device
    if (dir.empty()) return r;
    const char* state[2] = {"current", "max"};
    for (int i = 0; i < 2; ++i) {
        char speed[32];
        char width[16];
        read_sysfs_line((dir + "/" + state[i] + "_link_speed").c_str(), speed, sizeof speed);
        read_sysfs_line((dir + "/" + state[i] + "_link_width").c_str(), width, sizeof width);
        (i == 0 ? r.running_gt : r.max_gt) = pcie_link_speed_gt(speed);
        (i == 0 ? r.running_width : r.max_width) = width[0] != 0 ? std::atoi(width) : 0;
    }
    if (r.running_gt > 0.0 && r.running_width > 0) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1fx%d", r.running_gt, r.running_width);
        r.text = buf;
    }
    return r;
}

// The effective host->device bandwidth of the PCIe link: copies from pinned host memory, as the expert arena's
// reads are.  The native default share (0.55) suits a x16 link; a x8 card in a x8 slot carries about half of that.
// Returns < 0 when the probe cannot run (then the caller keeps the default).
//
// A quiet link parks, and a parked link is not always a slow one.  This card's generation in nvidia-smi drops to 1
// within seconds of quiet and sysfs reads 2.5 GT/s there, yet a standalone copy of the burst shapes used here still
// reaches 26.8 GB/s on its first burst from that state, after 6 s and after 200 s of quiet alike
// (evals/2026-12-06/7950x3d-row/).  What is measured is this log's own spread: starts with one binary read 3.4, 5.7,
// 6.8 and 26.8 GB/s, and only the 26.8 ones got the default share.  Position in the load does not decide it - a
// probe at the start of the load and one at the end of the RAM tier read the same 6.8 GB/s, and the SM-driven staging
// kernel the PCIe share really uses (`fetch_blobs`, the one decode/verify/record_moe.cpp stages with) read 6.8 beside
// a copy-engine burst's 5.7 in the same launch.  What that leaves is the load around the copy: in the engine this
// probe runs while some 30 GiB of pinned RAM is being allocated and faulted, and that has not been reproduced
// outside it.  Either way a reading must not come from a link that has not been driven, so the probe drives the link
// to the speed the slot reports it can carry (sysfs `max_link_speed` and `max_link_width`) and times the bursts
// there.  In the engine's starts traffic does the training: a card quiet for three minutes retrained under the
// eleventh burst of 64 MiB, reading 3.4 GB/s up to it, 18.8 through it and 26.8 after, and sysfs reported the new
// speed one burst late - hence the bursts timed after the link first answers at its maximum.  A link already at its
// maximum stops the drive in three bursts.  A link that cannot reach the maximum sysfs names for it - a card wider
// than the slot it sits in - drives the whole bound instead, 2 GiB and under a second even at Gen1, and its best
// burst is still that slot's real figure - about half, which is the share the default says a x8 link gets.
//
// The fastest burst is the link's figure: a disturbance can only ever slow a copy, and the median would follow a
// disturbance that lasts through half the bursts.  64 MiB is the burst size the runtime's own link step times
// (`program/probe_rates.cpp`).
double probe_pcie_h2d_gbps(std::string* samples) {
    constexpr size_t kBytes = 64ull << 20;
    constexpr int kBursts = 32;        // the bound on driving a link that never reports its maximum
    constexpr int kTrained = 3;        // bursts timed after the link first answers at its maximum, for sysfs' lag
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (cudaMalloc(&d, kBytes) != cudaSuccess) {
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);   // warmup: context up, copy engine primed
    cudaDeviceSynchronize();
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    bool ok = cudaEventCreate(&a) == cudaSuccess && cudaEventCreate(&b) == cudaSuccess;
    int trained = 0;
    for (int bu = 0; bu < kBursts && ok; ++bu) {
        const LinkReport link = read_link_report();
        float ms = 0.0f;
        ok = cudaEventRecord(a) == cudaSuccess && cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) ==
                 cudaSuccess && cudaEventRecord(b) == cudaSuccess && cudaEventSynchronize(b) == cudaSuccess &&
             cudaEventElapsedTime(&ms, a, b) == cudaSuccess;
        const double s = ok && ms > 0.01f ? (double) kBytes / (ms * 1e-3) / 1e9 : -1.0;
        bw = std::max(bw, s);
        if (samples != nullptr) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s%.1f[%s]", bu == 0 ? "" : " ", s, link.text.c_str());
            *samples += buf;
        }
        if (!pcie_link_at_maximum(link.running_gt, link.running_width, link.max_gt, link.max_width)) {
            trained = 0;
            continue;
        }
        if (++trained >= kTrained) break;   // timed enough of the trained link
    }
    if (a != nullptr) cudaEventDestroy(a);
    if (b != nullptr) cudaEventDestroy(b);
    if (!ok) (void) cudaGetLastError();
    cudaFree(d);
    cudaFreeHost(h);
    return bw;
}

}  // namespace
