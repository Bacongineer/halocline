#include "halo/core/expert_cache.hpp"
#include "halo/model/adapter.hpp"
#include "halo/platform/system.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>

namespace halo::models::mistral5 {
std::unique_ptr<halo::model::ModelAdapter> make_adapter();
}

namespace {
int fail(const std::string& reason) {
    std::fprintf(stderr, "FAIL: %s\n", reason.c_str());
    return 1;
}

struct Profile {
    std::filesystem::path dir;
    std::string path;
    ~Profile() {
        std::filesystem::remove(path);
        std::filesystem::remove(dir);
    }
    std::string read() const {
        std::ifstream file(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(file), {}};
    }
};
}  // namespace

int main() {
    const char* pack = std::getenv("HALO_MISTRAL5_PACK");
    int devices = 0;
    if (!pack || !*pack || cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::puts("skip: no Mistral pack or GPU");
        return 77;
    }
    const auto dir = std::filesystem::temp_directory_path() / ("m5-resize-" + std::to_string(halo::platform::process_id()));
    if (!std::filesystem::create_directory(dir)) return fail("create the test directory");
    const Profile profile{dir, (dir / "order.prof").string()};
    std::string error;
    // Seed one placement. The router orders the rest without a resident host copy of the whole pack.
    if (!halo::core::write_expert_profile(profile.path, 28, 512, {{0, 1}}, error)) return fail(error);
    halo::model::LoadRequest load;
    load.paths = {pack};
    load.expert_profile = profile.path;
    load.expert_cache = 2048;
    load.adapt_swaps = 0;
    load.vram_elastic = true;
    load.vram_segment_mib = 64;
    load.max_context = 4096;
    load.kv = "fp8";
    const auto adapter = halo::models::mistral5::make_adapter();
    std::unique_ptr<halo::model::LoadedModel> model;
    std::unique_ptr<halo::model::ModelSession> session;
    if (auto r = adapter->load(load, model); !r.ok()) return fail(r.message);
    if (auto r = model->make_session(session); !r.ok()) return fail(r.message);
    if (auto r = session->prepare(); !r.ok()) return fail(r.message);

    // No traffic changes the heat. The saved order puts residents first, so it exposes lost placements.
    int64_t full = 0, small = 0, grown = 0;
    if (auto r = session->set_vram_reserve(0, full); !r.ok()) return fail(r.message);
    if (auto r = session->save_expert_profile(profile.path); !r.ok()) return fail(r.message);
    const std::string before = profile.read();
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return fail("read free VRAM");
    if (auto r = session->set_vram_reserve((free >> 20) + 512, small); !r.ok()) return fail(r.message);
    if (auto r = session->save_expert_profile(profile.path); !r.ok()) return fail(r.message);
    const std::string during = profile.read();
    if (small <= 0 || small >= full || before.empty() || during.size() != before.size() || during == before)
        return fail("shrink did not remove a resident expert");
    if (auto r = session->set_vram_reserve(0, grown); !r.ok()) return fail(r.message);
    if (auto r = session->save_expert_profile(profile.path); !r.ok()) return fail(r.message);
    std::printf("expert slots: %lld -> %lld -> %lld\n", (long long) full, (long long) small, (long long) grown);
    if (grown != full) return fail("VRAM capacity did not recover");
    if (profile.read() != before) return fail("regrowth lost the original expert placement");
    std::puts("PASS: elastic expert placement restored");
    return 0;
}
