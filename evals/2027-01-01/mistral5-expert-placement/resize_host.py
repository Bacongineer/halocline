"""Run Mistral shrink and regrowth on the host. Inject failures at the unmap boundary."""
from pathlib import Path
import subprocess
import sys
import tempfile


if len(sys.argv) < 2 or sys.argv[2:] not in ([], ['--base']):
    raise SystemExit('Usage: resize_host.py CUDA_INCLUDE [--base]')
base = bool(sys.argv[2:])
ROOT = Path.cwd() if base else Path(__file__).resolve().parents[3]
MODEL = ROOT / 'src/models/mistral5/model.cpp'
source = MODEL.read_text()
start = source.index('bool Model::shrink_expert_cache(')
shrink = source[start:source.index('size_t Model::release_resident_homes()', start)]
start = source.index('bool Model::grow_expert_cache_to_free(')
grow = source[start:source.index('void Model::queue_proactive_swaps()', start)]

FIXTURE = r'''
#include "halo/core/expert_source.hpp"
#include "halo/core/vmm.hpp"
#include "halo/log.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>

// The two tail segments unmap in reverse order. A failed release still removes the mapping.
enum Fault { none, refuse_first, refuse_second, release_first };
Fault fault;
int calls;
size_t available = 1 << 24;
namespace halo::core::vmm {
bool supported() { return true; }
uint64_t granularity() { return 4096; }
uint8_t* reserve(uint64_t n) { return static_cast<uint8_t*>(std::malloc(n)); }
void release_range(uint8_t* p, uint64_t) { std::free(p); }
unsigned long long map(uint8_t*, uint64_t) { return 1; }
UnmapResult unmap(uint8_t*, uint64_t, unsigned long long) {
    ++calls;
    if ((calls == 1 && fault == refuse_first) || (calls == 2 && fault == refuse_second)) return {false, false};
    return {true, !(calls == 1 && fault == release_first)};
}
}
extern "C" {
cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = available; *t = 1 << 24; return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "fixture"; }
cudaError_t cudaMalloc(void**, size_t) { std::abort(); }
cudaError_t cudaFree(void*) { std::abort(); }
cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
}
namespace halo::core {
struct Homes {
    std::set<int> held;
    bool has_resident(int l, int e) const { return held.count(l * 2 + e); }
    void home_release(int l, int e) { held.erase(l * 2 + e); }
    int homes_bytes() const { return 0; }
    void homes_reclaim() {}
};
bool home_experts(Homes& h, const ExpertCache&, const std::vector<ExpertHomePlace>& places,
                  const std::function<uint64_t(int32_t)>&, size_t*, std::string&) {
    for (auto p : places) h.held.insert(p.slot);
    return true;
}
}
namespace core = halo::core;
constexpr int kExperts = 2;
struct Model {
    core::ExpertCache expert_cache;
    core::Homes expert_source;
    int planned_cache_layers = 2;
    std::vector<int> slot_expert{0, 1, 0, 1}, slot_layer{0, 0, 1, 1};
    std::vector<core::ExpertHomePlace> vram_evicted;
    uint64_t expert_blob_bytes(int) const { return 4096; }
    bool shrink_expert_cache(int64_t, std::string&);
    int sessions = 8;
    int64_t free_floor_bytes_ = 4096;
    size_t reserve_bytes(int) const { return 4096; }
    bool finish_pending_refills(std::string&) { return true; }
    bool refill_evicted_slots(std::string&) { std::abort(); }
    bool grow_expert_cache_to_free(std::string&, bool);
};
'''

CASES = r'''
int main() {
    int failures = 0;
    for (Fault f : {none, refuse_first, refuse_second, release_first}) {
        Model m;
        std::string err;
        auto& c = m.expert_cache;
        c.set_segment_bytes(4096);
        assert(c.open_layered_sized({2, 2}, {4096, 4096}, 2, err));
        for (int i = 0; i < 4; ++i) assert(c.admit(i / 2, i % 2) == i);
        if (f == release_first) m.expert_source.held.insert(1);
        fault = f;
        calls = 0;
        const bool ok = m.shrink_expert_cache(8192, err);
        assert(ok == (f == none) && ok == err.empty());
        const int lost = f == none ? 2 : f == refuse_first ? 0 : 1;
        assert(c.resident() == 4 - lost && c.slots() == 4 - lost);
        std::set<int> queued;
        for (auto p : m.vram_evicted) {
            assert(p.layer * 2 + p.expert == p.slot);
            assert(queued.insert(p.slot).second);
        }
        bool valid = true;
        for (int i = 0; i < 4; ++i) {
            const bool gone = (i == 3 && lost > 0) || (i == 1 && lost == 2);
            assert(c.slot_of(i / 2, i % 2) == (gone ? -1 : i));
            assert(m.expert_source.held.count(i) == (gone || (f == release_first && i == 1)));
            valid &= queued.count(i) == gone && m.slot_expert[i] == (gone ? -1 : i % 2) &&
                     m.slot_layer[i] == (gone ? -1 : i / 2);
        }
        std::cout << "case=" << f << " removed=" << lost << " queued=" << queued.size()
                  << (valid ? " PASS" : " FAIL: lost refill or stale reverse mapping") << '\n';
        if (!valid) ++failures;
    }
    Model m;
    auto& c = m.expert_cache;
    std::string err;
    fault = none;
    calls = 0;
    c.set_segment_bytes(4096);
    assert(c.open_layered_sized({2, 2}, {4096, 4096}, 2, err));
    for (int i = 0; i < 4; ++i) assert(c.admit(i / 2, i % 2) == i);
    assert(m.shrink_expert_cache(8192, err));
    for (int slots : {2, 3, 4}) {
        available = slots == 2 ? 4096 : 8192;
        assert(m.grow_expert_cache_to_free(err, true));
        assert(c.slots() == slots);
        if ((int) m.vram_evicted.size() != 4 - slots) {
            std::cerr << "FAIL: partial lazy regrowth missing refill queue for slots=" << slots
                      << " queued=" << m.vram_evicted.size() << '\n';
            return 1;
        }
        for (const auto& ev : m.vram_evicted) {
            if (ev.expert != -1 || c.slot_backed(ev.slot)) {
                std::cerr << "FAIL: lazy growth kept an obsolete expert refill\n";
                return 1;
            }
        }
        for (int i : {1, 3}) {
            if (m.slot_layer[i] != (c.slot_backed(i) ? i / 2 : -1)) {
                std::cerr << "FAIL: partial lazy regrowth lost layer ownership for slot " << i << '\n';
                return 1;
            }
            assert(c.slot_of(i / 2, i % 2) == -1 && m.slot_expert[i] == -1);
        }
    }
    assert(m.vram_evicted.empty());
    assert(m.shrink_expert_cache(8192, err));
    assert(m.slot_layer[1] == -1 && m.slot_layer[3] == -1);
    available = 12288;
    assert(m.grow_expert_cache_to_free(err, true));
    for (int i : {1, 3}) {
        assert(m.slot_layer[i] == i / 2);
        assert(c.place_global(i / 2, i, i % 2));
    }
    assert(c.resident() == c.slots() && c.slots() == 4);
    std::cout << "lazy growth: unchanged, partial, full and empty slot reuse PASS\n";
    return failures != 0;
}
'''

if base:
    # The two parents used the same slot fields and an extra argument for asynchronous refill.
    FIXTURE = FIXTURE.replace('struct Model {', 'struct Model {\n    using EvictedSlot = core::ExpertHomePlace;')
    FIXTURE = FIXTURE.replace('bool grow_expert_cache_to_free(std::string&, bool);',
                              'bool refill_evicted_slots_async(std::string&) { std::abort(); }\n'
                              '    bool grow_expert_cache_to_free(std::string&, bool, bool);')
    CASES = CASES.replace('m.grow_expert_cache_to_free(err, true)', 'm.grow_expert_cache_to_free(err, false, true)')

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / 'resize.cpp'
    src.write_text(FIXTURE + shrink + grow + CASES)
    exe = src.with_suffix('')
    subprocess.run(['c++', '-std=c++20', '-ffunction-sections', '-Wl,--gc-sections', '-I', ROOT / 'include',
                    '-isystem', sys.argv[1], ROOT / 'src/core/expert_cache.cpp', src, '-o', exe], check=True)
    sys.exit(subprocess.run([exe]).returncode)
