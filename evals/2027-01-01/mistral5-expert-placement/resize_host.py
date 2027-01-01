"""Run the Mistral shrink method and ExpertCache on the host. Inject failures at the unmap boundary."""
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / 'src/models/mistral5/model.cpp'
source = MODEL.read_text()
start = source.index('bool Model::shrink_expert_cache(')
shrink = source[start:source.index('size_t Model::release_resident_homes()', start)]

FIXTURE = r'''
#include "halo/core/expert_source.hpp"
#include "halo/core/vmm.hpp"
#include "halo/log.hpp"
#include <cuda_runtime.h>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>

// The two tail segments unmap in reverse order. A failed release still removes the mapping.
enum Fault { none, refuse_first, refuse_second, release_first };
Fault fault;
int calls;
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
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = *t = 1 << 24; return cudaSuccess; }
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
    return failures != 0;
}
'''

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / 'resize.cpp'
    src.write_text(FIXTURE + shrink + CASES)
    exe = src.with_suffix('')
    subprocess.run(['c++', '-std=c++20', '-ffunction-sections', '-Wl,--gc-sections', '-I', ROOT / 'include',
                    '-isystem', sys.argv[1], ROOT / 'src/core/expert_cache.cpp', src, '-o', exe], check=True)
    sys.exit(subprocess.run([exe]).returncode)
