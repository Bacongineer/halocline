// src/models/qwen4exp/kernels/mid_chain.cu - the mid chain's entry points (include/halo/models/qwen4exp/kernels/mid_chain.hpp).
//
// The kernel is mid_chain_ada.cu, compute capability 8.9: one persistent launch of the unfused sequence of a GDN layer's
// middle, bitwise.  Where it does not apply (not enabled, `--exp mid_ada=0`, or arguments it does not cover) the engine
// runs that unfused sequence instead.
#include "halo/models/qwen4exp/kernels/mid_chain.hpp"
#include "halo/log.hpp"

#include <cstdlib>

namespace halo::kernels {

// mid_chain_ada.cu
bool mid_ada_device();
void mid_ada_init();
bool mid_ada_supported(const MidChainArgs& a);
void mid_ada(const MidChainArgs& a, void* stream);

void mid_chain_init() {
    if (mid_ada_device()) mid_ada_init();
}

bool mid_chain_supported(const MidChainArgs& a) { return mid_ada_device() && mid_ada_supported(a); }

void mid_chain(const MidChainArgs& a, void* stream) {
    if (!mid_chain_supported(a)) {
        halo::log::error("halo", "mid_chain: unsupported arguments or device");
        std::exit(1);
    }
    mid_ada(a, stream);
}

}  // namespace halo::kernels
