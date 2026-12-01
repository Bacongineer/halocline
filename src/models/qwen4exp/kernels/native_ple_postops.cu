// src/models/qwen4exp/kernels/native_ple_postops.cu - see include/halo/models/qwen4exp/kernels/native_ple_postops.hpp.
// The kernels are built once per shape (native_ple_postops.cuh, the _fn and _a3b files); these pick the active one.
#include "halo/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "halo/models/qwen4exp/kernels/dims.hpp"

namespace halo::kernels {
namespace v_fn {
void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream);
void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream);
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream);
}  // namespace v_fn
namespace v_a3b {
void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream);
void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream);
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream);
}  // namespace v_a3b

void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (active_shape() == Qwen4Shape::A3B) v_a3b::native_ple_postops(projected_key, hidden, value, history, w, b, stream);
    else v_fn::native_ple_postops(projected_key, hidden, value, history, w, b, stream);
}

void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream) {
    if (active_shape() == Qwen4Shape::A3B) v_a3b::native_ple_window(a, w, stream);
    else v_fn::native_ple_window(a, w, stream);
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (active_shape() == Qwen4Shape::A3B) v_a3b::native_ple_postops_batch(key, hidden, value, history, w, query_norm, gated, gate, T, stream);
    else v_fn::native_ple_postops_batch(key, hidden, value, history, w, query_norm, gated, gate, T, stream);
}

}  // namespace halo::kernels
