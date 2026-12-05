// include/halo/kernels/pdl.hpp - programmatic dependent launch.
//
// A kernel started through launch_pdl inside a PdlScope may begin while the kernel before it on the stream is still
// finishing.  Every such kernel calls pdl_wait() on every path before it reads memory an earlier kernel writes and
// before it writes anything (only constant data such as weights may be read before it): pdl_wait() returns once the
// kernels before it on the stream have completed and their writes are visible, so the results are those of the plain
// launch.  Only the launch overlaps.
//
// Programmatic dependent launch needs compute capability 9.0, so on sm_89 launch_pdl is the plain <<<>>> launch and
// pdl_wait() / pdl_launch_dependents() compile to nothing: every kernel starts after the one before it has finished.
// The names stay as the points where an sm_89 overlap would go (roadmap: rename to launch / drop PdlScope).
#pragma once

namespace halo::kernels {

inline constexpr bool pdl_requested() { return true; }

/// The decode chain's kernels start their dependents early (pdl_launch_dependents) and stage their first weights
/// before pdl_wait, so each stage's weight reads begin during the previous stage's tail.
inline constexpr bool pdl2_requested() { return true; }
struct PdlState {
    bool on = false;
    int plain = 0;   // launches still to go the plain way
};
inline PdlState& pdl_state() {
    thread_local PdlState s;
    return s;
}
/// Launches this thread made with the attribute (the caller resets it).
inline long& pdl_count() {
    thread_local long n = 0;
    return n;
}

/// The launch_pdl calls of this thread while it lives may use the attribute; `first_plain`: the first one does not
/// (it follows something other than a kernel of this kind: a copy, a wait, another stream).
class PdlScope {
public:
    explicit PdlScope(bool on, bool first_plain = false) : prev_(pdl_state()) {
        pdl_state().on = on && pdl_requested();
        pdl_state().plain = first_plain ? 1 : 0;
    }
    ~PdlScope() { pdl_state() = prev_; }
    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;

private:
    PdlState prev_;
};

}  // namespace halo::kernels

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace halo::kernels {

__device__ __forceinline__ void pdl_wait() {
}

/// Lets the next kernel on the stream (launched as a programmatic dependent) start once every block of this grid has
/// called it or exited.  Scheduling only: the dependent still reads this grid's results after its pdl_wait().
__device__ __forceinline__ void pdl_launch_dependents() {
}

/// `kernel<<<grid, block, smem, stream>>>(args...)`.  The kernel calls pdl_wait() first (a no-op on sm_89).
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
    kernel<<<grid, block, smem, stream>>>(args...);
}

}  // namespace halo::kernels
#endif
