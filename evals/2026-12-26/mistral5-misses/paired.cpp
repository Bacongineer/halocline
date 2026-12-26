#include "halo/kernels/cpu/iq_avx512.hpp"

namespace cpu = halo::kernels::cpu;
extern "C" decltype(cpu::iq512_rows) original_rows, candidate_rows;

// The caller sets this before publishing a job and does not change it until pool.wait() returns.
static bool candidate;
void select_rows(bool use_candidate) { candidate = use_candidate; }

void cpu::iq512_rows(int type, const uint8_t* w, size_t rb, int n, const void* const* x, int nt, float* const* out,
                     int r0, int r1) {
    (candidate ? candidate_rows : original_rows)(type, w, rb, n, x, nt, out, r0, r1);
}
