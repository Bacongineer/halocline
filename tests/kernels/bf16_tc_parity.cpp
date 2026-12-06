// tests/kernels/bf16_tc_parity.cpp - the --bf16-tc product (bf16_tc_mm) and the bf16_proj switch.
//
//   1. bf16_tc_mm against a double-precision host reference on the same BF16 weights and the activations rounded to
//      BF16 the way the kernel rounds them (nearest even): what is under test is the mma and the split-K sum, so the
//      tolerance is fp32 accumulation's;
//   2. a column's bits do not depend on the number of columns (1, 3 and 8 columns, every column compared);
//   3. bf16_proj: off, it is bf16_gemv_fp32_mmvf_multi bit for bit (the lossless default unchanged); on, it is
//      bf16_tc_mm bit for bit where the shape is supported and MMVF where it is not;
//   4. the option is lossy and the test can see it: on the fp32-activation reference, the tensor-core result's error
//      is above MMVF's.
//
//     build/bf16_tc_parity
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_gemv.hpp"
#include "halo/kernels/bf16_proj.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = halo::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "bf16_tc_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

float bf16_round(float v) { return k::f32_from_bf16(k::bf16_from_f32(v)); }

struct Case { int n_in, n_out; };

int run(const Case& c, std::mt19937& rng) {
    const int T = 8;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> w((size_t) c.n_out * c.n_in);
    std::vector<float> x((size_t) T * c.n_in);
    for (auto& v : w) v = k::bf16_from_f32(0.02f * nd(rng));
    for (auto& v : x) v = nd(rng);
    uint16_t* dw; float *dx, *y8, *y1, *y3, *ym, *yp;
    ck(cudaMalloc(&dw, w.size() * 2), "w");
    ck(cudaMalloc(&dx, x.size() * 4), "x");
    for (float** p : {&y8, &y1, &y3, &ym, &yp}) ck(cudaMalloc(p, (size_t) T * c.n_out * 4), "y");
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "w up");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x up");
    int bad = 0;
    const bool sup = k::bf16_tc_supported(c.n_in, c.n_out, T);
    std::vector<float> h8((size_t) T * c.n_out), h1(c.n_out), h3((size_t) 3 * c.n_out), hm((size_t) T * c.n_out),
        hp((size_t) T * c.n_out);
    if (sup) {
        if (!k::bf16_tc_mm(dw, dx, y8, c.n_in, c.n_out, T, nullptr) || !k::bf16_tc_mm(dw, dx, y1, c.n_in, c.n_out, 1, nullptr) ||
            !k::bf16_tc_mm(dw, dx, y3, c.n_in, c.n_out, 3, nullptr)) {
            std::printf("  %dx%d: bf16_tc_mm refused a supported shape\n", c.n_out, c.n_in);
            return 1;
        }
        ck(cudaDeviceSynchronize(), "tc");
        ck(cudaMemcpy(h8.data(), y8, h8.size() * 4, cudaMemcpyDeviceToHost), "y8");
        ck(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost), "y1");
        ck(cudaMemcpy(h3.data(), y3, h3.size() * 4, cudaMemcpyDeviceToHost), "y3");
        // 1. the host reference on BF16-rounded activations
        double worst = 0.0, worst_fp32 = 0.0, worst_mmvf = 0.0;
        k::bf16_gemv_fp32_mmvf_multi(dx, c.n_in, dw, ym, c.n_out, c.n_in, c.n_out, T, nullptr);
        ck(cudaMemcpy(hm.data(), ym, hm.size() * 4, cudaMemcpyDeviceToHost), "ym");
        for (int j = 0; j < T; ++j)
            for (int r = 0; r < c.n_out; ++r) {
                double ref = 0.0, ref32 = 0.0, mag = 0.0;
                for (int i = 0; i < c.n_in; ++i) {
                    const double wv = k::f32_from_bf16(w[(size_t) r * c.n_in + i]);
                    const float xv = x[(size_t) j * c.n_in + i];
                    ref += wv * bf16_round(xv);
                    ref32 += wv * xv;
                    mag += std::fabs(wv * xv);
                }
                const double got = h8[(size_t) j * c.n_out + r];
                worst = std::fmax(worst, std::fabs(got - ref) / (mag + 1e-30));
                worst_fp32 = std::fmax(worst_fp32, std::fabs(got - ref32) / (mag + 1e-30));
                worst_mmvf = std::fmax(worst_mmvf, std::fabs((double) hm[(size_t) j * c.n_out + r] - ref32) / (mag + 1e-30));
            }
        const bool ok1 = worst < 1e-5;
        // 4. lossy and visible: against fp32 activations the tensor-core error is above MMVF's
        const bool ok4 = worst_fp32 > worst_mmvf;
        // 2. column bits whatever the column count
        bool ok2 = std::memcmp(h1.data(), h8.data(), (size_t) c.n_out * 4) == 0 &&
                   std::memcmp(h3.data(), h8.data(), (size_t) 3 * c.n_out * 4) == 0;
        std::printf("  %5d x %5d: tc vs bf16-x reference %.2e (%s), column bits %s, vs fp32-x tc %.2e mmvf %.2e (%s)\n",
                    c.n_out, c.n_in, worst, ok1 ? "ok" : "BAD", ok2 ? "same" : "DIFFER", worst_fp32, worst_mmvf,
                    ok4 ? "lossy as expected" : "NOT VISIBLE");
        bad += !ok1 + !ok2 + !ok4;
    }
    // 3. the switch
    k::bf16_tc_set(false);
    k::bf16_proj(dw, dx, yp, c.n_in, c.n_out, T, nullptr);
    k::bf16_gemv_fp32_mmvf_multi(dx, c.n_in, dw, ym, c.n_out, c.n_in, c.n_out, T, nullptr);
    ck(cudaDeviceSynchronize(), "proj off");
    ck(cudaMemcpy(hp.data(), yp, hp.size() * 4, cudaMemcpyDeviceToHost), "yp");
    ck(cudaMemcpy(hm.data(), ym, hm.size() * 4, cudaMemcpyDeviceToHost), "ym");
    const bool off_ok = std::memcmp(hp.data(), hm.data(), hp.size() * 4) == 0;
    k::bf16_tc_set(true);
    k::bf16_proj(dw, dx, yp, c.n_in, c.n_out, T, nullptr);
    ck(cudaDeviceSynchronize(), "proj on");
    ck(cudaMemcpy(hp.data(), yp, hp.size() * 4, cudaMemcpyDeviceToHost), "yp on");
    const bool on_ok = std::memcmp(hp.data(), sup ? h8.data() : hm.data(), hp.size() * 4) == 0;
    k::bf16_tc_set(false);
    std::printf("  %5d x %5d: bf16_proj off = MMVF %s, on = %s %s\n", c.n_out, c.n_in, off_ok ? "yes" : "NO",
                sup ? "tensor cores" : "MMVF (unsupported shape)", on_ok ? "yes" : "NO");
    bad += !off_ok + !on_ok;
    for (void* p : {(void*) dw, (void*) dx, (void*) y8, (void*) y1, (void*) y3, (void*) ym, (void*) yp}) cudaFree(p);
    return bad;
}

}  // namespace

int main() {
    std::mt19937 rng(30);
    // the UD-Q8_K_XL A3B shapes (shared expert gate/up and down, the 2048-wide projections, a 4096-wide input) and
    // one the tensor-core kernel does not take (n_in 2080: not a multiple of 128)
    const Case cases[] = {{2048, 512}, {512, 2048}, {2048, 2048}, {4096, 2048}, {2048, 8192}, {2080, 512}};
    int bad = 0;
    for (const Case& c : cases) bad += run(c, rng);
    std::printf("bf16_tc_parity: %s\n", bad ? "FAIL" : "pass");
    return bad ? 1 : 0;
}
