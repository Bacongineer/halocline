// tests/models/qwen4exp/kernels/hc8_up_b16_parity.cpp - hc8_gr's read with a BF16 up matrix (hc8_keep_bf16, the
// UD-Q8_K_XL tiers) at the A3B widths (n_embd 2048, rank 256) and Flash-Next's (2560, 320): the read's mixed output
// against a CPU reference in double precision from the read's own lo and rs and the BF16 rows; the down outputs (lo,
// rs, inject) bitwise equal to the all-8-bit read, since only the up stage changes; T 1..8, and a token's values
// independent of T.
//
//     build/hc8_up_b16_parity
#include "halo/models/qwen4exp/kernels/fused_gr.hpp"
#include "halo/models/qwen4exp/kernels/hc_fused.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = halo::kernels;

namespace {
#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)
constexpr int HC = 4, TM = K::kFusedGrMaxT;

uint16_t bf16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
float fbf(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
template <typename V> V* upload(const std::vector<V>& h) {
    V* d;
    CK(cudaMalloc(&d, h.size() * sizeof(V) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return d;
}
template <typename V> std::vector<V> down(const V* d, size_t n) {
    std::vector<V> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(V), cudaMemcpyDeviceToHost));
    return h;
}

int run(int N, int LR, std::mt19937& rng) {
    const int D = N * HC;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    std::vector<float> wn(D), R((size_t) TM * D), bo((size_t) TM * N), ip((size_t) TM * HC);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : ip) x = nd(rng);
    uint16_t *d_wd = upload(wd), *d_wu = upload(wu), *d_wu8 = upload(wu), *d_wi = upload(wi);
    float *d_wn = upload(wn), *d_R0 = upload(R), *d_bo = upload(bo), *d_ip = upload(ip);
    K::hc8_prepare(d_wd, LR, D);
    K::hc8_prepare(d_wi, HC, D);
    K::hc8_prepare(d_wu8, D, LR);   // the all-8-bit reference read's up
    K::hc8_keep_bf16(d_wu);         // this one is read as BF16
    float *d_R, *d_lo, *d_rs, *d_inj, *d_mx;
    CK(cudaMalloc(&d_R, (size_t) TM * D * 4)); CK(cudaMalloc(&d_lo, (size_t) TM * LR * 4));
    CK(cudaMalloc(&d_rs, (size_t) TM * HC * 4)); CK(cudaMalloc(&d_inj, (size_t) TM * HC * 4));
    CK(cudaMalloc(&d_mx, (size_t) TM * N * 4));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    auto read = [&](int T, const uint16_t* up) {
        CK(cudaMemcpy(d_R, d_R0, (size_t) TM * D * 4, cudaMemcpyDeviceToDevice));
        K::FusedGrArgs fa[TM];
        for (int t = 0; t < T; ++t) {
            K::FusedGrArgs& a = fa[t];
            a.R = d_R + (size_t) t * D; a.R_out = d_R + (size_t) t * D; a.apply = true; a.bo_prev = d_bo + (size_t) t * N;
            a.inj_prev = d_ip + (size_t) t * HC; a.w_norm = d_wn; a.w_down = d_wd; a.w_up = up; a.w_inject = d_wi;
            a.lo = d_lo + (size_t) t * LR; a.rs = d_rs + (size_t) t * HC; a.inject_out = d_inj + (size_t) t * HC;
            a.mixed = d_mx + (size_t) t * N;
        }
        if (!K::hc8_gr_read_multi(fa, T, N, HC, s)) { std::printf("no 8-bit read\n"); std::exit(1); }
        CK(cudaStreamSynchronize(s));
    };
    int bad = 0;
    double worst = 0.0;
    std::vector<float> mx_t1;
    for (int T = 1; T <= TM; ++T) {
        read(T, d_wu8);
        const auto lo8 = down(d_lo, (size_t) T * LR), rs8 = down(d_rs, (size_t) T * HC), in8 = down(d_inj, (size_t) T * HC);
        read(T, d_wu);
        const auto lo = down(d_lo, (size_t) T * LR), rs = down(d_rs, (size_t) T * HC), in = down(d_inj, (size_t) T * HC);
        const auto mx = down(d_mx, (size_t) T * N), Rp = down(d_R, (size_t) T * D);
        if (std::memcmp(lo.data(), lo8.data(), lo.size() * 4) || std::memcmp(rs.data(), rs8.data(), rs.size() * 4) ||
            std::memcmp(in.data(), in8.data(), in.size() * 4)) {
            std::printf("N %d T %d: the down outputs differ from the all-8-bit read\n", N, T);
            ++bad;
        }
        if (T == 1) mx_t1.assign(mx.begin(), mx.begin() + N);
        else if (std::memcmp(mx.data(), mx_t1.data(), (size_t) N * 4)) { std::printf("N %d T %d: token 0 depends on T\n", N, T); ++bad; }
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < N; ++d) {
                double m = 0.0;
                for (int c = 0; c < HC; ++c) {
                    const size_t row = (size_t) c * N + d;
                    double u = 0.0;
                    for (int k = 0; k < LR; ++k) u += (double) fbf(wu[row * LR + k]) * lo[(size_t) t * LR + k];
                    const double xn = (double) Rp[(size_t) t * D + row] * wn[row] * rs[(size_t) t * HC + c];
                    m += xn / (1.0 + std::exp(-u));
                }
                m /= HC;
                const double g = mx[(size_t) t * N + d], err = std::fabs(g - m) / std::max(1e-3, std::fabs(m));
                worst = std::max(worst, err);
                if (!(err < 1e-4)) { if (bad < 10) std::printf("N %d T %d t %d d %d: %g vs %g\n", N, T, t, d, g, m); ++bad; }
            }
    }
    std::printf("n_embd %d rank %d: BF16 up vs the double reference, max rel err %.2e; down outputs bitwise; %s\n", N, LR,
                worst, bad ? "FAIL" : "ok");
    return bad;
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("hc8_up_b16_parity: no GPU\n"); return 77; }
    std::mt19937 rng(31);
    const int bad = run(2048, 256, rng) + run(2560, 320, rng);
    std::printf(bad == 0 ? "hc8_up_b16_parity: pass\n" : "hc8_up_b16_parity: %d failures\n", bad);
    return bad != 0;
}
