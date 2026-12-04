// tests/models/qwen4exp/kernels/native_router_topk_parity.cpp - the native router's second shape and its dispatcher.
//
//     build/native_router_topk_parity
//
// `native_router_top8` is the 256-expert, top-8 router a Qwen4-35B-A3B pack needs. It is checked the way
// `router_top10_parity` checks the other router: against a host implementation of the same specification (softmax,
// stable descending selection where the lower expert index wins a tie, renormalise over the picks, clamp 2**-14),
// independently of the kernel. `native_router_topk` must then reproduce the direct calls bit for bit, and must
// refuse a pair it has no compiled path for instead of guessing.
#include "halo/models/qwen4exp/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double RENORM_CLAMP = 6.103515625e-05;   // 2**-14

cudaStream_t g_stream = nullptr;   // the router requires an ordered stream; nullptr throws

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// The host reference: softmax over all experts, stable descending argsort, gather, clamp, renormalise.
void reference(const float* logits, int n_expert, int k, int32_t* ids, float* w) {
    double mx = logits[0];
    for (int e = 1; e < n_expert; ++e) mx = std::max(mx, (double) logits[e]);
    double sum = 0;
    std::vector<double> p((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        p[(size_t) e] = std::exp((double) logits[e] - mx);
        sum += p[(size_t) e];
    }
    for (int e = 0; e < n_expert; ++e) p[(size_t) e] /= sum;
    std::vector<int> idx((size_t) n_expert);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    double s = 0;
    for (int i = 0; i < k; ++i) {
        ids[i] = idx[(size_t) i];
        w[i] = (float) p[(size_t) idx[(size_t) i]];
        s += p[(size_t) idx[(size_t) i]];
    }
    s = std::max(s, RENORM_CLAMP);
    for (int i = 0; i < k; ++i) w[i] = (float) ((double) w[i] / s);
}

int run_case(const char* name, const std::vector<float>& logits, int n_tokens, int n_expert, int k, double tol) {
    std::vector<int32_t> h_ids((size_t) n_tokens * k), r_ids((size_t) n_tokens * k);
    std::vector<float> h_w((size_t) n_tokens * k), r_w((size_t) n_tokens * k);
    for (int t = 0; t < n_tokens; ++t)
        reference(&logits[(size_t) t * n_expert], n_expert, k, &r_ids[(size_t) t * k], &r_w[(size_t) t * k]);

    float* d_l = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    check(cudaMalloc(&d_l, logits.size() * sizeof(float)), "malloc logits");
    check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "malloc ids");
    check(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc w");
    check(cudaMemcpy(d_l, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");

    long long id_bad = 0, w_bad = 0;
    double worst = 0;
    for (int t = 0; t < n_tokens; ++t) {
        // one token per launch, the form the draft layer uses
        halo::kernels::native_router_topk(d_l + (size_t) t * n_expert, n_expert, k, d_ids + (size_t) t * k,
                                          d_w + (size_t) t * k, g_stream);
    }
    check(cudaStreamSynchronize(g_stream), "router");
    check(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "back ids");
    check(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "back w");
    for (size_t i = 0; i < h_ids.size(); ++i) {
        if (h_ids[i] != r_ids[i]) ++id_bad;
        const double rel = std::fabs((double) h_w[i] - (double) r_w[i]) /
                           (std::fabs((double) r_w[i]) > 1e-30 ? std::fabs((double) r_w[i]) : 1e-30);
        worst = std::max(worst, rel);
        if (!(rel <= tol)) ++w_bad;
    }
    std::printf("  %-26s ids %s (%lld bad)   weights worst rel %.3e (%lld over tol)\n", name,
                id_bad ? "*** WRONG ***" : "exact", id_bad, worst, w_bad);
    cudaFree(d_l);
    cudaFree(d_ids);
    cudaFree(d_w);
    return (int) (id_bad + w_bad);
}

// topk(n_expert, n_top) against the direct entry point, bit for bit, on fresh random logits.
int run_dispatch(int n_expert, int n_top) {
    std::mt19937 rng(20261203u + (unsigned) n_expert);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> logits((size_t) n_expert);
    std::vector<int32_t> a((size_t) n_top), b((size_t) n_top);
    std::vector<float> wa((size_t) n_top), wb((size_t) n_top);
    int32_t *d_a = nullptr, *d_b = nullptr;
    float *d_wa = nullptr, *d_wb = nullptr;
    float* d_l = nullptr;
    check(cudaMalloc(&d_l, logits.size() * sizeof(float)), "malloc logits");
    check(cudaMalloc(&d_a, a.size() * sizeof(int32_t)), "malloc ids");
    check(cudaMalloc(&d_b, b.size() * sizeof(int32_t)), "malloc ids");
    check(cudaMalloc(&d_wa, wa.size() * sizeof(float)), "malloc w");
    check(cudaMalloc(&d_wb, wb.size() * sizeof(float)), "malloc w");
    long bad = 0;
    for (int it = 0; it < 64; ++it) {
        for (auto& v : logits) v = gauss(rng);
        check(cudaMemcpy(d_l, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
        if (n_expert == 512) {
            halo::kernels::native_router_top10(d_l, d_a, d_wa, g_stream);
        } else {
            halo::kernels::native_router_top8(d_l, d_a, d_wa, g_stream);
        }
        halo::kernels::native_router_topk(d_l, n_expert, n_top, d_b, d_wb, g_stream);
        check(cudaStreamSynchronize(g_stream), "dispatch");
        check(cudaMemcpy(a.data(), d_a, a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "back ids");
        check(cudaMemcpy(b.data(), d_b, b.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "back ids");
        check(cudaMemcpy(wa.data(), d_wa, wa.size() * sizeof(float), cudaMemcpyDeviceToHost), "back w");
        check(cudaMemcpy(wb.data(), d_wb, wb.size() * sizeof(float), cudaMemcpyDeviceToHost), "back w");
        bad += std::memcmp(a.data(), b.data(), a.size() * sizeof(int32_t)) != 0;
        bad += std::memcmp(wa.data(), wb.data(), wa.size() * sizeof(float)) != 0;
    }
    std::printf("  %-26s topk(%d, %d) vs the direct call: %s (%ld differences over 64 tokens)\n", "dispatch",
                n_expert, n_top, bad ? "*** DIFFERS ***" : "identical", bad);
    cudaFree(d_l);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_wa);
    cudaFree(d_wb);
    return (int) bad;
}

// A pair with no compiled path must throw, not run some other kernel over the wrong number of logits.
int run_refusal(int n_expert, int n_top) {
    std::vector<float> logits((size_t) n_expert, 0.0f);
    std::vector<int32_t> ids((size_t) n_top, 0);
    std::vector<float> w((size_t) n_top, 0.0f);
    float* d_l = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    check(cudaMalloc(&d_l, logits.size() * sizeof(float)), "malloc logits");
    check(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)), "malloc ids");
    check(cudaMalloc(&d_w, w.size() * sizeof(float)), "malloc w");
    bool threw = false;
    try {
        halo::kernels::native_router_topk(d_l, n_expert, n_top, d_ids, d_w, g_stream);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(cudaStreamSynchronize(g_stream), "refusal");
    std::printf("  %-26s topk(%d, %d) throws: %s\n", "refusal", n_expert, n_top, threw ? "yes" : "*** NO ***");
    cudaFree(d_l);
    cudaFree(d_ids);
    cudaFree(d_w);
    return threw ? 0 : 1;
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("native_router_topk_parity: no CUDA device, skipped\n");
        return 77;
    }
    check(cudaStreamCreate(&g_stream), "stream");
    const int NE = 256;   // the A3B pack's n_expert
    const int K = 8;      // and its n_top
    const int NT = 64;
    std::mt19937 rng(20261203);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int bad = 0;

    std::printf("native_router_topk_parity: top-%d of %d experts against the host reference\n", K, NE);

    std::vector<float> a((size_t) NT * NE);
    for (auto& v : a) v = gauss(rng);
    bad += run_case("random normal", a, NT, NE, K, 1e-5);

    std::vector<float> b((size_t) NT * NE, 0.5f);
    bad += run_case("all equal (ties)", b, NT, NE, K, 1e-5);

    std::vector<float> c((size_t) NT * NE);
    for (int t = 0; t < NT; ++t)
        for (int e = 0; e < NE; ++e) c[(size_t) t * NE + e] = (e < 10) ? 2.0f : gauss(rng);
    bad += run_case("10-way exact tie", c, NT, NE, K, 1e-5);

    std::vector<float> d((size_t) NT * NE, 0.0f);
    for (int t = 0; t < NT; ++t) d[(size_t) t * NE + (t % NE)] = 20.0f;
    bad += run_case("dominant expert", d, NT, NE, K, 1e-5);

    // k/n = 8/256 = 0.03125, 512x the 2**-14 clamp: no input can make the renormalisation clamp trigger.
    const double min_possible = (double) K / (double) NE;
    std::printf("  %-26s top-%d sum >= k/n = %.5f, clamp is %.3e -> margin %.0fx  %s\n", "clamp reachability", K,
                min_possible, RENORM_CLAMP, min_possible / RENORM_CLAMP,
                min_possible > RENORM_CLAMP ? "(CLAMP IS UNREACHABLE, asserted)" : "*** REACHABLE ***");
    if (min_possible <= RENORM_CLAMP) {
        std::fprintf(stderr, "the clamp CAN trigger, so it needs a test\n");
        ++bad;
    }

    bad += run_dispatch(256, 8);
    bad += run_dispatch(512, 10);
    bad += run_refusal(256, 10);
    bad += run_refusal(512, 8);
    bad += run_refusal(128, 8);

    cudaStreamDestroy(g_stream);
    std::printf("\nnative_router_topk_parity: %d failures\n%s\n", bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
