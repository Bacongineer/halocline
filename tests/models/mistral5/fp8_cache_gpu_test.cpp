// tests/models/mistral5/fp8_cache_gpu_test.cpp - GPU parity of the --kv fp8 cache kernels against the CPU reference.
// Run on the card: mistral5_fp8_cache_gpu_test.
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace halo::models::mistral5;
using namespace halo::models::mistral5::fp8;
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
bool cuda_ok(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        ++failures;
        return false;
    }
    return true;
}
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("starting fp8 cache GPU parity test\n");
    // 1. 528-byte KV row, byte-for-byte against the CPU helper
    {
        std::vector<float> k(256), v(256);
        for (int i = 0; i < 256; ++i) {
            k[i] = std::sin((float) i * 0.37f) * 3.0f;
            v[i] = std::cos((float) i * 0.11f) * 0.004f;
        }
        std::vector<float> dk(256), dv(256);
        float *dk_d = nullptr, *dv_d = nullptr;
        uint8_t* cache_d = nullptr;
        check(cudaMalloc(&dk_d, 256 * 4) == cudaSuccess && cudaMalloc(&dv_d, 256 * 4) == cudaSuccess &&
              cudaMalloc(&cache_d, 4 * kKvRowBytes) == cudaSuccess, "allocate KV buffers");
        check(cudaMemcpy(dk_d, k.data(), 256 * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dv_d, v.data(), 256 * 4, cudaMemcpyHostToDevice) == cudaSuccess, "upload K/V");
        kernels::store_sparse_kv_fp8(cache_d, 3, dk_d, dv_d, nullptr);
        if (cuda_ok("store_sparse_kv_fp8")) {
            std::vector<uint8_t> row(kKvRowBytes);
            check(cudaMemcpy(row.data(), cache_d + 3 * kKvRowBytes, kKvRowBytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download KV row");
            std::vector<uint8_t> want(kKvRowBytes);
            quantize_kv_row(k.data(), v.data(), want.data());
            check(std::memcmp(row.data(), want.data(), kKvRowBytes) == 0,
                  "528-byte KV row matches CPU quantization byte for byte");
            dequantize_kv_row(row.data(), dk.data(), dv.data());
            float maxerr_k = 0.0f, maxerr_v = 0.0f;
            for (int i = 0; i < 256; ++i) {
                maxerr_k = std::fmax(maxerr_k, std::fabs(dk[i] - k[i]));
                maxerr_v = std::fmax(maxerr_v, std::fabs(dv[i] - v[i]));
            }
            // K values are ~3.0 with scale 2^-7 (E4M3 half-step 0.125 plus BF16 input rounding up to 0.0078);
            // V values are ~0.004 (half-step 0.000244 plus BF16 rounding). CPU measurement: 0.1303 and 0.000128.
            check(maxerr_k <= 0.15f && maxerr_v <= 0.0003f, "dequantized KV stays within one E4M3 half-step of the source");
        }
        cudaFree(dk_d); cudaFree(dv_d); cudaFree(cache_d);
    }
    // 2. 132-byte indexer K row (fused LayerNorm + BF16 rounding + FP8)
    {
        std::vector<float> raw(128);
        for (int i = 0; i < 128; ++i) raw[i] = (float) (i - 64) * 0.25f + 0.5f;
        std::vector<uint16_t> w(128, 0x3F80), b(128, 0x0000);
        for (int i = 0; i < 128; ++i) w[i] = (uint16_t) (0x3F80 + (i % 5));
        float *raw_d = nullptr;
        uint16_t *w_d = nullptr, *b_d = nullptr;
        uint8_t* cache_d = nullptr;
        check(cudaMalloc(&raw_d, 128 * 4) == cudaSuccess && cudaMalloc(&w_d, 128 * 2) == cudaSuccess &&
              cudaMalloc(&b_d, 128 * 2) == cudaSuccess && cudaMalloc(&cache_d, kIndexerRowBytes) == cudaSuccess,
              "allocate indexer buffers");
        check(cudaMemcpy(raw_d, raw.data(), 128 * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(w_d, w.data(), 128 * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(b_d, b.data(), 128 * 2, cudaMemcpyHostToDevice) == cudaSuccess, "upload indexer K inputs");
        kernels::store_indexer_k_norm_fp8(raw_d, w_d, b_d, 1e-6f, kIndexerAmaxFloor, cache_d, nullptr);
        if (cuda_ok("store_indexer_k_norm_fp8")) {
            std::vector<uint8_t> row(kIndexerRowBytes);
            check(cudaMemcpy(row.data(), cache_d, kIndexerRowBytes, cudaMemcpyDeviceToHost) == cudaSuccess, "download indexer row");
            std::vector<uint8_t> want(kIndexerRowBytes);
            quantize_indexer_norm_row(raw.data(), w.data(), b.data(), 1e-6f, want.data());
            // GPU float reductions vs CPU double mean/var may shift a code by one near a boundary; compare scale and
            // dequantized values within one E4M3 quantum.
            float rs, ws;
            std::memcpy(&rs, row.data() + 128, 4);
            std::memcpy(&ws, want.data() + 128, 4);
            check(rs == ws, "indexer row scale matches CPU helper");
            std::vector<float> a(128), bv(128);
            dequantize_indexer_row(row.data(), a.data());
            dequantize_indexer_row(want.data(), bv.data());
            float maxerr = 0.0f;
            for (int i = 0; i < 128; ++i) maxerr = std::fmax(maxerr, std::fabs(a[i] - bv[i]));
            check(maxerr <= rs * 1.1f, "indexer dequantized row within one quantum of CPU reference");
        }
        cudaFree(raw_d); cudaFree(w_d); cudaFree(b_d); cudaFree(cache_d);
    }
    // 3. FP8 indexer scores: q quantization + score kernel against a CPU reference
    {
        const int n = 5, heads = 4;
        std::vector<float> q(heads * 128), w(heads);
        for (int h = 0; h < heads; ++h) {
            w[h] = 0.25f + 0.1f * h;
            for (int d = 0; d < 128; ++d) q[h * 128 + d] = std::sin((float) (h * 31 + d) * 0.13f) * (1.0f + 0.2f * h);
        }
        std::vector<float> raw(128);
        std::vector<uint16_t> nw(128, 0x3F80), nb(128, 0);
        for (int i = 0; i < 128; ++i) raw[i] = std::cos((float) i * 0.07f) * 2.0f;
        std::vector<uint8_t> rows_host((size_t) n * kIndexerRowBytes, 0);
        for (int t = 0; t < n; ++t) {
            for (int d = 0; d < 128; ++d) raw[d] = std::cos((float) (t * 128 + d) * 0.07f) * 2.0f;
            quantize_indexer_norm_row(raw.data(), nw.data(), nb.data(), 1e-6f, rows_host.data() + (size_t) t * kIndexerRowBytes);
        }
        // CPU q quantization and weights_out
        std::vector<uint8_t> q_codes_cpu(heads * 128);
        std::vector<float> w_out_cpu(heads);
        for (int h = 0; h < heads; ++h) {
            float amax = 0.0f;
            for (int d = 0; d < 128; ++d) amax = std::fmax(amax, std::fabs(bf_round(q[h * 128 + d])));
            const Scale s = scale_from_amax(amax, kIndexerAmaxFloor);
            w_out_cpu[h] = bf_round(w[h]) * s.scale * 0.044194173824159216f;
            for (int d = 0; d < 128; ++d)
                q_codes_cpu[h * 128 + d] = e4m3_from_float(std::clamp(bf_round(q[h * 128 + d]) * s.quant_scale, -kFp8Max, kFp8Max));
        }
        float scores_cpu[5] = {0};
        for (int t = 0; t < n; ++t) {
            const uint8_t* row = rows_host.data() + (size_t) t * kIndexerRowBytes;
            float ks;
            std::memcpy(&ks, row + 128, 4);
            float total = 0.0f;
            for (int h = 0; h < heads; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d)
                    dot += e4m3_to_float(q_codes_cpu[h * 128 + d]) * e4m3_to_float(row[d]);
                total += std::fmax(dot * ks, 0.0f) * w_out_cpu[h];
            }
            scores_cpu[t] = total;
        }
        float *q_d = nullptr, *w_d = nullptr, *scores_d = nullptr;
        uint8_t *qc_d = nullptr, *qc_out_d = nullptr, *cache_d = nullptr;
        float* wo_d = nullptr;
        check(cudaMalloc(&q_d, heads * 128 * 4) == cudaSuccess && cudaMalloc(&w_d, heads * 4) == cudaSuccess &&
              cudaMalloc(&qc_d, heads * 128) == cudaSuccess && cudaMalloc(&wo_d, heads * 4) == cudaSuccess &&
              cudaMalloc(&qc_out_d, heads * 128) == cudaSuccess && cudaMalloc(&scores_d, n * 4) == cudaSuccess &&
              cudaMalloc(&cache_d, (size_t) n * kIndexerRowBytes) == cudaSuccess, "allocate indexer score buffers");
        check(cudaMemcpy(q_d, q.data(), heads * 128 * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(w_d, w.data(), heads * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload indexer score inputs");
        kernels::quantize_indexer_q_fp8(q_d, w_d, 1, heads, 0.044194173824159216f, kIndexerAmaxFloor, qc_d, wo_d, nullptr);
        kernels::indexer_scores_fp8(qc_d, wo_d, cache_d, n, heads, 128, scores_d, nullptr);
        if (cuda_ok("quantize_indexer_q_fp8/indexer_scores_fp8")) {
            std::vector<uint8_t> qc(heads * 128);
            std::vector<float> wo(heads), got(n);
            check(cudaMemcpy(qc.data(), qc_d, qc.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(wo.data(), wo_d, wo.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(got.data(), scores_d, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download indexer score outputs");
            check(qc == q_codes_cpu, "FP8 query codes match CPU helper");
            float wmax = 0.0f, smax = 0.0f;
            for (int h = 0; h < heads; ++h) wmax = std::fmax(wmax, std::fabs(wo[h] - w_out_cpu[h]));
            for (int t = 0; t < n; ++t) smax = std::fmax(smax, std::fabs(got[t] - scores_cpu[t]));
            check(wmax <= 1e-6f, "folded head weights match CPU helper");
            check(smax <= 1e-3f * (1.0f + std::fabs(scores_cpu[0])), "FP8 indexer scores match CPU reference");
        }
        cudaFree(q_d); cudaFree(w_d); cudaFree(qc_d); cudaFree(wo_d); cudaFree(qc_out_d);
        cudaFree(scores_d); cudaFree(cache_d);
    }
    // 4. FP8 sparse attention against a CPU reference
    {
        const int n = 4, idx_n = 3;
        const int idx_vals[idx_n] = {0, 2, 3};
        std::vector<uint8_t> rows_host((size_t) n * kKvRowBytes, 0);
        std::vector<float> k(256), v(256);
        for (int t = 0; t < n; ++t) {
            for (int d = 0; d < 256; ++d) {
                k[d] = std::sin((float) (t * 256 + d) * 0.05f);
                v[d] = std::cos((float) (t * 256 + d) * 0.03f) * 0.5f;
            }
            quantize_kv_row(k.data(), v.data(), rows_host.data() + (size_t) t * kKvRowBytes);
        }
        std::vector<float> q(16 * 256);
        for (int d = 0; d < 16 * 256; ++d) q[d] = std::sin((float) d * 0.021f);
        // CPU reference (same formula as the kernel)
        std::vector<float> out_cpu(16 * 256, 0.0f);
        for (int h = 0; h < 16; ++h) {
            float scores[idx_n], mx = -1e30f;
            for (int j = 0; j < idx_n; ++j) {
                const uint8_t* row = rows_host.data() + (size_t) idx_vals[j] * kKvRowBytes;
                float ks[4];
                std::memcpy(ks, row + 512, 16);
                float d0 = 0, d1 = 0;
                for (int d = 0; d < 128; ++d) {
                    d0 += bf_round(q[h * 256 + d]) * e4m3_to_float(row[d]);
                    d1 += bf_round(q[h * 256 + 128 + d]) * e4m3_to_float(row[128 + d]);
                }
                scores[j] = (d0 * ks[0] + d1 * ks[1]) * (1.0f / 16.0f);
                mx = std::fmax(mx, scores[j]);
            }
            float sum = 0;
            for (int j = 0; j < idx_n; ++j) sum += std::exp(scores[j] - mx);
            for (int d = 0; d < 256; ++d) {
                float acc = 0;
                for (int j = 0; j < idx_n; ++j) {
                    const uint8_t* row = rows_host.data() + (size_t) idx_vals[j] * kKvRowBytes;
                    float vs;
                    std::memcpy(&vs, row + 512 + 8 + (d >= 128 ? 4 : 0), 4);
                    acc += (std::exp(scores[j] - mx) / sum) * vs * e4m3_to_float(row[256 + d]);
                }
                out_cpu[h * 256 + d] = acc;
            }
        }
        float* q_d = nullptr; uint8_t* cache_d = nullptr; float* out_d = nullptr; int32_t* idx_d = nullptr;
        check(cudaMalloc(&q_d, q.size() * 4) == cudaSuccess && cudaMalloc(&cache_d, rows_host.size()) == cudaSuccess &&
              cudaMalloc(&out_d, out_cpu.size() * 4) == cudaSuccess && cudaMalloc(&idx_d, idx_n * 4) == cudaSuccess,
              "allocate attention buffers");
        check(cudaMemcpy(q_d, q.data(), q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(idx_d, idx_vals, idx_n * 4, cudaMemcpyHostToDevice) == cudaSuccess, "upload attention inputs");
        kernels::sparse_attn_fp8(q_d, cache_d, idx_d, idx_n, 16, 1.0f / 16.0f, out_d, nullptr);
        if (cuda_ok("sparse_attn_fp8")) {
            std::vector<float> got(out_cpu.size());
            check(cudaMemcpy(got.data(), out_d, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "download attention");
            float maxerr = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) maxerr = std::fmax(maxerr, std::fabs(got[i] - out_cpu[i]));
            check(maxerr <= 1e-5f, "FP8 sparse attention matches CPU reference");
        }
        cudaFree(q_d); cudaFree(cache_d); cudaFree(out_d); cudaFree(idx_d);
    }
    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("all fp8 GPU cache checks passed\n");
    return 0;
}
