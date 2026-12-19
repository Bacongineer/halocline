// tests/models/mistral5/mtp_history_rows_parity_test.cpp - the batched MTP history row kernels against the per-row
// kernels they replace and a double CPU reference (branches/halo-mistral/MTP-HISTORY.md, CONTRIBUTING item 1).
// Covers a single-row tile, an uneven last tile and a continuation, and checks that a row's value does not depend
// on its position in the tile. GPU only; exits 77 without a card.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace halo::models::mistral5::kernels;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA %s: %s\n", what, cudaGetErrorString(e));
        ++failures;
    }
}
double err_abs = 0.0, err_rel = 0.0;
void note(double got, double want) {
    const double a = std::fabs(got - want);
    const double r = a / (std::fabs(want) > 1e-3 ? std::fabs(want) : 1e-3);
    if (a > err_abs) err_abs = a;
    if (r > err_rel) err_rel = r;
}

constexpr int kH = 3072;
constexpr int kRows = 8;
constexpr float kEps = 1e-5f;

void rmsnorm_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kRows * kH);
    for (float& v : x) v = nd(rng);
    std::vector<uint16_t> w(kH);
    for (auto& v : w) v = halo::kernels::bf16_from_f32(nd(rng));
    float *dx = nullptr, *drows = nullptr, *dper = nullptr;
    uint16_t* dw = nullptr;
    ck(cudaMalloc(&dx, x.size() * 4), "malloc x");
    ck(cudaMalloc(&dw, w.size() * 2), "malloc w");
    ck(cudaMalloc(&drows, x.size() * 4), "malloc rows");
    ck(cudaMalloc(&dper, x.size() * 4), "malloc per");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "copy w");
    rmsnorm_rows(dx, dw, kH, kRows, kEps, drows, nullptr);
    for (int r = 0; r < kRows; ++r) rmsnorm_vec(dx + (size_t) r * kH, dw, kH, kEps, dper + (size_t) r * kH, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> rows(x.size()), per(x.size());
    ck(cudaMemcpy(rows.data(), drows, x.size() * 4, cudaMemcpyDeviceToHost), "rows out");
    ck(cudaMemcpy(per.data(), dper, x.size() * 4, cudaMemcpyDeviceToHost), "per out");
    bool bitwise = true;
    for (size_t i = 0; i < rows.size(); ++i) bitwise = bitwise && same_bits(rows[i], per[i]);
    check(bitwise, "rmsnorm_rows is bitwise the per-row rmsnorm_vec");
    for (int r = 0; r < kRows; ++r) {
        double ssq = 0.0;
        for (int i = 0; i < kH; ++i) ssq += (double) x[(size_t) r * kH + i] * (double) x[(size_t) r * kH + i];
        const double inv = 1.0 / std::sqrt(ssq / (double) kH + (double) kEps);
        for (int i = 0; i < kH; ++i)
            note((double) rows[(size_t) r * kH + i],
                 (double) x[(size_t) r * kH + i] * inv * (double) halo::kernels::f32_from_bf16(w[(size_t) i]));
    }
    // Position in the tile: row 3 alone gives the same bits as row 3 of the eight-row tile.
    rmsnorm_rows(dx + (size_t) 3 * kH, dw, kH, 1, kEps, drows, nullptr);
    ck(cudaDeviceSynchronize(), "sync 1");
    std::vector<float> one(kH);
    ck(cudaMemcpy(one.data(), drows, one.size() * 4, cudaMemcpyDeviceToHost), "one out");
    bool same = true;
    for (int i = 0; i < kH; ++i) same = same && same_bits(one[(size_t) i], rows[(size_t) 3 * kH + i]);
    check(same, "rmsnorm_rows: a row alone matches the same row in a tile");
    cudaFree(dx); cudaFree(dw); cudaFree(drows); cudaFree(dper);
}

void layernorm_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int n = 128;
    std::vector<float> x((size_t) kRows * n);
    for (float& v : x) v = nd(rng);
    std::vector<uint16_t> w(n), b(n);
    for (auto& v : w) v = halo::kernels::bf16_from_f32(nd(rng));
    for (auto& v : b) v = halo::kernels::bf16_from_f32(nd(rng));
    float *dx = nullptr, *drows = nullptr, *dper = nullptr;
    uint16_t *dw = nullptr, *db = nullptr;
    ck(cudaMalloc(&dx, x.size() * 4), "ln x");
    ck(cudaMalloc(&dw, w.size() * 2), "ln w");
    ck(cudaMalloc(&db, b.size() * 2), "ln b");
    ck(cudaMalloc(&drows, x.size() * 4), "ln rows");
    ck(cudaMalloc(&dper, x.size() * 4), "ln per");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "ln copy x");
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "ln copy w");
    ck(cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "ln copy b");
    layernorm_rows(dx, dw, db, n, kRows, kEps, drows, nullptr);
    for (int r = 0; r < kRows; ++r) layernorm_vec(dx + (size_t) r * n, dw, db, n, kEps, dper + (size_t) r * n, nullptr);
    ck(cudaDeviceSynchronize(), "ln sync");
    std::vector<float> rows(x.size()), per(x.size());
    ck(cudaMemcpy(rows.data(), drows, x.size() * 4, cudaMemcpyDeviceToHost), "ln rows out");
    ck(cudaMemcpy(per.data(), dper, x.size() * 4, cudaMemcpyDeviceToHost), "ln per out");
    bool bitwise = true;
    for (size_t i = 0; i < rows.size(); ++i) bitwise = bitwise && same_bits(rows[i], per[i]);
    check(bitwise, "layernorm_rows is bitwise the per-row layernorm_vec");
    for (int r = 0; r < kRows; ++r) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += (double) x[(size_t) r * n + i];
        mean /= (double) n;
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = (double) x[(size_t) r * n + i] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / (double) n + (double) kEps);
        for (int i = 0; i < n; ++i)
            note((double) rows[(size_t) r * n + i],
                 ((double) x[(size_t) r * n + i] - mean) * inv * (double) halo::kernels::f32_from_bf16(w[(size_t) i]) +
                     (double) halo::kernels::f32_from_bf16(b[(size_t) i]));
    }
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(drows); cudaFree(dper);
}

void embed_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int vocab = 16;
    std::vector<uint16_t> table((size_t) vocab * kH), w_e(kH), w_h(kH);
    for (auto& v : table) v = halo::kernels::bf16_from_f32(nd(rng));
    for (auto& v : w_e) v = halo::kernels::bf16_from_f32(nd(rng));
    for (auto& v : w_h) v = halo::kernels::bf16_from_f32(nd(rng));
    std::vector<int32_t> tok(kRows);
    for (auto& t : tok) t = (int32_t) (rng() % vocab);
    std::vector<float> hid((size_t) kRows * kH);
    for (float& v : hid) v = nd(rng);
    uint16_t *dtable = nullptr, *dwe = nullptr, *dwh = nullptr;
    int32_t* dtok = nullptr;
    float *dhid = nullptr, *dcat = nullptr, *dper = nullptr, *dtmp = nullptr;
    ck(cudaMalloc(&dtable, table.size() * 2), "e table");
    ck(cudaMalloc(&dwe, w_e.size() * 2), "e we");
    ck(cudaMalloc(&dwh, w_h.size() * 2), "e wh");
    ck(cudaMalloc(&dtok, tok.size() * 4), "e tok");
    ck(cudaMalloc(&dhid, hid.size() * 4), "e hid");
    ck(cudaMalloc(&dcat, (size_t) kRows * 2 * kH * 4), "e cat");
    ck(cudaMalloc(&dper, (size_t) kRows * 2 * kH * 4), "e per");
    ck(cudaMalloc(&dtmp, (size_t) kH * 4), "e tmp");
    ck(cudaMemcpy(dtable, table.data(), table.size() * 2, cudaMemcpyHostToDevice), "e c table");
    ck(cudaMemcpy(dwe, w_e.data(), w_e.size() * 2, cudaMemcpyHostToDevice), "e c we");
    ck(cudaMemcpy(dwh, w_h.data(), w_h.size() * 2, cudaMemcpyHostToDevice), "e c wh");
    ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "e c tok");
    ck(cudaMemcpy(dhid, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice), "e c hid");
    embed_rmsnorm2_rows(dtable, dtok, dhid, kH, kRows, kEps, dwe, dwh, dcat, nullptr);
    for (int r = 0; r < kRows; ++r) {
        embed_row(dtable, tok[(size_t) r], kH, dtmp, nullptr);
        rmsnorm_vec(dtmp, dwe, kH, kEps, dper + (size_t) r * 2 * kH, nullptr);
        rmsnorm_vec(dhid + (size_t) r * kH, dwh, kH, kEps, dper + (size_t) r * 2 * kH + kH, nullptr);
    }
    ck(cudaDeviceSynchronize(), "e sync");
    std::vector<float> cat((size_t) kRows * 2 * kH), per((size_t) kRows * 2 * kH);
    ck(cudaMemcpy(cat.data(), dcat, cat.size() * 4, cudaMemcpyDeviceToHost), "e cat out");
    ck(cudaMemcpy(per.data(), dper, per.size() * 4, cudaMemcpyDeviceToHost), "e per out");
    bool bitwise = true;
    for (size_t i = 0; i < cat.size(); ++i) bitwise = bitwise && same_bits(cat[i], per[i]);
    check(bitwise, "embed_rmsnorm2_rows is bitwise embed_row + rmsnorm_vec on both halves");
    for (int r = 0; r < kRows; ++r) {
        double se = 0.0, sh = 0.0;
        for (int i = 0; i < kH; ++i) {
            const double ev = (double) halo::kernels::f32_from_bf16(table[(size_t) tok[(size_t) r] * kH + i]);
            se += ev * ev;
            sh += (double) hid[(size_t) r * kH + i] * (double) hid[(size_t) r * kH + i];
        }
        const double ie = 1.0 / std::sqrt(se / (double) kH + (double) kEps);
        const double ih = 1.0 / std::sqrt(sh / (double) kH + (double) kEps);
        for (int i = 0; i < kH; ++i) {
            const double ev = (double) halo::kernels::f32_from_bf16(table[(size_t) tok[(size_t) r] * kH + i]);
            note((double) cat[(size_t) r * 2 * kH + i], ev * ie * (double) halo::kernels::f32_from_bf16(w_e[(size_t) i]));
            note((double) cat[(size_t) r * 2 * kH + kH + i],
                 (double) hid[(size_t) r * kH + i] * ih * (double) halo::kernels::f32_from_bf16(w_h[(size_t) i]));
        }
    }
    cudaFree(dtable); cudaFree(dwe); cudaFree(dwh); cudaFree(dtok);
    cudaFree(dhid); cudaFree(dcat); cudaFree(dper); cudaFree(dtmp);
}

void store_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_ctx = 32;
    {
        const int hd = 256;
        std::vector<float> k((size_t) kRows * hd), v((size_t) kRows * hd);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);
        std::vector<uint16_t> kc((size_t) max_ctx * hd), vc((size_t) max_ctx * hd);
        for (auto& x : kc) x = 0x1111;
        for (auto& x : vc) x = 0x2222;
        std::vector<uint16_t> kcr = kc, vcr = vc;
        float *dk = nullptr, *dv = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr, *dkcr = nullptr, *dvcr = nullptr;
        ck(cudaMalloc(&dk, k.size() * 4), "sk k");
        ck(cudaMalloc(&dv, v.size() * 4), "sk v");
        ck(cudaMalloc(&dkc, kc.size() * 2), "sk kc");
        ck(cudaMalloc(&dvc, vc.size() * 2), "sk vc");
        ck(cudaMalloc(&dkcr, kc.size() * 2), "sk kcr");
        ck(cudaMalloc(&dvcr, vc.size() * 2), "sk vcr");
        ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "sk c k");
        ck(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "sk c v");
        store_sparse_kv_rows(dkc, dvc, 3, dk, dv, hd, kRows, nullptr);            // one tile at p0 = 3
        store_sparse_kv_rows(dkc, dvc, 3 + kRows, dk, dv, hd, 2, nullptr);       // continuation: two more rows
        for (int r = 0; r < kRows + 2; ++r) {
            const int rr = r < kRows ? r : r - kRows;   // the continuation call read k rows 0 and 1 again
            store_sparse_kv(dkcr, dvcr, 3 + r, dk + (size_t) rr * hd, dv + (size_t) rr * hd, hd, nullptr);
        }
        ck(cudaDeviceSynchronize(), "sk sync");
        ck(cudaMemcpy(kc.data(), dkc, kc.size() * 2, cudaMemcpyDeviceToHost), "sk kc out");
        ck(cudaMemcpy(vc.data(), dvc, vc.size() * 2, cudaMemcpyDeviceToHost), "sk vc out");
        ck(cudaMemcpy(kcr.data(), dkcr, kcr.size() * 2, cudaMemcpyDeviceToHost), "sk kcr out");
        ck(cudaMemcpy(vcr.data(), dvcr, vcr.size() * 2, cudaMemcpyDeviceToHost), "sk vcr out");
        check(kc == kcr && vc == vcr, "store_sparse_kv_rows matches store_sparse_kv row for row");
        // Exact CPU reference: the stored cells are the bf16 rounding of k and v.
        bool exact = true;
        for (int r = 0; r < kRows; ++r) {
            const int pos = 3 + r;
            for (int i = 0; i < hd; ++i) {
                exact = exact && kc[(size_t) pos * hd + i] == halo::kernels::bf16_from_f32(k[(size_t) r * hd + i]);
                exact = exact && vc[(size_t) pos * hd + i] == halo::kernels::bf16_from_f32(v[(size_t) r * hd + i]);
            }
        }
        check(exact, "store_sparse_kv_rows stores the bf16 rounding of k and v");
        cudaFree(dk); cudaFree(dv); cudaFree(dkc); cudaFree(dvc); cudaFree(dkcr); cudaFree(dvcr);
    }
    {
        const int hd = 128;
        std::vector<float> k((size_t) kRows * hd);
        for (float& x : k) x = nd(rng);
        std::vector<uint16_t> kc((size_t) max_ctx * hd, 0x3333), kcr((size_t) max_ctx * hd, 0x3333);
        float* dk = nullptr;
        uint16_t *dkc = nullptr, *dkcr = nullptr;
        ck(cudaMalloc(&dk, k.size() * 4), "ik k");
        ck(cudaMalloc(&dkc, kc.size() * 2), "ik kc");
        ck(cudaMalloc(&dkcr, kc.size() * 2), "ik kcr");
        ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "ik c k");
        store_indexer_k_rows(dkc, 2, dk, hd, kRows, nullptr);
        for (int r = 0; r < kRows; ++r) store_indexer_k(dkcr, 2 + r, dk + (size_t) r * hd, hd, nullptr);
        ck(cudaDeviceSynchronize(), "ik sync");
        ck(cudaMemcpy(kc.data(), dkc, kc.size() * 2, cudaMemcpyDeviceToHost), "ik kc out");
        ck(cudaMemcpy(kcr.data(), dkcr, kcr.size() * 2, cudaMemcpyDeviceToHost), "ik kcr out");
        check(kc == kcr, "store_indexer_k_rows matches store_indexer_k row for row");
        bool exact = true;
        for (int r = 0; r < kRows; ++r)
            for (int i = 0; i < hd; ++i)
                exact = exact && kc[(size_t) (2 + r) * hd + i] == halo::kernels::bf16_from_f32(k[(size_t) r * hd + i]);
        check(exact, "store_indexer_k_rows stores the bf16 rounding of k");
        cudaFree(dk); cudaFree(dkc); cudaFree(dkcr);
    }
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev <= 0) {
        std::printf("skipped: no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(4242);
    rmsnorm_case(rng);
    layernorm_case(rng);
    embed_case(rng);
    store_case(rng);
    std::printf("mtp history rows: rows vs per-row kernels bitwise; vs CPU double: max abs %.3e, max rel %.3e\n",
                err_abs, err_rel);
    check(err_abs < 1e-4 && err_rel < 1e-4, "the kernels match the double CPU reference");
    if (failures == 0) std::printf("mtp_history_rows_parity_test: ok\n");
    return failures == 0 ? 0 : 1;
}
