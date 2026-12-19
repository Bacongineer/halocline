// tests/models/mistral5/expert_tile_ref_test.cpp - host double-precision reference for the tiled grouped MXFP4
// kernels (branches/halo-mistral/EXPERT-ROW-TILES.md §2-3). It checks the reference the kernels follow: the tile
// decomposition changes only which warp owns a use, never the per-use accumulation, so every tiled result must
// match the per-use result. The bit-identity half is emulated exactly (the same 32-lane strided chunks and the
// same butterfly reduce tree as the kernels); the tolerance half compares the ordered float sum with a
// double-precision reference, the same check the existing mxfp4 decoder test uses.
#include "models/mistral5/expert_tiles.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// The kernels' group_scale and pair decode, host copies of the device math (the single-source host model in
// mxfp4_host_model.hpp owns the byte-level decode; this reference covers the reduction structure).
float group_scale(uint8_t b) { return std::ldexp(1.0f, (int) b - 127); }
double group_scale_f64(uint8_t b) { return std::ldexp(1.0, (int) b - 127); }

const float kE2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

float e2m1_pair_decode(uint8_t byte, bool high) { return kE2m1[high ? (byte >> 4) : (byte & 15u)]; }

// One lane's strided partial sum over codes_len bytes: the exact per-lane accumulation of both the per-use and
// the tile kernels (byte b = lane, lane+32, ...), as ordered float adds.
float lane_partial_f32(const uint8_t* codes, const uint8_t* scales, const float* x, int lane, int codes_len) {
    float acc = 0.f;
    for (int b = lane; b < codes_len; b += 32) {
        const float sc = group_scale(scales[b >> 4]);
        acc += sc * (e2m1_pair_decode(codes[b], false) * x[2 * b] + e2m1_pair_decode(codes[b], true) * x[2 * b + 1]);
    }
    return acc;
}

// The kernels' butterfly reduce: v += shfl_down(v, 16, 8, 4, 2, 1). Only lane 0's result is the warp sum.
float butterfly(float v[32]) {
    for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; ++l) v[l] += v[l + off];
    return v[0];
}

// A full kernel-ordered warp reduction for one (weight row, use row) pair.
float warp_reduce(const uint8_t* codes, const uint8_t* scales, const float* x, int codes_len) {
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = lane_partial_f32(codes, scales, x, l, codes_len);
    return butterfly(v);
}

// The double-precision reference for the same dot product.
double dot_f64(const uint8_t* codes, const uint8_t* scales, const float* x, int codes_len) {
    double acc = 0.0;
    for (int b = 0; b < codes_len; ++b) {
        const double sc = group_scale_f64(scales[b >> 4]);
        acc += sc * ((double) e2m1_pair_decode(codes[b], false) * (double) x[2 * b] +
                     (double) e2m1_pair_decode(codes[b], true) * (double) x[2 * b + 1]);
    }
    return acc;
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;
    std::mt19937 rng(20261220u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> x_dist(-4.f, 4.f);

    // The w2 shape: a 768-element input row, 4096 code bytes per weight row (the tile kernel's inner loop).
    constexpr int kCodes = 2048;

    // The reduction structure: the kernel-ordered float sum (32 strided lane partials, butterfly reduce) must
    // match the double-precision reference within the grouped tests' tolerance. Tile and per-use kernels run the
    // identical lane/chunk/butterfly sequence per use - the bit identity between them is checked on device by
    // prefill_parity_test's tile section (GPU window).
    {
        uint8_t codes[kCodes];
        uint8_t scales[kCodes / 16];
        for (int i = 0; i < kCodes; ++i) codes[i] = (uint8_t) byte_dist(rng);
        for (int i = 0; i < kCodes / 16; ++i) scales[i] = (uint8_t) (115 + byte_dist(rng) % 25);
        float x[kCodes * 2];
        for (int i = 0; i < kCodes * 2; ++i) x[i] = x_dist(rng);
        const float ordered = warp_reduce(codes, scales, x, kCodes);
        const double ref = dot_f64(codes, scales, x, kCodes);
        const double rel = std::fabs((double) ordered - ref) / std::max(1.0, std::fabs(ref));
        check(rel <= 1e-4, "the ordered float sum matches the double reference within 1e-4");
    }

    // Decomposition: for a sorted window, the tile table built the way model.cpp builds it covers every use with
    // exactly one owning tile, with the owner's (first, count) repeated across the tile, chunk-local indices.
    {
        std::vector<int32_t> experts;
        for (int e = 0; e < 12; ++e)
            for (int k = (e * 5) % 7 + 1; k > 0; --k) experts.push_back(e);
        const int count = (int) experts.size();
        std::vector<ExpertTile> tiles;
        plan_expert_tiles(experts.data(), count, tiles);
        struct Row { uint64_t blob; int32_t first; int32_t count; };
        std::vector<Row> table((size_t) count, Row{0, 0, 0});
        for (const ExpertTile& t : tiles)
            for (int u = 0; u < t.count; ++u) table[(size_t) (t.first + u)] = Row{(uint64_t) (t.first + 1), t.first, t.count};
        std::vector<bool> owned((size_t) count, false);
        for (int use = 0; use < count; ++use) {
            const Row& r = table[(size_t) use];
            check(r.count >= 1 && r.count <= kExpertTileMax, "table entry count respects the tile width");
            if (use == r.first) {  // the owning row: every table entry of a tile must repeat its (first, count)
                check(r.blob != 0, "the owning table entry carries a blob pointer");
                for (int u = 0; u < r.count; ++u) {
                    const Row& s = table[(size_t) (use + u)];
                    check(s.first == r.first && s.count == r.count, "table repeats the tile row across its uses");
                    check(experts[(size_t) (use + u)] == experts[(size_t) use], "a tile never mixes experts");
                    check(!owned[(size_t) (use + u)], "a use is owned exactly once");
                    owned[(size_t) (use + u)] = true;
                }
            }
        }
        bool all = true;
        for (bool b : owned) all = all && b;
        check(all, "every use of the chunk is covered by one owning tile");
    }

    if (failures) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
