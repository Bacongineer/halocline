// tests/models/mistral5/expert_group_test.cpp - grouped MoE plan, fallback rule and combine order, host only.
#include "models/mistral5/expert_group.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;
    // fixed ties/duplicates across rows
    {
        const int rows = 4, topk = 10, E = 512;
        std::vector<int32_t> ids((size_t) rows * topk);
        for (int r = 0; r < rows; ++r)
            for (int s = 0; s < topk; ++s) ids[(size_t) r * topk + s] = (r * 3 + s * 7) % 11;
        const ExpertGroupPlan p = build_expert_group_plan(ids.data(), rows, topk, E);
        check(p.entries == rows * topk, "all selections present");
        std::vector<int> seen((size_t) rows * topk, 0);
        bool sorted = true, contiguous = true;
        for (int i = 0; i < p.entries; ++i) {
            const ExpertUse& u = p.uses[(size_t) i];
            seen[(size_t) u.row * topk + u.sel]++;
            if (u.expert != ids[(size_t) u.row * topk + u.sel]) sorted = false;
            if (i > 0) {
                const ExpertUse& prev = p.uses[(size_t) i - 1];
                if (u.expert < prev.expert) sorted = false;
                if (u.expert == prev.expert && (u.row < prev.row || (u.row == prev.row && u.sel <= prev.sel))) sorted = false;
            }
        }
        check(sorted, "uses sorted by expert, row, selection");
        for (int v : seen) check(v == 1, "each (row, selection) used exactly once");
        int sum = 0;
        for (size_t g = 0; g < p.group_expert.size(); ++g) {
            const int off = p.group_offset[g], cnt = p.group_count[g];
            check(off == sum, "group offsets are contiguous");
            for (int j = 0; j < cnt; ++j)
                if (p.uses[(size_t) (off + j)].expert != p.group_expert[g]) contiguous = false;
            sum += cnt;
        }
        check(contiguous && sum == p.entries, "groups cover every entry");
    }
    // random large block plan determinism
    {
        const int rows = 256, topk = 10, E = 512;
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> dist(0, E - 1);
        std::vector<int32_t> ids((size_t) rows * topk);
        for (int32_t& v : ids) v = dist(rng);
        const ExpertGroupPlan a = build_expert_group_plan(ids.data(), rows, topk, E);
        const ExpertGroupPlan b = build_expert_group_plan(ids.data(), rows, topk, E);
        check(a.uses.size() == (size_t) rows * (size_t) topk, "random plan size");
        bool same = a.group_expert == b.group_expert && a.group_offset == b.group_offset && a.group_count == b.group_count;
        for (int i = 0; i < a.entries && same; ++i)
            same = a.uses[(size_t) i].expert == b.uses[(size_t) i].expert &&
                   a.uses[(size_t) i].row == b.uses[(size_t) i].row && a.uses[(size_t) i].sel == b.uses[(size_t) i].sel;
        check(same, "plan is deterministic");
        check(a.group_expert.size() <= (size_t) E, "unique experts bounded by vocabulary");
    }
    // grouped path selection
    check(!use_grouped_moe(0, 4), "no cache falls back");
    check(!use_grouped_moe(148, 1), "one row keeps the old path");
    check(use_grouped_moe(148, 2), "verify window uses grouping");
    check(use_grouped_moe(120, 256), "prefill block uses grouping");
    // combine order: top-k order, fused multiply-add
    {
        const int rows = 3, topk = 10, latent = 5;
        std::vector<float> w((size_t) rows * topk), part((size_t) rows * topk * latent), out((size_t) rows * latent);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-2.f, 2.f);
        for (float& v : w) v = dist(rng);
        for (float& v : part) v = dist(rng);
        combine_expert_partials_ref(w.data(), part.data(), rows, topk, latent, out.data());
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < latent; ++c) {
                float t = 0.f;
                for (int s = 0; s < topk; ++s)
                    t = std::fma(w[(size_t) r * topk + s], part[((size_t) r * topk + s) * latent + c], t);
                const float got = out[(size_t) r * latent + c];
                ok = ok && std::memcmp(&t, &got, sizeof(float)) == 0;
            }
        }
        check(ok, "combine follows selection order with fma");
        // reordering top-k changes the low bits for values chosen here
        std::vector<float> swapped = part;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < latent; ++c) std::swap(swapped[((size_t) r * topk) * latent + c], swapped[((size_t) r * topk + 1) * latent + c]);
        std::vector<float> out2((size_t) rows * latent);
        combine_expert_partials_ref(w.data(), swapped.data(), rows, topk, latent, out2.data());
        bool differs = false;
        for (size_t i = 0; i < out.size(); ++i)
            if (std::memcmp(&out[i], &out2[i], sizeof(float)) != 0) differs = true;
        check(differs, "order matters for the synthetic combine values");
    }
    if (failures != 0) return 1;
    std::printf("all expert group tests passed\n");
    return 0;
}
