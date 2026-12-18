// src/models/mistral5/expert_group.hpp - host-side grouping of MoE selections for prefill/verify blocks.
//
// A block of T rows selects `topk` experts per row.  The grouped path loads each unique expert blob once per
// layer per block and computes each (row, selection) contribution separately, then combines the contributions in
// the original top-k order.  This header is the deterministic plan: selections sorted by (expert, row, selection),
// so every expert's uses are contiguous and the combine order is still 0..topk-1.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace halo::models::mistral5 {

struct ExpertUse {
    int32_t expert;
    int32_t row;
    int32_t sel;
};

struct ExpertGroupPlan {
    std::vector<ExpertUse> uses;      // sorted by expert, then row, then sel
    std::vector<int32_t> group_expert;
    std::vector<int32_t> group_offset;
    std::vector<int32_t> group_count;
    int32_t entries = 0;
};

inline ExpertGroupPlan build_expert_group_plan(const int32_t* ids, int rows, int topk, int n_experts) {
    ExpertGroupPlan p;
    if (rows < 0 || topk <= 0 || n_experts <= 0) throw std::invalid_argument("expert_group: bad geometry");
    p.entries = rows * topk;
    p.uses.reserve((size_t) p.entries);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < topk; ++s) {
            const int32_t e = ids[(size_t) r * topk + s];
            if (e < 0 || e >= n_experts) throw std::invalid_argument("expert_group: expert id outside range");
            p.uses.push_back({e, r, s});
        }
    }
    std::sort(p.uses.begin(), p.uses.end(), [](const ExpertUse& a, const ExpertUse& b) {
        if (a.expert != b.expert) return a.expert < b.expert;
        if (a.row != b.row) return a.row < b.row;
        return a.sel < b.sel;
    });
    for (int i = 0; i < p.entries;) {
        const int32_t e = p.uses[(size_t) i].expert;
        int j = i;
        while (j < p.entries && p.uses[(size_t) j].expert == e) ++j;
        p.group_expert.push_back(e);
        p.group_offset.push_back(i);
        p.group_count.push_back(j - i);
        i = j;
    }
    return p;
}

// The grouped path needs a VRAM expert cache and at least two rows; one-row decode keeps the old 10-blob call.
inline bool use_grouped_moe(int slots_per_layer, int rows) { return slots_per_layer > 0 && rows > 1; }

// Reference combine in the selection order the old w2 kernel used (e = 0..topk-1, fused multiply-add).
inline void combine_expert_partials_ref(const float* weights, const float* partials, int rows, int topk, int latent,
                                        float* out) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < latent; ++c) {
            float total = 0.f;
            for (int s = 0; s < topk; ++s) {
                const size_t e = (size_t) r * (size_t) topk + (size_t) s;
                total = __builtin_fmaf(weights[e], partials[e * (size_t) latent + (size_t) c], total);
            }
            out[(size_t) r * (size_t) latent + (size_t) c] = total;
        }
    }
}

}  // namespace halo::models::mistral5
