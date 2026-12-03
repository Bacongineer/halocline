// The production ranking methods, shared with the CPU-only regression test.
void QfnRuntime::rank_swaps(std::vector<Swap>& swaps, bool across) {
    swaps.clear();
    if (across) {
        struct Ent { float u; int32_t rank, layer, e; };
        std::map<uint64_t, std::pair<std::vector<Ent>, std::vector<Ent>>> groups;
        const auto& layout = halo::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l) {
            auto& [cand, vict] = groups[layout.blob_bytes(l)];
            const float* u = drive.d.usage.data() + l * g.n_expert;
            const int32_t* r = host_res.data() + l * g.n_expert;
            for (int32_t e = 0; e < static_cast<int32_t>(g.n_expert); ++e) {
                const int32_t rank = prof_rank[static_cast<size_t>(l * g.n_expert + e)];
                if (r[e] >= 0) vict.push_back({u[e], rank, static_cast<int32_t>(l), e});
                else if (u[e] >= 1.5f) cand.push_back({u[e], rank, static_cast<int32_t>(l), e});
            }
        }
        auto key = [](const Ent& entry) { return std::make_tuple(entry.rank, entry.layer, entry.e); };
        for (auto& [bytes, lists] : groups) {
            (void) bytes;
            auto& [cand, vict] = lists;
            if (cand.empty() || vict.empty()) continue;
            std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
                return a.u != b.u ? a.u > b.u : key(a) < key(b);
            });
            const size_t count = std::min(cand.size(), vict.size());
            std::partial_sort(vict.begin(), vict.begin() + static_cast<ptrdiff_t>(count), vict.end(), [&](const Ent& a, const Ent& b) {
                return a.u != b.u ? a.u < b.u : key(a) > key(b);
            });
            for (size_t i = 0; i < count; ++i) {
                if (cand[i].u < vict[i].u + 1.5f) break;
                swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
            }
        }
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        return;
    }
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            if (r[e] < 0) {
                if (u[e] >= 2.0f) cand.emplace_back(u[e], e);
            }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

// Up to `room` more swaps over every layer: CPU-tier experts routed about once lately (a count from once_bar up to the
// main ranking's floor), each against a resident expert at least once_bar below it that no swap of the round takes
void QfnRuntime::rank_once(std::vector<Swap>& swaps, size_t room) {
    struct Ent { float u; int32_t rank, layer, e; };
    std::map<uint64_t, std::pair<std::vector<Ent>, std::vector<Ent>>> groups;
    std::vector<uint8_t> taken(host_res.size(), 0);
    for (const Swap& swap : swaps) taken[static_cast<size_t>(swap.lout) * g.n_expert + swap.out] = 1;
    const auto& layout = halo::kernels::cpu::expert_layout();
    for (int64_t l = 0; l < g.n_layers; ++l) {
        auto& [cand, vict] = groups[layout.blob_bytes(l)];
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        for (int32_t e = 0; e < static_cast<int32_t>(g.n_expert); ++e) {
            const size_t i = static_cast<size_t>(l * g.n_expert + e);
            if (r[e] >= 0) {
                if (!taken[i] && u[e] < 1.5f - once_bar) vict.push_back({u[e], prof_rank[i], static_cast<int32_t>(l), e});
            } else if (u[e] >= once_bar && u[e] < 1.5f) {
                cand.push_back({u[e], prof_rank[i], static_cast<int32_t>(l), e});
            }
        }
    }
    std::vector<Swap> extra;
    auto key = [](const Ent& entry) { return std::make_tuple(entry.rank, entry.layer, entry.e); };
    for (auto& [bytes, lists] : groups) {
        (void) bytes;
        auto& [cand, vict] = lists;
        const size_t count = std::min(room, std::min(cand.size(), vict.size()));
        if (count == 0) continue;
        std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u > b.u : key(a) < key(b);
        });
        std::partial_sort(vict.begin(), vict.begin() + static_cast<ptrdiff_t>(count), vict.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u < b.u : key(a) > key(b);
        });
        for (size_t i = 0; i < count; ++i) {
            if (cand[i].u < vict[i].u + once_bar) break;
            extra.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
        }
    }
    std::stable_sort(extra.begin(), extra.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if (extra.size() > room) extra.resize(room);
    swaps.insert(swaps.end(), extra.begin(), extra.end());
}
