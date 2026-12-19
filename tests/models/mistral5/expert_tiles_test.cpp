// tests/models/mistral5/expert_tiles_test.cpp - the host tile planner for the tiled grouped MXFP4 experts:
// maximal-run splitting, the kExpertTileMax cap, exact use coverage, and the all-singleton routing decision.
#include "models/mistral5/expert_tiles.hpp"

#include <cstdio>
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
    std::vector<ExpertTile> tiles;

    // A run longer than the tile width splits into consecutive tiles of at most kExpertTileMax uses.
    {
        const std::vector<int32_t> e = {7, 7, 7, 7, 7, 7};
        plan_expert_tiles(e.data(), 6, tiles);
        check(tiles.size() == 2, "six uses of one expert become two tiles");
        check(tiles[0].first == 0 && tiles[0].count == kExpertTileMax, "the first tile holds the first four uses");
        check(tiles[1].first == 4 && tiles[1].count == 2, "the second tile holds the remaining two uses");
        check(tiles[0].expert == 7 && tiles[1].expert == 7, "both tiles keep the expert id");
    }

    // Mixed runs of 1, 2 and 3 in sorted order.
    {
        const std::vector<int32_t> e = {2, 5, 5, 9, 9, 9};
        plan_expert_tiles(e.data(), 6, tiles);
        check(tiles.size() == 3, "three distinct runs become three tiles");
        check(tiles[0].expert == 2 && tiles[0].first == 0 && tiles[0].count == 1, "a singleton run is one tile");
        check(tiles[1].expert == 5 && tiles[1].first == 1 && tiles[1].count == 2, "the run of two is one tile");
        check(tiles[2].expert == 9 && tiles[2].first == 3 && tiles[2].count == 3, "the run of three is one tile");
    }

    // Empty and singleton windows.
    {
        plan_expert_tiles(nullptr, 0, tiles);
        check(tiles.empty(), "an empty window plans no tiles");
        const std::vector<int32_t> e = {4};
        plan_expert_tiles(e.data(), 1, tiles);
        check(tiles.size() == 1 && tiles[0].count == 1, "a one-use window plans one singleton tile");
    }

    // Coverage: every use index appears in exactly one tile, in order, for a randomized sorted window.
    {
        std::vector<int32_t> e;
        for (int expert = 0; expert < 40; ++expert)
            for (int k = expert * 7 % 9; k > 0; --k) e.push_back(expert);
        plan_expert_tiles(e.data(), static_cast<int>(e.size()), tiles);
        size_t covered = 0;
        bool ordered = true;
        for (size_t i = 0; i < tiles.size(); ++i) {
            check(tiles[i].count >= 1 && tiles[i].count <= kExpertTileMax, "a tile never exceeds the tile width");
            if (i > 0 && tiles[i].first != tiles[i - 1].first + tiles[i - 1].count) ordered = false;
            covered += static_cast<size_t>(tiles[i].count);
        }
        check(ordered, "tiles cover the window contiguously in sorted order");
        check(covered == e.size(), "every use appears in exactly one tile");
    }

    // The all-singleton routing decision.
    {
        const std::vector<int32_t> mixed = {1, 1, 2};
        plan_expert_tiles(mixed.data(), 3, tiles);
        check(!tiles_all_singleton(tiles), "a window with a run of two is not all-singleton");
        const std::vector<int32_t> single = {1, 2, 3};
        plan_expert_tiles(single.data(), 3, tiles);
        check(tiles_all_singleton(tiles), "a window of singletons is all-singleton");
        plan_expert_tiles(nullptr, 0, tiles);
        check(tiles_all_singleton(tiles), "an empty window routes to the per-use kernels");
    }

    if (failures) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
