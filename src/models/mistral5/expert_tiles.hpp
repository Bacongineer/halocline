// src/models/mistral5/expert_tiles.hpp - the host tile planner for grouped MXFP4 experts: split each expert's
// sorted use run into tiles of up to kExpertTileMax uses, so the tile kernels read one expert's weight row once
// for a whole tile. Pure host code; no CUDA, so a host test covers it.
//
// The uses arrive already sorted by expert (ExpertGroupPlan.uses after reorder_expert_group_plan_for_cache), and
// planning runs per chunk, so a tile never crosses a scratch chunk boundary: it is the caller's job to hand this
// planner only one chunk's window of the sorted array.
#pragma once

#include "halo/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace halo::models::mistral5 {

// The design's tile width (kernels.hpp): a tile's uses share one loaded weight row across up to this many
// activation rows.
constexpr int kExpertTileMax = kernels::kExpertTileMax;

// One tile: expert id, and the span [first, first+count) of uses inside the window that was passed in. The device
// row the kernels read (kernels.hpp's Mxfp4Tile) adds the expert's blob pointer; the planner does not know it.
struct ExpertTile {
    int32_t expert;
    int32_t first;
    int32_t count;   // 1..kExpertTileMax
};

// Splits the runs of equal expert ids in expert_sorted[0..count) into tiles. Maximal runs longer than
// kExpertTileMax split into consecutive tiles of at most kExpertTileMax uses; a run of one use becomes a
// count == 1 tile (the caller routes all-singleton chunks back to the current per-use kernels - see
// tiles_all_singleton). Returns the tile count; tiles.clear() runs first, so reuse is safe.
// Every use index 0..count-1 appears in exactly one tile: total tile counts always equal count.
inline size_t plan_expert_tiles(const int32_t* expert_sorted, int count, std::vector<ExpertTile>& tiles) {
    tiles.clear();
    if (count <= 0) return 0;
    int i = 0;
    while (i < count) {
        const int32_t e = expert_sorted[i];
        int j = i;
        while (j < count && expert_sorted[j] == e) ++j;
        for (int k = i; k < j; k += kExpertTileMax)
            tiles.push_back({e, k, std::min(kExpertTileMax, j - k)});
        i = j;
    }
    return tiles.size();
}

// True when every tile holds one use: the chunk has no weight reuse to capture and the current per-use launch is
// exactly as good, so the dispatcher skips the tile table upload and the tile kernels for that chunk.
inline bool tiles_all_singleton(const std::vector<ExpertTile>& tiles) {
    for (const ExpertTile& t : tiles)
        if (t.count != 1) return false;
    return true;
}

// Bytes of the persistent device tile table for one chunk. Worst case one tile per use (all singletons, a chunk
// the dispatcher will not send to the tile kernels but the table is sized for it): kGroupEntries * 16.
inline size_t tile_table_bytes(size_t n_tiles) { return n_tiles * 16; }

}  // namespace halo::models::mistral5
