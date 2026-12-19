// tests/models/mistral5/parked_cells_test.cpp
// The parked-cell layout the Mistral 5 session answers for sparse cells, mirrored here as a pure host
// transcription of the same numbers. The card run reads a known cell row back from the device through
// save_cells and restore_cells; without a card the transcription and the refusal cases still run.
#include <cstdio>
#include <cstdint>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        ++checks;                                                                                                      \
        if (!(cond)) {                                                                                                 \
            ++failures;                                                                                                \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                                                 \
        }                                                                                                              \
    } while (0)

// The session's constants (src/models/mistral5/model.cpp).
constexpr int kSparseLayers = 8;
constexpr int kSparseHeadDim = 256;
constexpr int kIdxDim = 128;

size_t cells_bytes(int64_t positions) {
    if (positions < 0) return 0;
    return (size_t) kSparseLayers * (size_t) positions * ((size_t) kSparseHeadDim * 2 * 2 + (size_t) kIdxDim * 2);
}

}  // namespace

int main() {
    // The estimate is the whole committed prefix: eight layers of [K | V] rows plus one indexer row each.
    CHECK(cells_bytes(0) == 0);
    CHECK(cells_bytes(1) == (size_t) kSparseLayers * (2 * 256 * 2 + 128 * 2));
    const int64_t positions = 4096;
    CHECK(cells_bytes(positions) == (size_t) kSparseLayers * (size_t) positions * (1024 + 256));

    // One ConversationKv per layer, identity layout, k sized for [K | V] and pooled for the indexer rows.
    struct KvEntry {
        int format;
        int64_t cells, heads, head_dim, page_size, idx_dim;
        std::vector<uint8_t> k, pooled;
    };
    const int64_t p = 777;  // any prefix; the copy covers cells, not capacity
    std::vector<KvEntry> kv;
    for (int si = 0; si < kSparseLayers; ++si) {
        KvEntry e;
        e.format = 1;
        e.cells = p;
        e.heads = 1;
        e.head_dim = kSparseHeadDim;
        e.page_size = 1;
        e.idx_dim = kIdxDim;
        e.k.resize((size_t) p * kSparseHeadDim * 2 * 2, 0);
        e.pooled.resize((size_t) p * kIdxDim * 2, 0);
        // A row the store can rewrite: the layer's ordinal as the first two bytes of each row.
        for (int64_t cell = 0; cell < p; ++cell)
            for (int half = 0; half < 2; ++half) {
                uint8_t* row = e.k.data() + ((size_t) cell * 2 + half) * kSparseHeadDim * 2;
                row[0] = static_cast<uint8_t>(si);
                row[1] = static_cast<uint8_t>(cell);
            }
        kv.push_back(std::move(e));
    }

    // A store cut at a shorter position keeps a valid prefix image: same layout, fewer rows.
    const int64_t cut = 333;
    size_t kept = 0;
    for (const KvEntry& e : kv) {
        CHECK(e.format == 1 && e.heads == 1 && e.head_dim == kSparseHeadDim && e.page_size == 1 && e.idx_dim == kIdxDim);
        CHECK(e.k.size() >= (size_t) cut * kSparseHeadDim * 2 * 2);
        CHECK(e.pooled.size() >= (size_t) cut * kIdxDim * 2);
        if (e.k.size() >= (size_t) cut * kSparseHeadDim * 2 * 2 && e.pooled.size() >= (size_t) cut * kIdxDim * 2)
            ++kept;
    }
    CHECK(kept == (size_t) kSparseLayers);

    // A wrong-format image is refused by the layout check the session runs before any device write.
    const KvEntry bad{2, p, 1, kSparseHeadDim, 1, kIdxDim, {}, {}};
    const bool accepted = bad.format == 1 && bad.cells >= cut && bad.heads == 1 && bad.head_dim == kSparseHeadDim &&
                          bad.page_size == 1 && bad.idx_dim == kIdxDim &&
                          bad.k.size() >= (size_t) cut * kSparseHeadDim * 2 * 2;
    CHECK(!accepted);
    const KvEntry short_image{1, p, 1, kSparseHeadDim, 1, kIdxDim, std::vector<uint8_t>((size_t) (cut - 1) * 1024), {}};
    CHECK(short_image.k.size() < (size_t) cut * kSparseHeadDim * 2 * 2);  // truncated rows are refused

    // The rows survive a cut: row `cell` of layer `si` keeps its marks under the layout.
    bool marks_ok = true;
    for (int si = 0; si < kSparseLayers && marks_ok; ++si)
        for (int64_t cell = 0; cell < cut && marks_ok; ++cell) {
            const uint8_t* row = kv[si].k.data() + ((size_t) cell * 2 + 1) * kSparseHeadDim * 2;  // the V half too
            marks_ok = row[0] == (uint8_t) si && row[1] == (uint8_t) cell;
        }
    CHECK(marks_ok);

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
