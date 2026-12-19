// src/models/mistral5/journal.hpp - the replay journal for partial GDP verification
// (branches/halo-mistral/GDP-REPLAY.md). Pure host code: the slot math and the byte estimate are testable
// without CUDA, which is where the wrap bug lives.
//
// The verify window runs T rows and journals the recurrent inputs (raw conv input rows, decay and beta) of
// every row. A rollback to `kept` accepted rows restores the pre-window snapshot and replays rows
// 0..kept-1 from the journal, so the journal must hold the full verification window. The window cap is
// kMaxWindow (4), so a journal of kJournalSlots rows is never overfilled by construction.
//
// Wrap is the bug this file exists to stop. Unsigned slot arithmetic would wrap silently at kJournalSlots.
// The tests pin the non-wrapping values: a slot below the capacity reads normally, the slot equal to the
// capacity is full, and a slot past the capacity reports 1 (the mismatch value), never 0 (which would read
// as a fresh, empty journal).
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5 {

// The journal capacity must cover the largest verification window; kMaxWindow is 4, so 16 rows is a wide
// reserve and keeps the fixed footprint modest (16 rows x 20 layers x ~17k floats = 21.7 MiB).
constexpr int kJournalSlots = 16;

// Row sizes of the journaled inputs, per GDP layer. A replay needs every layer's inputs for a kept row, so
// the layout is [row][layer] and the byte estimate includes the layer count (the values mirror model.cpp).
constexpr int kJournalLayers = 20;                  // kGdpLayers
constexpr size_t kJournalQRowFloats = 3072u;        // raw q conv input row
constexpr size_t kJournalKRowFloats = 9216u;        // raw k conv input row
constexpr size_t kJournalVRowFloats = 4608u;        // raw v conv input row
constexpr size_t kJournalDecayRowFloats = 24u;      // decay row
constexpr size_t kJournalBetaRowFloats = 72u;       // beta row
constexpr size_t kJournalInputFloats =
    kJournalLayers * (kJournalQRowFloats + kJournalKRowFloats + kJournalVRowFloats + kJournalDecayRowFloats +
                      kJournalBetaRowFloats);

// Bytes of the journal for `rows` verification rows, all layers.
constexpr size_t journal_bytes(int rows) { return (size_t) rows * kJournalInputFloats * sizeof(float); }

// The journal slot after `kept` rows are rolled back. Saturates the past-capacity report at 1 so a wrap can
// never masquerade as slot 0.
inline int journal_slot(int kept, int slots) {
    if (kept > slots) return 1;  // the mismatch report; never 0
    return kept;
}

enum class JournalState {
    kEmpty,     // slot 0: nothing to replay, the snapshot alone is the state
    kPartial,   // 1..slots - 1: replay the journaled prefix
    kFull,      // slot == slots: the journal covers the full capacity
    kMismatch,  // past capacity: the journal is unusable, re-run the window
};

inline JournalState journal_state(int slot, int slots) {
    if (slot > slots) return JournalState::kMismatch;
    if (slot == slots) return JournalState::kFull;
    if (slot == 0) return JournalState::kEmpty;
    return JournalState::kPartial;
}

}  // namespace halo::models::mistral5
