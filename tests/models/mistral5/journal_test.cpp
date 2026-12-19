// tests/models/mistral5/journal_test.cpp - the replay journal's slot math and byte estimate, host only
// (branches/halo-mistral/GDP-REPLAY.md).
#include "models/mistral5/journal.hpp"
#include "models/mistral5/state_slots.hpp"

#include <cstdio>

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

    // The window cap in model.cpp is 4; the journal capacity must cover it with room to spare.
    static_assert(kJournalSlots >= 4, "the journal must hold a full verification window");

    // A kept prefix reads as its own slot: slot 0 replays nothing, 1..cap - 1 replay a prefix, cap is full.
    check(journal_slot(0, kJournalSlots) == 0, "empty rollback reads slot 0");
    check(journal_slot(1, kJournalSlots) == 1, "one journaled row reads slot 1");
    check(journal_slot(kJournalSlots, kJournalSlots) == kJournalSlots, "a full journal reads the last slot");

    // Wrap control: the first slot past capacity reports 1 (the mismatch), never 0 (a fresh journal). A
    // wrapping counter would land on 0 exactly when the journal overflowed, reading a broken journal as new.
    check(journal_slot(kJournalSlots + 1, kJournalSlots) == 1, "one past capacity reports the mismatch");
    check(journal_slot(2 * kJournalSlots, kJournalSlots) == 1, "even a whole multiple reports the mismatch");
    check(journal_slot(2 * kJournalSlots + 1, kJournalSlots) == 1, "and never cycles back to a fresh journal");
    check(journal_slot(127, 127) == 127 && journal_slot(128, 127) == 1, "the 127-row control: 127 -> 1, never 0");
    check(journal_state(0, kJournalSlots) == JournalState::kEmpty, "slot 0 is empty");
    check(journal_state(3, kJournalSlots) == JournalState::kPartial, "an interior slot replays a prefix");
    check(journal_state(kJournalSlots, kJournalSlots) == JournalState::kFull, "the last slot is full");
    check(journal_state(kJournalSlots + 1, kJournalSlots) == JournalState::kMismatch, "past capacity is a mismatch");

    // The byte estimate: the journal reserves every layer's input rows for the current window (the test
    // fixture mirrors the constants in model.cpp).
    const size_t journal = journal_bytes(kJournalSlots);
    check(journal > journal_bytes(4), "the capacity reserve covers a wide window");
    check(journal_bytes(0) == 0, "zero rows reserve nothing");
    check(journal_bytes(2) == 2u * kJournalInputFloats * sizeof(float), "the reserve scales with the row count");
    check(kJournalInputFloats == 20u * (3072u + 9216u + 4608u + 24u + 72u), "the per-row floats match model.cpp");

    // The state-slot schedule the replay keeps alongside the journal is unchanged.
    check(state_restore_slot(4, 4) == -1, "full acceptance keeps the primary state");
    check(state_restore_slot(2, 4) == 2, "a partial window still restores slot kept");

    if (failures != 0) return 1;
    std::printf("all journal tests passed\n");
    return 0;
}
