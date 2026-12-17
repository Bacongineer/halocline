// tests/models/mistral5/verify_state_test.cpp - the verify window's state-slot schedule, host only.
// Slot 0 is the state before row 0; slot row + 1 is the state after row `row`; the primary state is after row T - 1.
// A window that keeps `n` rows commits slot n, or the primary state when n == T.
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
    for (int T = 1; T <= 4; ++T) {
        for (int row = 0; row < T - 1; ++row) check(state_slot_after_row(row) == row + 1, "slot after row");
        check(state_slot_after_row(T - 1) == T, "the last row stays primary");
        for (int kept = 0; kept <= T; ++kept) {
            const int slot = state_restore_slot(kept, T);
            if (kept == T) check(slot == -1, "all rows kept: primary state");
            else check(slot == kept, "partial window: slot kept");
        }
    }
    if (failures != 0) return 1;
    std::printf("all verify state slot tests passed\n");
    return 0;
}
