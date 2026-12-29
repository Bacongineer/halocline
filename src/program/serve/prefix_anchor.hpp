// src/program/serve/prefix_anchor.hpp - a held conversation met against a prompt (header-only, CPU).
//
// A conversation a session holds is the prompt it read, then every token the model wrote. The model can write a text
// in other pieces than the tokenizer cuts it into (two ids where the tokenizer makes one); a client that sends the
// reply back unchanged is tokenized canonically, so the prompt stops matching the held ids inside the reply although
// the bytes agree. `meet_held` finds that case: the held ids past the common prefix spell exactly the bytes of the
// prompt's next tokens and end on a prompt token boundary, so the held ids stand for those tokens.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>

namespace halo::program::serve {

/// How a held sequence meets a prompt.
struct HeldMeet {
    int64_t held = 0;     ///< the tokens of the held sequence the prompt continues; 0: it does not
    int64_t resume = 0;   ///< where the prompt's own tokens go on after them
    bool exact = false;   ///< the held ids are the prompt's first tokens as they are
    bool respelled() const { return held > 0 && !exact; }
    int64_t prompt_size(int64_t n) const { return n + held - resume; }
};

/// `bytes(id)` is the raw bytes a token stands for (empty when it has none). An exact prefix meets a prompt only when it is
/// shorter than it: the prompt's last token always starts the first window. With `respell` false only an exact
/// prefix meets the prompt.
template <class Bytes>
HeldMeet meet_held(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, bool respell, Bytes bytes) {
    if (h < 1 || n < 1) return {};
    const int64_t k = std::mismatch(held, held + std::min(h, n), prompt).first - held;
    if (k == h) return h < n ? HeldMeet{h, h, true} : HeldMeet{};
    if (!respell || k == 0) return {};
    // A split in an early reply can precede many turns. Compare only unaligned pieces,
    // then skip matching ids again as soon as both cursors reach a token boundary.
    int64_t i = k, j = k;
    while (i < h && j < n) {
        std::string_view a = bytes(held[i++]), b = bytes(prompt[j++]);
        for (;;) {
            if (a.empty() || b.empty()) return {};
            const size_t take = std::min(a.size(), b.size());
            if (a.compare(0, take, b, 0, take) != 0) return {};
            a.remove_prefix(take);
            b.remove_prefix(take);
            if (a.empty() && b.empty()) break;
            if (a.empty() && i < h) a = bytes(held[i++]);
            if (b.empty() && j < n) b = bytes(prompt[j++]);
        }
        const int64_t run = std::mismatch(held + i, held + i + std::min(h - i, n - j), prompt + j).first - (held + i);
        i += run;
        j += run;
    }
    if (i != h || j >= n) return {};
    return {h, j, false};
}

/// Zero rejects this spelling. Reserve the whole request, even for a short reasoning pass.
inline int64_t answer_capacity(int64_t prompt, int64_t want, int64_t ctx, bool clip) {
    const int64_t room = ctx - prompt - 8;
    if (room < 1 || want < 1 || (!clip && want > room)) return 0;
    return std::min(want, room);
}

/// The prompt with the held ids standing for the tokens they spell: the held sequence, then the prompt from `m.resume`.
template <class Out>
void splice_held(const int32_t* held, const HeldMeet& m, const int32_t* prompt, int64_t n, std::vector<Out>& out) {
    std::vector<Out> next;
    next.reserve((size_t) (m.held + n - m.resume));
    next.insert(next.end(), held, held + m.held);
    next.insert(next.end(), prompt + m.resume, prompt + n);
    out.swap(next);
}

}  // namespace halo::program::serve
