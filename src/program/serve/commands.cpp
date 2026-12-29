// src/program/serve/commands.cpp - scheduling and protocol command dispatch.
#include "state.hpp"
#include "halo/protocol.hpp"
#include "../cli/tokens.hpp"

namespace halo::program::serve {

namespace {
// the busy clock runs while a request or a batch window does
struct BusyClock {
    double& total;
    bool& on;
    Clock::time_point t0;
    BusyClock(double& total_, bool& on_, Clock::time_point& from) : total(total_), on(on_), t0(Clock::now()) {
        from = t0;
        on = true;
    }
    ~BusyClock() {
        total += std::chrono::duration<double>(Clock::now() - t0).count();
        on = false;
    }
};
}  // namespace

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L) {
    std::vector<ImgKey> v;
    for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
    return v;
}

bool Runtime::batch_on() { for (const BSlot& b : bs) if (b.active) return true; return false; }

bool Runtime::prompt_step() {
    bool decoding = false;
    const bool critical = halo::platform::ram_guard_level() == halo::platform::RamLevel::Critical;
    reads.clear();
    for (int b = 0; b < (int) bs.size(); ++b) {
        BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        if (sl.stop || critical || stdin_lost.load()) {
            const double ms = sl.decoding() ? std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count() : 0;
            halo::protocol::emit("BDONE %d %lld %s %.1f %lld %lld\n", b, (long long) sl.produced,
                                 critical ? "ram" : "cancel", ms, (long long) sl.drafts_accepted, (long long) sl.drafts_offered);
            if (sl.decoding() && o.prompt_cache > 0 && !critical && !stdin_lost.load()) {
                sl.active = sl.stop = false;
                sl.cached = true;
                sl.idle_busy = busy_now();
                sl.guard.reset();
            } else {
                // A scheduled reader's ids include rows the session has not consumed.
                sl = BSlot{};
            }
        } else if (sl.decoding()) {
            decoding = true;
        } else {
            int64_t end = sl.p;
            for (const int64_t mark : {sl.read_root, sl.read_turn, sl.read_check})
                if (mark > sl.read_at) end = std::min(end, mark);
            reads.push_back({b, (int) (end - sl.read_at)});
        }
    }
    if (reads.empty()) return true;
    // Short parts give their unused rows to longer ones. Every prompt advances before the next round.
    std::sort(reads.begin(), reads.end(), [](const auto& a, const auto& b) { return a.rows < b.rows; });
    int left = (int) reads.size(), budget = prompt_batch_rows();
    // Bound the whole pass, not each prompt. A burst can still use the full model budget.
    if (decoding) budget = std::min(budget, 1024);
    if (budget < left) { err = "insufficient prompt rows for the active slots"; return false; }
    int total = 0;
    for (auto& part : reads) {
        part.rows = std::min(part.rows, (budget - total) / left--);
        total += part.rows;
    }
    if (!read_prompts(reads)) return false;
    const auto end = Clock::now();
    for (const auto& part : reads) {
        BSlot& sl = bs[(size_t) part.slot];
        sl.read_at += part.rows;
        const bool root = sl.read_at == sl.read_root, turn = sl.read_at == sl.read_turn;
        const bool stride = sl.read_at == sl.read_check;
        if (root || turn || (stride && sl.read_at < sl.p)) {
            ConvCheckpoint ck;
            ck.ids.assign(sl.ids.begin(), sl.ids.begin() + sl.read_at);
            ck.source = root ? ConvCheckpoint::kRoot : turn ? ConvCheckpoint::kTurnEnd : ConvCheckpoint::kPeriodic;
            if (!save_prompt(part.slot, ck)) return false;
            checks.swap(sl.checks);
            keep_check(std::move(ck));
            checks.swap(sl.checks);
        }
        if (stride) sl.read_check += prompt_stride();
        halo::protocol::emit("BR %d %lld %.1f\n", part.slot, (long long) sl.read_at,
                             std::chrono::duration<double, std::milli>(end - sl.t0).count());
        if (sl.read_at == sl.p) {
            sl.read_at = -1;
            sl.t0 = Clock::now();
        }
    }
    if (reads.size() > 1) halo::log::info("halo batch", "prefill %zu slots, %d rows", reads.size(), total);
    halo::core::progress_beat();
    return true;
}

Flow Runtime::dispatch() {
    if (batch_on()) {
        if (!try_next_line(line)) {
            const BusyClock busy(busy_s, busy_on, busy_from);
            if (!prompt_step()) {
                std::printf("ERR prompt batch: %s\n", err.c_str());
                return Flow::error;
            }
            if (std::any_of(bs.begin(), bs.end(), [](const BSlot& sl) { return sl.decoding(); }) && !next_batch_window())
                return Flow::error;
            return Flow::next;
        }
    } else {
        kv_ceiling_note();   // between requests too: the free VRAM also moves without the KV
        // idle: once no line has come for a second (a client's next turn usually comes sooner), what a crash would
        // lose goes to disk, then the idle conversations whose time is up leave VRAM, one at a time while no line
        // waits
        bool got = false, parking = true;
        std::string pe;
        while (!got && (disk.enabled() || parking)) {
            const int r = next_line_within(line, 1000);
            if (r < 0) return Flow::quit;
            got = r == 1;
            while (!got && !(got = try_next_line(line)) && disk.enabled() && spill_to_disk(false, 1) > 0) {}
            if (got) break;
            parking = parking && park_idle_engine(pe);
            if (!pe.empty()) { std::printf("ERR %s\n", pe.c_str()); return Flow::error; }
            if (!parking) break;
        }
        if (!got && !next_line(line)) return Flow::quit;
    }
    // BSTOP applies to the current owner only, during either prompt reads or decode.
    if (line.rfind("BSTOP ", 0) == 0) {
        const int b = std::atoi(line.c_str() + 6);
        if (b >= 0 && b < (int) bs.size() && bs[(size_t) b].active) bs[(size_t) b].stop = true;
        return Flow::next;
    }
    if (line.rfind("BSCRIPT ", 0) == 0) {   // BSCRIPT <slot> <seed> <id,id,...>: before the slot's BGEN
        script_command(line);
        return Flow::next;
    }
    if (line.rfind("BYIELD", 0) == 0) return Flow::next;   // for a prompt read that has ended meanwhile
    if (line.rfind("ENC ", 0) == 0 || line.rfind("ENCV ", 0) == 0) {   // the in-engine encoder, between requests and windows
        enc_command(line);
        return Flow::next;
    }
    if (line.rfind("PROBE", 0) == 0) {   // between requests, not a request (halo-probe's commands)
        std::string perr;
        if (batch_on()) perr = "PROBE: not while batch slots are decoding";
        else probe_command(line, perr);
        if (!perr.empty()) std::printf("ERR %s\n", perr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("VRAM", 0) == 0) {   // between requests, not a request
        std::string verr;
        if (batch_on()) verr = "VRAM: not while batch slots are decoding";
        else vram_command(line, verr, false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    // SLEEP / WAKE, between requests: the expert cache gives its VRAM back down to its smallest size (every
    // expert keeps a RAM copy and the slot it held is remembered), so the process can be suspended with little
    // VRAM left to save; WAKE maps the cache again and puts each expert back in its slot.  Reply: a VRAM line.
    if (line == "SLEEP" || line == "WAKE") {
        std::string verr;
        const bool down = line == "SLEEP";
        if (batch_on()) {
            verr = line + ": not while batch slots are decoding";
        } else {
            sleep_command(down, verr);
        }
        // asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading
        // then (no shed, no admission wait from it), and judges a fresh one at the wake
        if (down && verr.empty()) halo::platform::ram_guard_pause(true);
        if (!down) halo::platform::ram_guard_pause(false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("PMATCH ", 0) == 0 || line.rfind("PFREE ", 0) == 0) {   // a prompt held by handle, between requests and windows
        prompt_command(line);
        return Flow::next;
    }
    if (line.rfind("ERR_GENT ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    halo::platform::ram_guard_pause(false);   // a request without a WAKE first: the guard judges again
    admit_slot = -1;
    solo_slot = -1;
    if (line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0) {   // SGEN <slot> <max_new> ...: a GEN in that slot
        const bool simg = line.rfind("SGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (simg ? 6 : 5), &e1, 10);
        if (!slot0_solo() || bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || e1 == line.c_str() + (simg ? 6 : 5)) {
            std::printf("ERR SGEN: no such free slot or slot 0 is not the solo session\n");
            std::fflush(stdout);
            return Flow::next;
        }
        solo_slot = (int) b;
        line = std::string(simg ? "GENI" : "GEN") + e1;
    }
    if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
        const bool bimg = line.rfind("BGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
        char* e2 = nullptr;
        const long long mn = std::strtoll(e1, &e2, 10);
        if (bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
            std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", o.batch);
            std::fflush(stdout);
            return Flow::next;
        }
        admit_slot = (int) b;
        admit_max_new = mn;
        line = std::string(bimg ? "GENI 1" : "GEN 1") + e2;
    }
    between_requests(line);
    if (line == "QUIT") return Flow::quit;
    // the watchdog watches a request from here until this iteration ends, whichever way it ends
    struct BusyScope {
        BusyScope() { halo::core::progress().busy.store(true); halo::core::progress_at("request"); }
        ~BusyScope() { halo::core::progress().busy.store(false); halo::core::progress_at("idle"); }
    } busy_scope;
    const BusyClock busy(busy_s, busy_on, busy_from);
    return run_request();
}

}  // namespace halo::program::serve
