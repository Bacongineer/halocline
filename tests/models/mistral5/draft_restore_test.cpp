#include "halo/core/diag.hpp"
#include "halo/model/adapter.hpp"
#include "halo/model/flags.hpp"
#include "halo/program/options.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace halo::models::mistral5 {
std::unique_ptr<halo::model::ModelAdapter> make_adapter();
}

namespace {
bool success(const halo::model::Result& result) {
    if (!result.ok()) std::printf("FAIL: %s\n", result.message.c_str());
    return result.ok();
}

bool check_restore(const halo::model::ModelSession& session, const char* step, bool expected) {
    const float ms = session.last_restore_ms();
    const bool ok = std::isfinite(ms) && (expected ? ms > 0 : ms == 0);
    std::printf("%s: %s restore %s\n", step, expected ? "expect" : "no", ok ? "PASS" : "FAIL");
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    const auto adapter = halo::models::mistral5::make_adapter();
    char option[] = "--draft-log", path[] = "windows.log";
    char* args[] = {option, path};
    int index = 0, code = 0;
    halo::model::FlagArgs cursor(2, args, index);
    halo::program::CommonOptions options;
    if (!adapter->parse_flag(option, cursor, options, code) || code != 0 || index != 1 ||
        halo::core::diagnostics().draft_log != path) {
        std::printf("FAIL: Mistral did not consume --draft-log FILE\n");
        return 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--flags") return 0;
    const char* pack = argc == 2 ? argv[1] : std::getenv("HALO_MISTRAL5_PACK");
    if (!pack || !*pack) {
        std::printf("skip: pass a Mistral MTP pack or set HALO_MISTRAL5_PACK\n");
        return 77;
    }
    halo::model::LoadRequest load;
    load.paths = {pack};
    load.max_context = 8192;
    load.spec = 4;
    load.draft = true;
    std::unique_ptr<halo::model::LoadedModel> model;
    std::unique_ptr<halo::model::ModelSession> session;
    if (!success(adapter->load(load, model)) || !success(model->make_session(session)) ||
        !success(session->prepare())) return 1;
    if (session->max_window() != 4) {
        std::printf("FAIL: expected an active four-row drafter\n");
        return 1;
    }

    // Keep only the first row of each four-row window. Change which call consumes the pending state.
    const int32_t tokens[] = {451, 8923, 17, 3401};
    int32_t picks[4]{};
    halo::model::DecodeRequest request;
    request.tokens = tokens;
    request.n_tokens = 4;
    request.row_tokens = picks;
    if (!success(session->decode_window(request)) || !check_restore(*session, "initial", false)) return 1;
    request.pos = 1;
    if (!success(session->decode_window(request)) || !check_restore(*session, "decode", true)) return 1;
    int32_t draft = -1;
    float confidence = 0;
    int drawn = 0;
    if (!success(session->draft_begin(picks[0], 2, 1)) ||
        !success(session->draft_end(&draft, &confidence, 1, drawn)) ||
        !check_restore(*session, "draft", true)) return 1;
    if (drawn != 1 || draft < 0) {
        std::printf("FAIL: expected one draft\n");
        return 1;
    }
    request.pos = 2;
    if (!success(session->decode_window(request)) || !check_restore(*session, "already settled", false)) return 1;
    request.pos += request.n_tokens;
    if (!success(session->decode_window(request)) || !check_restore(*session, "full acceptance", false)) return 1;
    return 0;
}
