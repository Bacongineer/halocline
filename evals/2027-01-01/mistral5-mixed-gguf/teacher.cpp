// Dump only scored rows. A prompt at position zero starts a new sequence.
#include "halo/model/adapter.hpp"
#include "halo/models/mistral5/options.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace halo::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

using namespace halo;

void check(const model::Result& r) {
    if (!r.ok()) throw std::runtime_error(r.message);
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("expected pack, profile, IDs and output");
    constexpr int vocab = 262144, width = 128, first = width / 2, chunks = 50;
    std::vector<int32_t> ids(chunks * width);
    std::ifstream input(argv[3], std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(ids.data()), sizeof(int32_t) * ids.size()) || input.peek() != EOF ||
        !std::all_of(ids.begin(), ids.end(), [](int i) { return i >= 0 && i < vocab; }))
        throw std::runtime_error("invalid chunk input");
    for (int i = 0; i < chunks; ++i)
        if (ids[i * width] != 1) throw std::runtime_error("missing BOS");
    if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("no CUDA device");
    auto adapter = models::mistral5::make_adapter();
    model::LoadRequest request;
    request.paths = {argv[1]};
    request.expert_profile = argv[2];
    request.max_context = 4096;
    request.expert_cache = 3600;
    request.kv = "bf16";
    request.resident_headroom = 0;
    request.resident_cpu_experts = request.resident_pin = request.mmap_experts = true;
    request.adapt_swaps = request.spec = 0;
    request.prefill_given = true;
    request.prefill_chunk = 2048;
    request.vision_weights = "on-demand";
    // The adapter maps --trunk bf16 to runtime_bf16x=0 and runtime_mxfp8=false.
    request.model_options = std::make_shared<models::mistral5::LoadOptions>();
    std::unique_ptr<model::LoadedModel> loaded;
    std::unique_ptr<model::ModelSession> session;
    check(adapter->load(request, loaded));
    check(loaded->make_session(session));
    check(session->prepare());
    if (session->max_window() != 1) throw std::runtime_error("expected single-token decode");
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(argv[4], std::ios::binary);
    std::vector<float> row(vocab);
    for (int i = 0; i < chunks; ++i) {
        const auto* tokens = ids.data() + i * width;
        model::PrefillRequest prompt;
        prompt.tokens = tokens;
        prompt.pos = 0;
        prompt.n_tokens = prompt.total_tokens = first;
        check(session->prefill_chunk(prompt));
        session->end_prompt();
        for (int j = first; j < width - 1; ++j) {
            model::DecodeRequest decode;
            decode.tokens = tokens + j;
            decode.pos = j;
            decode.n_tokens = 1;
            int32_t top = -1;
            decode.next_token = &top;
            decode.logits = row.data();
            check(session->decode_window(decode));
            if (top < 0 || top >= vocab || !std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }) ||
                row[top] != *std::max_element(row.begin(), row.end())) throw std::runtime_error("invalid teacher row");
            output.write(reinterpret_cast<const char*>(row.data()), sizeof(float) * row.size());
        }
        std::cout << "chunk " << i << " complete" << std::endl;
    }
    output.close();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
