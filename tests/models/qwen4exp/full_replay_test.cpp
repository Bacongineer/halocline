// Run the real startup and capture path without a card. An empty weight table stops the first
// pre graph before any kernel launch. Replay of an empty graph set would fail elsewhere.
#include "models/qwen4exp/load/context.hpp"

#include <cstdio>

namespace {
int stream_tag, graph_tag;
int created, begun, ended, streams_freed, graphs_freed;
bool fail_begin;
}

extern "C" cudaError_t __wrap_cudaStreamCreate(cudaStream_t* stream) {
    ++created;
    *stream = reinterpret_cast<cudaStream_t>(&stream_tag);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) {
    ++begun;
    return fail_begin ? cudaErrorInvalidValue : cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph) {
    ++ended;
    *graph = reinterpret_cast<cudaGraph_t>(&graph_tag);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t stream) {
    if (stream == reinterpret_cast<cudaStream_t>(&stream_tag)) ++streams_freed;
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGraphDestroy(cudaGraph_t graph) {
    if (graph == reinterpret_cast<cudaGraph_t>(&graph_tag)) ++graphs_freed;
    return cudaSuccess;
}

int main() {
    namespace q = halo::models::qwen4exp;
    q::Options o;
    o.tokens = {42};
    o.expert_cache = 0;
    o.gpu_only_full = true;
    halo::core::ModelGeometry g;
    g.n_layers = g.qsa_interval = 1;
    halo::core::SessionState ss;
    halo::core::QsaState state;
    ss.qsa_states = &state;
    halo::core::Doorbell db;
    ss.db = &db;
    halo::core::WeightTable weights;
    halo::core::ExpertCache cache;
    halo::core::NativeHead head;
    halo::core::ExpertSource* source = nullptr;
    std::vector<std::pair<int32_t, int32_t>> profile;
    std::string err;
    const int64_t vocab = 128;
    float part = 0, logits[vocab]{};
    float* parts = &part;
    void* stream = &ss;
    q::generate::Context c;
    c.o = &o;
    c.err = &err;
    c.g = &g;
    c.K = &g.n_expert_used;
    c.profile = &profile;
    c.wt = &weights;
    c.ss = &ss;
    c.main_cs = &stream;
    c.db = &db;
    c.d_parts = &parts;
    c.native_head = &head;
    c.n_vocab = &vocab;
    c.d_logits = logits;
    c.srcp = &source;
    c.xcache = &cache;

    if (q::generate::token_path(c) != 1 || begun != 1 ||
        err != "session_capture: pre layer 0: blk.0.hc_attn_{norm,down,up,inject}.weight is missing") {
        std::fprintf(stderr, "expected capture before replay, got %d begins: %s\n", begun, err.c_str());
        return 1;
    }
    if (ended != 1 || graphs_freed != 1 || streams_freed != 1) return 2;
    fail_begin = true;
    if (q::generate::token_path(c) != 1 || err != "session_capture: begin failed at layer 0" ||
        begun != 2 || ended != 1 || graphs_freed != 1 || streams_freed != 2) return 3;

    o.no_pool = true;
    for (bool* flag : {&o.no_capture, &o.graph_only, &o.gpu_stages}) {
        *flag = true;
        if (q::generate::token_path(c) != 2 || created != 2) return 4;
        *flag = false;
    }
    return 0;
}
