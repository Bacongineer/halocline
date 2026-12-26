#include "halo/core/checkpoint_regions.hpp"
#include "halo/core/conversation_cache.hpp"
#include "halo/model/adapter.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/options.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace halo::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}
namespace fs = std::filesystem;
using namespace halo;
using Clock = std::chrono::steady_clock;
using Session = model::ModelSession;
using Bytes = std::vector<uint8_t>;
constexpr int vocab = 262144, layers = 8, top = 2048, block = 16384;
constexpr int depths[] = {32000, 128000, 300000, 500000};
using Selection = std::array<int32_t, layers * top>;
Selection* trace = nullptr;
int layer = 0, expected = 0;

void require(bool good, const char* what) {
    if (!good) throw std::runtime_error(what);
}
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(const model::Result& r) {
    if (!r.ok()) throw std::runtime_error(r.message);
}

// Observe the actual selected indices before gather. Both cache formats use this call at these depths.
extern "C" decltype(models::mistral5::kernels::indexer_topk_ws_host) real_top
    asm("__real__ZN4halo6models8mistral57kernels20indexer_topk_ws_hostEPKfiliiiPiPvS6_");
extern "C" decltype(models::mistral5::kernels::indexer_topk_ws_host) observed_top
    asm("__wrap__ZN4halo6models8mistral57kernels20indexer_topk_ws_hostEPKfiliiiPiPvS6_");
extern "C" void observed_top(const float* scores, int rows, int64_t stride, int n, int inc, int k, int32_t* ids,
                             void* workspace, void* stream) {
    real_top(scores, rows, stride, n, inc, k, ids, workspace, stream);
    if (!trace) return;
    require(rows == 1 && n == expected && k == top && layer < layers, "selection shape");
    check(cudaMemcpyAsync(trace->data() + layer * top, ids, top * sizeof(int32_t), cudaMemcpyDeviceToHost,
                          static_cast<cudaStream_t>(stream)));
    ++layer;
}

template<class T> void read(std::istream& in, T* data, size_t count) {
    require(bool(in.read(reinterpret_cast<char*>(data), sizeof(T) * count)), "short input");
}
template<class T> void write(std::ostream& out, const T* data, size_t count) {
    require(bool(out.write(reinterpret_cast<const char*>(data), sizeof(T) * count)), "output failed");
}

struct Probe {
    std::vector<int> prompt, target;
    bool greedy;
};
std::vector<Probe> probes(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<Probe> list;
    for (int i = 0; i < 62; ++i) {
        int h[3];
        read(f, h, 3);
        require(h[0] > 8 && h[0] <= 160 && h[1] > 0 && h[1] <= 128 && h[2] == (i < 36 || i == 61), "bad case");
        Probe p{{}, {}, bool(h[2])};
        p.prompt.resize(h[0]);
        p.target.resize(h[1]);
        read(f, p.prompt.data(), p.prompt.size());
        read(f, p.target.data(), p.target.size());
        const int boundary = p.greedy ? h[0] - 3 : 5;
        require(p.prompt[boundary] == 4 && p.prompt[boundary+1] == 34 && p.prompt[boundary+2] == 35 &&
                (p.greedy || (h[0] == 72 && h[1] == 128)), "bad assistant boundary");
        list.push_back(std::move(p));
    }
    require(f.peek() == EOF && list.front().prompt == list.back().prompt, "case boundary");
    return list;
}

Bytes snapshot(Session& s, int pos) {
    core::RunningState state;
    check(s.running_state(pos, true, state));
    require(state.bytes() == s.running_bytes(), "state size");
    Bytes image(state.bytes());
    std::copy(state.head.begin(), state.head.end(), image.begin());
    size_t off = state.head.size();
    for (auto region : state.regions) {
        check(cudaMemcpyAsync(image.data() + off, region.dev, region.bytes, cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(state.stream)));
        off += region.bytes;
    }
    check(cudaStreamSynchronize(static_cast<cudaStream_t>(state.stream)));
    return image;
}
void restore(Session& s, int pos, const Bytes& image) {
    core::RunningState state;
    check(s.running_state(pos, false, state));
    require(state.bytes() == image.size(), "restore size");
    size_t off = state.head.size();
    for (auto region : state.regions) {
        check(cudaMemcpyAsync(region.dev, image.data() + off, region.bytes, cudaMemcpyHostToDevice,
                              static_cast<cudaStream_t>(state.stream)));
        off += region.bytes;
    }
    check(cudaStreamSynchronize(static_cast<cudaStream_t>(state.stream)));
    check(s.running_restored(pos, image.data()));
}

int step(Session& s, int pos, int tok, float* logits, Selection* indices) {
    int next = -1;
    model::DecodeRequest req;
    req.tokens = &tok;
    req.pos = pos;
    req.n_tokens = 1;
    req.next_token = &next;
    req.logits = logits;
    layer = 0;
    expected = pos + 1;
    trace = indices;
    check(s.decode_window(req));
    trace = nullptr;
    require(next >= 0 && next < vocab && (!indices || layer == layers), "missing pick or selection");
    if (logits) require(std::isfinite(logits[next]), "nonfinite logit");
    return next;
}
void prefill(Session& s, int pos, const int* ids, int n) {
    model::PrefillRequest req;
    req.pos = pos;
    req.tokens = ids;
    req.n_tokens = req.total_tokens = n;
    check(s.prefill_chunk(req));
    s.end_prompt();
}

// Positional cells below the branch point are immutable. Only the recurrent state needs a rewind between probes.
void query(Session& s, const Probe& p, int depth, const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    const int prompt = int(p.prompt.size());
    for (int j = 0; j < prompt - 1; ++j) step(s, depth + j, p.prompt[j], nullptr, nullptr);
    std::vector<float> logits(vocab);
    Selection indices;
    int next = 0;
    for (int j = 0; j < (p.greedy ? 1 : int(p.target.size())); ++j) {
        next = step(s, depth + prompt - 1 + j, j ? p.target[j-1] : p.prompt.back(), logits.data(), &indices);
        write(f, &next, 1);
        write(f, indices.data(), indices.size());
        write(f, logits.data(), logits.size());
    }
    if (p.greedy) {
        for (int i = 1; i < 64 && next != 2; ++i) {
            next = step(s, depth + prompt - 1 + i, next, nullptr, nullptr);
            write(f, &next, 1);
        }
    }
    f.close();
    require(bool(f), "probe close");
}

// A lease boundary includes an exact one-token replay check. No branch tokens enter the next depth.
void checkpoint(Session& s, const fs::path& file, int pos, bool save, bool fp8) {
    std::fstream f(file, std::ios::binary | (save ? std::ios::out : std::ios::in));
    auto transfer = [&](auto* data, size_t count) {
        if (save) write(f, data, count);
        else read(f, data, count);
    };
    int marker[] = {pos, int(fp8)};
    transfer(marker, 2);
    require(marker[0] == pos && marker[1] == int(fp8), "wrong checkpoint");
    Bytes state = save ? snapshot(s, pos) : Bytes(s.running_bytes());
    transfer(state.data(), state.size());
    std::vector<core::ConversationKv> kv;
    if (save) check(s.save_cells(kv, pos));
    else kv.resize(layers);
    require(kv.size() == layers, "checkpoint layers");
    for (auto& c : kv) {
        transfer(&c.format, 1);
        for (auto* field : {&c.cells, &c.heads, &c.head_dim, &c.page_size, &c.pooled_rows, &c.idx_dim}) transfer(field, 1);
        require(c.cells == pos && c.heads == 1 && c.head_dim == 256 && c.idx_dim == 128 && c.page_size == 1 &&
                !c.pooled_rows && c.v_scale.empty() && c.pooled.empty(), "cell geometry");
        auto cells = [&](auto& buf, size_t width) {
            const size_t size = size_t(pos) * width;
            if (!save) buf.resize_for_overwrite(size);
            require(buf.size() == size && buf.visit(0, size, [&](uint8_t* data, size_t n, size_t) {
                transfer(data, n);
                return true;
            }), "cell transfer");
        };
        cells(c.k, fp8 ? 528 : 512);
        cells(c.v, fp8 ? 0 : 512);
        cells(c.k_scale, fp8 ? 132 : 256);
    }
    if (!save) {
        check(s.restore_cells(kv, pos));
        restore(s, pos, state);
    }
    kv.clear();
    std::vector<float> logits(vocab);
    Selection sel;
    step(s, pos, 1327, logits.data(), &sel);
    if (save) {
        write(f, logits.data(), logits.size());
        write(f, sel.data(), sel.size());
    } else {
        std::vector<float> ref(vocab);
        Selection expected_ids;
        read(f, ref.data(), ref.size());
        read(f, expected_ids.data(), expected_ids.size());
        require(f.peek() == EOF && expected_ids == sel && !std::memcmp(ref.data(), logits.data(), vocab * 4), "resume parity");
        f.clear();
        restore(s, pos, state);
    }
    f.close();
    require(bool(f), "checkpoint close");
}

int main(int argc, char** argv) try {
    require(argc == 10, "usage: quality PACK PROFILE INPUT OUTPUT KV INDEX POSITION CASE SECONDS");
    const auto start = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
    const fs::path input = argv[3], output = argv[4];
    const std::string kv = argv[5];
    int index = std::stoi(argv[6]), pos = std::stoi(argv[7]), job = std::stoi(argv[8]);
    const int budget = std::stoi(argv[9]);
    require((kv == "bf16" || kv == "fp8") && index >= 0 && index < 4 && pos >= 0 && pos <= depths[index] &&
            job >= 0 && job <= 61 && (!job || pos == depths[index]) && budget <= 215, "arguments");
    std::ifstream source(input / "prefix.bin", std::ios::binary);
    std::vector<int> ids(depths[3]);
    read(source, ids.data(), ids.size());
    require(ids[0] == 1 && source.peek() == EOF && std::all_of(ids.begin(), ids.end(), [](int i) {
        return i >= 0 && i < vocab;
    }), "bad prefix");
    std::array<std::vector<Probe>, 4> inputs;
    for (int i = 0; i < 4; ++i) inputs[i] = probes(input / (std::to_string(depths[i]) + ".bin"));
    if (budget == 0) {
        std::cout << "checked 500000 tokens and 248 branches\n";
        return 0;
    }
    require(budget > 0, "budget");
    check(cudaSetDevice(0));
    auto adapter = models::mistral5::make_adapter();
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.expert_profile = argv[2];
    req.max_context = 501024;
    req.expert_cache = 5400;
    req.kv = kv;
    req.kv_resident = 5120;
    req.resident_headroom = 0;
    req.resident_cpu_experts = req.resident_pin = req.mmap_experts = true;
    req.adapt_swaps = 0;
    req.prefill_given = true;
    req.prefill_chunk = block;
    req.prefill_cpu_share = 0.70;
    req.vision_weights = "on-demand";
    auto options = std::make_shared<models::mistral5::LoadOptions>();
    options->diag_no_gdp_graphs = true;
    req.model_options = options;
    std::unique_ptr<model::LoadedModel> loaded;
    std::unique_ptr<Session> session;
    check(adapter->load(req, loaded));
    check(loaded->make_session(session));
    check(session->prepare());
    Session& s = *session;
    require(s.max_window() == 1 && s.parks_cells(), "quality mode");
    auto cache = [&](int i, int p, int j) { return output / ("state-" + std::to_string(i) + "-" + std::to_string(p) + "-" + std::to_string(j)); };
    if (pos) checkpoint(s, cache(index, pos, job), pos, false, kv == "fp8");
    std::cout << "ready " << kv << ' ' << index << ' ' << pos << ' ' << job << ' ' << elapsed() << std::endl;
    auto pause = [&] {
        const auto path = cache(index, pos, job);
        require(!fs::exists(path), "checkpoint collision");
        checkpoint(s, path, pos, true, kv == "fp8");
        std::cout << "pause " << index << ' ' << pos << ' ' << job << ' ' << elapsed() << std::endl;
    };
    for (; index < 4; ++index) {
        const int depth = depths[index];
        while (pos < depth) {
            const int n = std::min(block, depth-pos);
            prefill(s, pos, ids.data() + pos, n);
            pos += n;
            std::cout << "prefix " << pos << ' ' << n << ' ' << elapsed() << std::endl;
            // Match the reference lease boundaries even when the other cache prefills faster.
            if (pos == 259072 || pos == 447456 || elapsed() >= budget) { pause(); return 0; }
        }
        Bytes state = snapshot(s, depth);
        for (; job < int(inputs[index].size()); ++job) {
            const auto file = output / (std::to_string(depth) + "-" + std::to_string(job) + ".bin");
            require(!fs::exists(file), "probe collision");
            query(s, inputs[index][job], depth, file);
            restore(s, depth, state);
            if (job % 6 == 0 || job == 61) std::cout << "probe " << depth << ' ' << job << ' ' << elapsed() << std::endl;
            if (elapsed() >= budget && job < 61) { ++job; pause(); return 0; }
        }
        job = 0;
        std::cout << "depth " << depth << ' ' << elapsed() << std::endl;
    }
    std::cout << "complete 4 500000 0 " << elapsed() << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "QUALITY ERROR: " << e.what() << '\n';
    return 1;
}
