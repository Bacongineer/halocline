// src/models/mistral5/model.cpp - Mistral 5 Nano (95B-A7B-Preview) text sessions in Halocline.
//
// The trunk is BF16 as stored and routed experts are MXFP4 as stored.  This first build runs one
// token per window, processes prompts one token at a time, and reads the selected expert blobs from
// the mapped experts section.  The math follows the Mistral vLLM reference layer by layer.
#include "model.hpp"
#include "vision.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/core/model_file.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/elementwise.hpp"
#include "halo/kernels/logprobs.hpp"
#include "halo/kernels/sampler.hpp"
#include "halo/log.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/platform/mapped_file.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace halo::models::mistral5 {
namespace hk = ::halo::kernels;
using model::Result;
namespace {

constexpr int kH = 3072;
constexpr int kVocab = 262144;
constexpr int kBlocks = 40;
constexpr int kGdpLayers = 32;
constexpr int kSparseLayers = 8;
constexpr int kMoeLayers = 28;
constexpr int kDenseLayers = 4;
constexpr int kMoeLatent = 768;
constexpr int kMoeHidden = 4096;
constexpr int kDenseHidden = 12288;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kGdpHeads = 24;
constexpr int kGdpK = 128;
constexpr int kGdpV = 64;
constexpr int kHouse = 3;
constexpr int kConvCh = 16896;  // 3072 + 9216 + 4608
constexpr int kSparseHeads = 16;
constexpr int kSparseHeadDim = 256;
constexpr int kSparseTopK = 2048;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr float kEps = 1e-5f;
constexpr float kIdxEps = 1e-6f;
constexpr float kIdxScale = 0.044194173824159216f;  // 128^-0.5 * 4^-0.5
constexpr float kRoutedScale = 3.16f;
constexpr float kMaxForget = 0.1f;
constexpr uint64_t kBlobBytes = 3342336;
constexpr const char* kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

struct LayerW {
    int mixer_kind = 0;  // 0 GDP, 1 sparse MQA
    int ffn_kind = 0;    // 0 none, 1 dense, 2 MoE
    int moe_index = -1;
    int sparse_index = -1;
    int gdp_index = -1;

    const uint16_t *attn_norm = nullptr, *attn_read = nullptr, *attn_write = nullptr, *attn_ret = nullptr;

    const uint16_t *gdp_wq = nullptr, *gdp_wk = nullptr, *gdp_wv = nullptr, *gdp_wo_gate = nullptr, *gdp_wo = nullptr;
    const uint16_t *gdp_qconv = nullptr, *gdp_kconv = nullptr, *gdp_vconv = nullptr;
    const uint16_t *gdp_wdecay = nullptr, *gdp_wbeta = nullptr, *gdp_alog = nullptr, *gdp_dtbias = nullptr,
                   *gdp_onorm = nullptr;

    const uint16_t *sa_wq = nullptr, *sa_wk = nullptr, *sa_wv = nullptr, *sa_wo = nullptr;
    const uint16_t *idx_qin_w = nullptr, *idx_qin_b = nullptr, *idx_wqb = nullptr, *idx_wk = nullptr,
                   *idx_wproj = nullptr, *idx_kn_w = nullptr, *idx_kn_b = nullptr;

    const uint16_t *ffn_norm = nullptr, *ffn_read = nullptr, *ffn_write = nullptr, *ffn_ret = nullptr;
    const uint16_t *dense_w1 = nullptr, *dense_w2 = nullptr;
    const uint16_t *moe_gate = nullptr, *moe_down = nullptr, *moe_up = nullptr, *moe_rnorm = nullptr;
    const uint16_t *moe_shared_w1 = nullptr, *moe_shared_w2 = nullptr;
    const uint16_t *shortcut_read = nullptr, *shortcut_norm = nullptr;
    const float* router_bias = nullptr;
    std::vector<float> router_bias_host;
};

}  // namespace

struct Model {
    std::string path;
    uint8_t* weights_base = nullptr;
    uint64_t weights_bytes = 0;
    std::map<std::string, TensorInfo> infos;
    std::map<std::string, void*> ptrs;
    uint8_t* expert_map_raw = nullptr;
    std::vector<LayerW> layers;
    const uint16_t* tok_emb = nullptr;
    const uint16_t* out_head = nullptr;
    const uint16_t* final_norm = nullptr;
    const uint16_t* final_read = nullptr;
    uint64_t experts_bytes = 0;
    uint64_t experts_file_offset = 0;
    int expert_layers = kMoeLayers;
    bool experts_pinned = false;
    std::unique_ptr<vision::Encoder> vision;
    // MXFP8 trunk matrices: the handle returned by mat() is the E4M3 code pointer, mapped to its UE8M0 scales.
    mutable std::unordered_map<const uint16_t*, const uint8_t*> mx_scales;

    ~Model() {
        if (expert_map_raw != nullptr) {
            if (experts_pinned) cudaHostUnregister(expert_map_raw);
            munmap(expert_map_raw, (size_t) experts_bytes);
            expert_map_raw = nullptr;
        }
        if (weights_base != nullptr) {
            cudaFree(weights_base);
            weights_base = nullptr;
        }
    }

    const void* raw(const std::string& name) const {
        auto it = ptrs.find(name);
        if (it == ptrs.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        return it->second;
    }

    const uint16_t* bf16(const std::string& name, int64_t elements = 0) const {
        auto it = infos.find(name);
        if (it == infos.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        const TensorInfo& t = it->second;
        if (t.type != 30) throw std::runtime_error("mistral5: " + name + " is not BF16");
        if (elements > 0 && (int64_t) t.elements() != elements)
            throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) + " values, expected " +
                                     std::to_string(elements));
        return (const uint16_t*) ptrs.at(name);
    }

    // A projection weight: BF16 (as stored) or MXFP8 block-32 (type 44 codes + type 24 UE8M0 scale tensor).
    // For MXFP8 the returned pointer is an opaque handle (the code pointer) that proj() recognises.
    const uint16_t* mat(const std::string& name, int64_t elements = 0) const {
        auto it = infos.find(name);
        if (it == infos.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        const TensorInfo& t = it->second;
        if (t.type != 44) return bf16(name, elements);
        if (elements > 0 && (int64_t) t.elements() != elements)
            throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) + " values, expected " +
                                     std::to_string(elements));
        if (t.shape.size() != 2 || t.elements() % 32 != 0)
            throw std::runtime_error("mistral5: " + name + " is not an MXFP8 block-32 matrix");
        if (name.size() < 8 || name.compare(name.size() - 7, 7, ".weight") != 0)
            throw std::runtime_error("mistral5: MXFP8 tensor " + name + " is not a .weight");
        const std::string qn = name.substr(0, name.size() - 7) + ".qscale_weight";
        auto qi = infos.find(qn);
        if (qi == infos.end() || qi->second.type != 24 ||
            (int64_t) qi->second.elements() != (int64_t) t.elements() / 32)
            throw std::runtime_error("mistral5: " + name + " has no matching UE8M0 scale tensor " + qn);
        const uint8_t* codes = (const uint8_t*) ptrs.at(name);
        mx_scales[reinterpret_cast<const uint16_t*>(codes)] = (const uint8_t*) ptrs.at(qn);
        return reinterpret_cast<const uint16_t*>(codes);
    }

    const float* f32(const std::string& name, int64_t elements = 0) const {
        auto it = infos.find(name);
        if (it == infos.end()) throw std::runtime_error("mistral5: the pack has no " + name);
        const TensorInfo& t = it->second;
        if (t.type != 0) throw std::runtime_error("mistral5: " + name + " is not F32");
        if (elements > 0 && (int64_t) t.elements() != elements)
            throw std::runtime_error("mistral5: " + name + " has " + std::to_string(t.elements()) + " values, expected " +
                                     std::to_string(elements));
        return (const float*) ptrs.at(name);
    }

    const uint8_t* expert_blob(int moe_index, int expert) const {
        if (moe_index < 0 || moe_index >= expert_layers || expert < 0 || expert >= kExperts)
            throw std::runtime_error("mistral5: expert index out of range");
        const uint64_t off = ((uint64_t) moe_index * kExperts + (uint64_t) expert) * kBlobBytes;
        if (off + kBlobBytes > experts_bytes) throw std::runtime_error("mistral5: experts section is too short");
        return expert_map_raw + off;
    }
};

namespace {

bool skipped_weight(const std::string& n) {
    static const char* const skips[] = {"vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm"};
    for (const char* s : skips)
        if (n.rfind(s, 0) == 0) return true;
    if (n.find(".qscale_weight") != std::string::npos) return true;
    if (n.find("image_tokens_fake_quantizer") != std::string::npos) return true;
    if (n.find(".experts.") != std::string::npos) return true;
    if (n.rfind("mtp_layers.0.experts.", 0) == 0) return true;
    return false;
}

std::vector<LayerW> load_layers(const Model& m) {
    std::vector<LayerW> out;
    const std::string pat = kPattern;
    int sub = 0, moe = 0, sparse = 0, gdp = 0;
    while (sub < (int) pat.size()) {
        LayerW b;
        const char mixer = pat[(size_t) sub];
        const std::string p = "layers." + std::to_string(sub) + ".";
        b.attn_norm = m.bf16(p + "attention_norm.weight", kH);
        b.attn_read = m.bf16(p + "attention_connection.reader.read_logit", 3);
        b.attn_write = m.bf16(p + "attention_connection.writer.write_logit", 3);
        b.attn_ret = m.bf16(p + "attention_connection.writer.discount.retention_logit", 3);
        if (mixer == 'M') {
            b.mixer_kind = 0;
            b.gdp_index = gdp++;
            b.gdp_wq = m.bf16(p + "attention.wq.weight", (int64_t) kH * kH);
            b.gdp_wk = m.bf16(p + "attention.wk.weight", (int64_t) 24 * 3 * 128 * kH);
            b.gdp_wv = m.bf16(p + "attention.wv.weight", (int64_t) 24 * 3 * 64 * kH);
            b.gdp_wo_gate = m.bf16(p + "attention.wo_gate.weight", (int64_t) 1536 * kH);
            b.gdp_wo = m.bf16(p + "attention.wo.weight", (int64_t) kH * 1536);
            b.gdp_qconv = m.bf16(p + "attention.q_conv1d.weight", (int64_t) 3072 * 4);
            b.gdp_kconv = m.bf16(p + "attention.k_conv1d.weight", (int64_t) 9216 * 4);
            b.gdp_vconv = m.bf16(p + "attention.v_conv1d.weight", (int64_t) 4608 * 4);
            b.gdp_wdecay = m.bf16(p + "attention.w_decay.weight", 24LL * kH);
            b.gdp_wbeta = m.bf16(p + "attention.w_beta.weight", 72LL * kH);
            b.gdp_alog = m.bf16(p + "attention.decay.A_log", 24);
            b.gdp_dtbias = m.bf16(p + "attention.decay.dt_bias", 24);
            b.gdp_onorm = m.bf16(p + "attention.o_norm.weight", 1536);
        } else if (mixer == '*') {
            b.mixer_kind = 1;
            b.sparse_index = sparse++;
            b.sa_wq = m.mat(p + "attention.wq.weight", (int64_t) 4096 * kH);
            b.sa_wk = m.mat(p + "attention.wk.weight", (int64_t) 256 * kH);
            b.sa_wv = m.mat(p + "attention.wv.weight", (int64_t) 256 * kH);
            b.sa_wo = m.mat(p + "attention.wo.weight", (int64_t) kH * 4096);
            b.idx_qin_w = m.bf16(p + "attention.indexer.q_input_norm.weight", kH);
            b.idx_qin_b = m.bf16(p + "attention.indexer.q_input_norm.bias", kH);
            b.idx_wqb = m.mat(p + "attention.indexer.wq_b.weight", (int64_t) 512 * kH);
            b.idx_wk = m.bf16(p + "attention.indexer.wk.weight", (int64_t) 128 * kH);
            b.idx_wproj = m.bf16(p + "attention.indexer.weights_proj.weight", 4LL * kH);
            b.idx_kn_w = m.bf16(p + "attention.indexer.k_norm.weight", 128);
            b.idx_kn_b = m.bf16(p + "attention.indexer.k_norm.bias", 128);
        } else {
            throw std::runtime_error("mistral5: bad pattern symbol");
        }
        if (sub + 1 < (int) pat.size() && (pat[(size_t) sub + 1] == '-' || pat[(size_t) sub + 1] == 'E')) {
            const bool moe_ffn = pat[(size_t) sub + 1] == 'E';
            const std::string fp = moe_ffn ? p : "layers." + std::to_string(sub + 1) + ".";
            b.ffn_norm = m.bf16(fp + "ffn_norm.weight", kH);
            b.ffn_read = m.bf16(fp + "ffn_connection.reader.read_logit", 3);
            b.ffn_write = m.bf16(fp + "ffn_connection.writer.write_logit", 3);
            b.ffn_ret = m.bf16(fp + "ffn_connection.writer.discount.retention_logit", 3);
            if (moe_ffn) {
                b.ffn_kind = 2;
                b.moe_index = moe++;
                b.shortcut_read = m.bf16(fp + "shortcut_moe_reader.read_logit", 3);
                b.shortcut_norm = m.bf16(fp + "shortcut_moe_pre_norm.weight", kH);
                b.moe_gate = m.bf16(fp + "gate.weight", (int64_t) kExperts * kH);
                b.router_bias = m.f32(fp + "router_biases", kExperts);
                b.router_bias_host.resize(kExperts);
                b.moe_down = m.bf16(fp + "routed_expert_down_proj.weight", (int64_t) kMoeLatent * kH);
                b.moe_up = m.bf16(fp + "routed_expert_up_proj.weight", (int64_t) kH * kMoeLatent);
                b.moe_rnorm = m.bf16(fp + "routed_expert_norm.weight", kMoeLatent);
                b.moe_shared_w1 = m.mat(fp + "shared_experts.w1.weight", (int64_t) kMoeHidden * kH);
                b.moe_shared_w2 = m.mat(fp + "shared_experts.w2.weight", (int64_t) kH * kMoeHidden);
            } else {
                b.ffn_kind = 1;
                b.dense_w1 = m.mat(fp + "ffn.ffn.w1.weight", (int64_t) kDenseHidden * kH);
                b.dense_w2 = m.mat(fp + "ffn.ffn.w2.weight", (int64_t) kH * kDenseHidden);
            }
            sub += 2;
        } else {
            sub += 1;
        }
        out.push_back(b);
    }
    if ((int) out.size() != kBlocks || gdp != kGdpLayers || sparse != kSparseLayers || moe != kMoeLayers) {
        throw std::runtime_error("mistral5: the layer pattern does not match the model geometry");
    }
    return out;
}

std::shared_ptr<Model> build_model(const std::string& path, std::string& err) {
    auto m = std::make_shared<Model>();
    m->path = path;
    core::ModelFile mf;
    if (!mf.open(path, err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) {
        err = "mistral5: " + err;
        return nullptr;
    }
    const core::ModelFile::Section* es = mf.find("experts");
    if (es == nullptr) {
        err = "mistral5: the pack has no experts section";
        return nullptr;
    }
    {
        const int efd = ::open(path.c_str(), O_RDONLY);
        if (efd < 0) {
            err = "mistral5: cannot open " + path + " for the experts mapping";
            return nullptr;
        }
        void* mp = ::mmap(nullptr, (size_t) es->bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, efd, (off_t) es->offset);
        ::close(efd);
        if (mp == MAP_FAILED) {
            err = "mistral5: cannot map the experts section";
            return nullptr;
        }
        m->expert_map_raw = (uint8_t*) mp;
    }
    m->experts_bytes = es->bytes;
    m->experts_file_offset = es->offset;
    if (m->experts_bytes < (uint64_t) kMoeLayers * kExperts * kBlobBytes) {
        err = "mistral5: the experts section is too short";
        return nullptr;
    }
    GgufFile gg(path);
    // MXFP8 trunk: type 44 .weight tensors carry a companion type 24 .qscale_weight UE8M0 tensor.
    std::map<std::string, uint32_t> gtypes;
    for (const TensorInfo& t : gg.tensors()) gtypes[t.name] = t.type;
    auto mx_scale_name = [](const std::string& weight_name, std::string& out) -> bool {
        if (weight_name.size() < 8 || weight_name.compare(weight_name.size() - 7, 7, ".weight") != 0) return false;
        out = weight_name.substr(0, weight_name.size() - 7) + ".qscale_weight";
        return true;
    };
    for (const TensorInfo& t : gg.tensors()) {
        if (t.type == 44) {
            std::string qn;
            if (!mx_scale_name(t.name, qn) || t.shape.size() != 2 || t.elements() % 32 != 0 ||
                gtypes.count(qn) == 0 || gtypes[qn] != 24) {
                err = "mistral5: MXFP8 tensor " + t.name + " has no valid block-32 scale tensor";
                return nullptr;
            }
        }
    }
    for (const TensorInfo& t : gg.tensors()) {
        if (t.type == 44) {
            // kept with its scales below
        } else if (t.type == 24) {
            std::string wn;
            if (t.name.size() < 15 || t.name.compare(t.name.size() - 14, 14, ".qscale_weight") != 0) continue;
            wn = t.name.substr(0, t.name.size() - 14) + ".weight";
            if (gtypes.count(wn) == 0 || gtypes[wn] != 44) continue;   // a plain BF16/F32 pack: skip
        } else if (skipped_weight(t.name)) {
            continue;
        }
        m->infos[t.name] = t;
    }
    uint64_t total = 0;
    for (const auto& [name, t] : m->infos) {
        const bool mx_pair = t.type == 44 || (t.type == 24 && name.size() >= 14 &&
                                              name.compare(name.size() - 14, 14, ".qscale_weight") == 0);
        if (t.type != 30 && t.type != 0 && !mx_pair) {
            err = "mistral5: unsupported kept tensor type for " + name;
            return nullptr;
        }
        const uint64_t bytes = tensor_payload_bytes(t);
        if (bytes == 0) {
            err = "mistral5: bad tensor shape for " + name;
            return nullptr;
        }
        total = (total + 255) & ~uint64_t(255);
        m->ptrs[name] = nullptr;  // filled below
        total += bytes;
    }
    if (total == 0) {
        err = "mistral5: no weights in the pack";
        return nullptr;
    }
    if (cudaMalloc((void**) &m->weights_base, total) != cudaSuccess) {
        err = std::string("mistral5: out of device memory for ") + std::to_string(total >> 20) + " MiB of weights: " +
              cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    m->weights_bytes = total;
    uint64_t at = 0;
    for (auto& [name, t] : m->infos) {
        at = (at + 255) & ~uint64_t(255);
        m->ptrs[name] = m->weights_base + at;
        const uint64_t bytes = tensor_payload_bytes(t);
        if (cudaMemcpy(m->weights_base + at, gg.tensor_data(t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "mistral5: uploading " + name + " failed: " + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        at += bytes;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("mistral5: weight upload failed: ") + cudaGetErrorString(cudaGetLastError());
        return nullptr;
    }
    try {
        m->tok_emb = m->bf16("tok_embeddings.weight", (int64_t) kVocab * kH);
        m->out_head = m->bf16("output.weight", (int64_t) kVocab * kH);
        m->final_norm = m->bf16("norm.weight", kH);
        m->final_read = m->bf16("wide_residual_readout.read_logit", 3);
        m->layers = load_layers(*m);
        for (LayerW& b : m->layers) {
            if (b.ffn_kind == 2) {
                if (cudaMemcpy(b.router_bias_host.data(), b.router_bias, (size_t) kExperts * sizeof(float), cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    err = std::string("mistral5: reading router biases failed: ") + cudaGetErrorString(cudaGetLastError());
                    return nullptr;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
    const char* pin_env = std::getenv("HALO_MISTRAL_PIN_EXPERTS");
    const bool want_pin = pin_env != nullptr && std::strcmp(pin_env, "1") == 0;
    if (want_pin) {
        const auto t0 = std::chrono::steady_clock::now();
        halo::log::info("halo mistral5", "populating mapped experts for pinning");
        const int pr = ::madvise(m->expert_map_raw, (size_t) m->experts_bytes, MADV_POPULATE_READ);
        halo::log::info("halo mistral5", "populate result %d in %.1f s", pr,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (pr != 0) {
            const size_t page = (size_t) ::sysconf(_SC_PAGESIZE);
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; off < m->experts_bytes; off += page) sink ^= m->expert_map_raw[off];
            (void) sink;
        }
        bool all = true;
        uint64_t off = 0;
        const uint64_t chunk = 2ull << 30;
        halo::log::info("halo mistral5", "registering mapped experts");
        while (off < m->experts_bytes) {
            const uint64_t n = std::min(chunk, m->experts_bytes - off);
            const cudaError_t e = cudaHostRegister(m->expert_map_raw + off, (size_t) n, cudaHostRegisterPortable);
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                halo::log::warn("halo mistral5", "cudaHostRegister of mapped experts failed at %llu MiB: %s",
                                (unsigned long long) (off >> 20), cudaGetErrorString(e));
                all = false;
                break;
            }
            off += n;
            if ((off >> 30) % 8 == 0)
                halo::log::info("halo mistral5", "  registered %llu GiB in %.1f s", (unsigned long long) (off >> 30),
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        if (all) {
            m->experts_pinned = true;
            halo::log::info("halo mistral5", "experts mapped and pinned in %.1f s (%.2f GiB)",
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                            (double) m->experts_bytes / 1073741824.0);
        } else {
            uint64_t u = 0;
            while (u < off) {
                const uint64_t n = std::min(chunk, off - u);
                cudaHostUnregister(m->expert_map_raw + u);
                u += n;
            }
            halo::log::warn("halo mistral5", "experts stay unpinned; copies use the staging buffer");
        }
    }
    halo::log::info("halo mistral5", "%zu tensors, %.2f GiB on the GPU; experts %.2f GiB (%s)", m->infos.size(),
                    (double) m->weights_bytes / 1073741824.0, (double) m->experts_bytes / 1073741824.0,
                    m->experts_pinned ? "pinned page cache" : "mapped file");
    return m;
}

// ------------------------------- session -------------------------------

struct Tok {
    int32_t id;
    float p;
};

void top_k_scores(const float* scores, int n, int k, std::vector<int32_t>& out) {
    k = std::min(k, n);
    std::vector<int32_t> idx((size_t) n);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    };
    if (k < n) std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp);
    std::sort(idx.begin(), idx.begin() + k, cmp);
    out.assign(idx.begin(), idx.begin() + k);
}

class Session final : public model::ModelSession {
public:
    Session(std::shared_ptr<Model> m, int64_t max_context) : m_(std::move(m)), max_ctx_(max_context) {}
    ~Session() override {
        if (std::getenv("HALO_MISTRAL_TIMING") != nullptr && timing_tokens_ > 0) {
            const double n = (double) timing_tokens_;
            std::fprintf(stderr, "mistral5 timing: tokens=%.0f total=%.1f ms/tok | sparse_sync=%.1f router_sync=%.1f host_copy=%.1f launch/other=%.1f\n",
                         n, timing_total_ms_ / n, timing_sparse_sync_ms_ / n, timing_router_sync_ms_ / n, timing_host_copy_ms_ / n,
                         (timing_total_ms_ - timing_sparse_sync_ms_ - timing_router_sync_ms_ - timing_host_copy_ms_) / n);
        }
        if (stream_) cudaStreamDestroy(stream_);
        for (void* p : owned_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
    }

    bool init(std::string& err) {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mistral5: cannot create a CUDA stream";
            return false;
        }
        const size_t kv_per_layer = (size_t) max_ctx_ * kSparseHeadDim * 2;  // K then V, uint16 elements
        auto alloc = [&](size_t bytes, void** out) -> bool {
            if (cudaMalloc(out, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            owned_.push_back(*out);
            return true;
        };
        auto pin = [&](size_t bytes, void** out) -> bool {
            if (cudaHostAlloc(out, bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            pinned_.push_back(*out);
            return true;
        };
        auto A = [&](size_t count, size_t elem, auto& ptr) {
            void* v = nullptr;
            if (!alloc(count * elem, &v)) return false;
            ptr = static_cast<std::decay_t<decltype(ptr)>>(v);
            return true;
        };
        bool ok = true;
        ok = ok && A(3 * kH, 2, streams_);
        ok = ok && A((size_t) kH, 4, emb_) && A((size_t) kH, 4, norm_) && A((size_t) kH, 4, shortcut_) &&
             A((size_t) kH, 4, ffn_in_) && A((size_t) kH, 4, update_) && A((size_t) kH, 4, ffn_out_) &&
             A((size_t) kH, 4, routed_up_) && A((size_t) kH, 4, shared_out_);
        ok = ok && A((size_t) kDenseHidden, 4, a_) && A((size_t) kDenseHidden, 4, b_);
        ok = ok && A((size_t) kMoeLatent, 4, latent_) && A((size_t) kTopK * kMoeHidden, 4, expert_h_) &&
             A((size_t) kMoeLatent, 4, expert_out_) && A((size_t) kExperts, 4, router_logits_);
        ok = ok && A((size_t) 3072, 4, qraw_) && A((size_t) 9216, 4, kraw_) && A((size_t) 4608, 4, vraw_) &&
             A((size_t) 3072, 4, qconv_) && A((size_t) 9216, 4, kconv_) && A((size_t) 4608, 4, vconv_) &&
             A((size_t) 1536, 4, gdp_gate_) && A((size_t) 1536, 4, gdp_raw_) && A((size_t) 1536, 4, gdp_gated_) &&
             A((size_t) 24, 4, decay_) && A((size_t) 72, 4, beta_);
        ok = ok && A((size_t) 4096, 4, sa_q_) && A((size_t) 256, 4, sa_k_) && A((size_t) 256, 4, sa_v_) &&
             A((size_t) 4096, 4, sa_attn_) && A((size_t) kH, 4, idx_qin_) && A((size_t) 512, 4, idx_q_) &&
             A((size_t) 128, 4, idx_kraw_) && A((size_t) 128, 4, idx_k_) && A((size_t) 4, 4, idx_w_);
        ok = ok && A((size_t) kVocab, 4, logits_);
        ok = ok && A((size_t) max_ctx_, 4, scores_);
        ok = ok && A((size_t) kSparseTopK, 4, idx_dev_);
        ok = ok && A(1, 4, pick_dev_);
        ok = ok && A((size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK, 4, gdp_state_);
        ok = ok && A((size_t) kGdpLayers * 3 * kConvCh, 4, conv_state_);
        ok = ok && A((size_t) kSparseLayers * kv_per_layer, 2, kv_cache_);
        ok = ok && A((size_t) kSparseLayers * max_ctx_ * kIdxDim, 2, ik_cache_);
        ok = ok && A((size_t) kTopK * kBlobBytes, 1, expert_blobs_);
        ok = ok && A((size_t) kTopK, 4, expert_w_dev_);
        ok = ok && A((size_t) kTopK, sizeof(uint64_t), expert_ptrs_dev_);
        ok = ok && pin((size_t) kTopK * kBlobBytes, (void**) &host_stage_) && pin((size_t) kTopK * sizeof(float), (void**) &host_ew_) &&
             pin((size_t) 512 * sizeof(float), (void**) &host_router_) && pin((size_t) kTopK * sizeof(uint64_t), (void**) &host_ptrs_);
        if (ok) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const size_t reserve = 700ull << 20;
            if (free_b > reserve) {
                const uint64_t slots = (uint64_t) (free_b - reserve) / kBlobBytes;
                const int per = (int) std::min<uint64_t>(kExperts, slots / kMoeLayers);
                if (per >= kTopK) {
                    uint8_t* cache = nullptr;
                    if (alloc((size_t) kMoeLayers * (size_t) per * kBlobBytes, (void**) &cache)) {
                        expert_cache_ = cache;
                        slots_per_layer_ = per;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (slots_per_layer_ > 0) {
                slot_expert_.assign((size_t) kMoeLayers * slots_per_layer_, -1);
                expert_slot_.assign((size_t) kMoeLayers * kExperts, -1);
                slot_stamp_.assign((size_t) kMoeLayers * slots_per_layer_, 0);
                halo::log::info("halo mistral5", "expert cache: %d slots per layer (%d slots, %.2f GiB)",
                                slots_per_layer_, slots_per_layer_ * kMoeLayers,
                                (double) ((size_t) slots_per_layer_ * kMoeLayers * kBlobBytes) / 1073741824.0);
            }
        }
        host_scores_.resize((size_t) max_ctx_);
        host_idx_.resize(kSparseTopK);
        if (!ok) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            err = "mistral5: out of device memory for a session of " + std::to_string((long long) max_ctx_) + " cells (" +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB free); lower --max-context";
            return false;
        }
        // zero recurrent and conv state, and KV/indexer caches
        if (cudaMemsetAsync(gdp_state_, 0, (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4, stream_) != cudaSuccess ||
            cudaMemsetAsync(conv_state_, 0, (size_t) kGdpLayers * 3 * kConvCh * 4, stream_) != cudaSuccess ||
            cudaMemsetAsync(kv_cache_, 0, (size_t) kSparseLayers * kv_per_layer * 2, stream_) != cudaSuccess ||
            cudaMemsetAsync(ik_cache_, 0, (size_t) kSparseLayers * max_ctx_ * kIdxDim * 2, stream_) != cudaSuccess) {
            err = "mistral5: clearing the session state failed";
            return false;
        }
        cudaStreamSynchronize(stream_);
        return true;
    }

    Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens != 1) return fail("mistral5: only one-row windows are supported in this build");
        if (r.pos < 0 || r.pos >= max_ctx_) return fail("mistral5: the window passes the context");
        if (r.pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        if (!forward_one(r.tokens[0], r.pos, true)) return fail("mistral5: forward failed");
        hk::SamplerParams sp{};
        sp.greedy = true;
        if (r.sampling != nullptr) sp = *r.sampling;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {
            if (r.history_len > (int) hist_cap_) {
                if (d_hist_) cudaFree(d_hist_);
                if (cudaMalloc((void**) &d_hist_, (size_t) r.history_len * sizeof(int32_t)) != cudaSuccess) {
                    d_hist_ = nullptr;
                    return fail("mistral5: out of device memory for history");
                }
                hist_cap_ = r.history_len;
            }
            if (cudaMemcpyAsync(d_hist_, r.history, (size_t) r.history_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess)
                return fail("mistral5: history copy failed");
        }
        last_sampling_ = sp;
        hk::sample_tokens(logits_, 1, kVocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_dev_, stream_);
        int32_t pick = -1;
        if (cudaStreamSynchronize(stream_) != cudaSuccess || cudaMemcpy(&pick, pick_dev_, sizeof pick, cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("mistral5: sampling failed");
        if (r.logits != nullptr) {
            if (cudaMemcpy(r.logits, logits_, (size_t) kVocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                return fail("mistral5: logits copy failed");
        }
        if (r.row_tokens != nullptr) r.row_tokens[0] = pick;
        if (r.next_token != nullptr) *r.next_token = pick;
        return {};
    }

    Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.pos < 0 || r.pos + r.n_tokens > max_ctx_) return fail("mistral5: the prompt passes the context");
        if (r.pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        for (int i = 0; i < r.n_tokens; ++i) {
            if (!forward_one(r.tokens[i], r.pos + i, false)) return fail("mistral5: forward failed");
            if (r.progress) r.progress(i + 1);
            if (r.stop && r.stop()) break;
        }
        return {};
    }

    int max_window() const override { return 1; }
    bool copy_drafts() const override { return false; }
    Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        if (d_bias_ == nullptr && cudaMalloc((void**) &d_bias_, (size_t) kVocab * sizeof(float)) != cudaSuccess)
            return fail("mistral5: out of device memory for the logit bias");
        if (cudaMemcpyAsync(d_bias_, bias, (size_t) kVocab * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: logit bias copy failed");
        return {};
    }
    Result resample_row(int row, const float* bias, int32_t& token) override {
        (void) row;
        if (d_mask_ == nullptr && cudaMalloc((void**) &d_mask_, (size_t) kVocab * sizeof(float)) != cudaSuccess)
            return fail("mistral5: out of device memory for the mask");
        if (cudaMemcpyAsync(d_mask_, bias, (size_t) kVocab * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: mask copy failed");
        hk::SamplerParams sp = last_sampling_;
        sp.logit_bias = d_mask_;
        sp.counter += (uint64_t) row;
        sp.n_drawn = 0;
        hk::sample_tokens(logits_, 1, kVocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_dev_, stream_);
        int32_t pick = -1;
        if (cudaStreamSynchronize(stream_) != cudaSuccess || cudaMemcpy(&pick, pick_dev_, sizeof pick, cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("mistral5: resample failed");
        token = pick;
        return {};
    }
    Result copy_logits(int row, float* out) override {
        if (row != 0) return fail("mistral5: only row 0 is kept");
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(out, logits_, (size_t) kVocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("mistral5: logits copy failed");
        return {};
    }
    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 != 0 || n != 1) return fail("mistral5: only one row is kept");
        if (top <= 0 || top > hk::kLogprobMaxTop) return fail("mistral5: top out of range");
        if (lp_buf_ == nullptr) {
            const size_t scratch = hk::row_logprobs_scratch_floats(1, kVocab);
            if (cudaMalloc((void**) &lp_buf_, scratch * sizeof(float)) != cudaSuccess) return fail("mistral5: out of device memory for logprobs");
            if (cudaMalloc((void**) &lp_picks_, sizeof(int32_t)) != cudaSuccess) return fail("mistral5: out of device memory for logprobs");
            lp_scratch_ = scratch;
        }
        float* d_out = lp_buf_ + lp_scratch_;
        if (cudaMemcpyAsync(lp_picks_, picks, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("mistral5: logprobs picks copy failed");
        hk::row_logprobs(logits_, 1, kVocab, lp_picks_, top, d_out, lp_buf_, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(out, d_out, (size_t) hk::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("mistral5: logprobs kernel failed");
        return {};
    }
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                        model::ImageGrid& grid) override {
        if (!m_->vision) return fail("mistral5: started without --vision");
        int nx = 0, ny = 0;
        std::string e;
        if (!m_->vision->encode_image(data, bytes, rows, n_rows, nx, ny, e)) return fail("mistral5: " + e);
        grid = {nx, ny};
        return {};
    }
    bool images_spread() const override { return true; }
    Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override {
        (void) patches; (void) w; (void) h; (void) rows;
        return {model::Status::NotImplemented, "mistral5: reads no video"};
    }
    void images_done() override {
        if (m_->vision) m_->vision->release_workspace();
    }
    Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override {
        (void) grid;
        if (n_rows < 0 || pos < 0 || pos + n_rows > max_ctx_) return fail("mistral5: the image passes the context");
        if (pos == 0 && !reset_state()) return fail("mistral5: clearing the state failed");
        for (int i = 0; i < n_rows; ++i)
            if (!forward_one(0, pos + i, false, rows + (size_t) i * kH)) return fail("mistral5: forward failed");
        return {};
    }
    std::string vision_media_words() const override {
        // 55x55 merged tokens plus 55 row breaks for the largest 1540x1540 picture; no video
        return "media_max_tokens=3080 media_max_frames=0";
    }
    size_t running_bytes() const override {
        return 16 + (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4 + (size_t) kGdpLayers * 3 * kConvCh * 4;
    }
    Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        if (save) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("mistral5: state sync failed");
            const int64_t head[2] = {pos, 0};
            s.head.assign((const uint8_t*) head, (const uint8_t*) head + sizeof head);
        } else {
            s.head.assign(16, 0);
        }
        s.regions.clear();
        s.regions.push_back({gdp_state_, (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4});
        s.regions.push_back({conv_state_, (size_t) kGdpLayers * 3 * kConvCh * 4});
        s.stream = stream_;
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        int64_t h[2];
        std::memcpy(h, head, sizeof h);
        if (h[0] != pos) return fail("mistral5: restoring the state failed: its head does not match the position");
        return {};
    }
    Result set_low_memory(bool low, int64_t& expert_slots) override {
        (void) low;
        expert_slots = -1;
        return {};
    }
    Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        (void) mib;
        expert_slots = -1;
        return {};
    }
    ExpertCounts expert_counts() const override {
        ExpertCounts c;
        c.lookups = lookups_;
        c.hits = hits_;
        return c;
    }
    std::string info_words() const override {
        return "kv=bf16 gpu_weight_bytes=" + std::to_string(m_->weights_bytes) +
               " host_weight_bytes=0 host_embedding_bytes=0";
    }
    int64_t disk_min_tokens() const override { return 8192; }

private:
    static Result fail(const std::string& s) { return {model::Status::Error, s}; }

    bool reset_state() {
        const size_t kv_elems = (size_t) kSparseLayers * (size_t) max_ctx_ * kSparseHeadDim * 2;
        if (cudaMemsetAsync(gdp_state_, 0, (size_t) kGdpLayers * kGdpHeads * kGdpV * kGdpK * 4, stream_) != cudaSuccess ||
            cudaMemsetAsync(conv_state_, 0, (size_t) kGdpLayers * 3 * kConvCh * 4, stream_) != cudaSuccess ||
            cudaMemsetAsync(kv_cache_, 0, kv_elems * 2, stream_) != cudaSuccess ||
            cudaMemsetAsync(ik_cache_, 0, (size_t) kSparseLayers * max_ctx_ * kIdxDim * 2, stream_) != cudaSuccess)
            return false;
        return true;
    }

    // One trunk projection: BF16 as stored, or MXFP8 block-32 dequantized in the matvec kernel.
    void proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out) {
        const auto it = m_->mx_scales.find(w);
        if (it != m_->mx_scales.end())
            kernels::mxfp8_proj(reinterpret_cast<const uint8_t*>(w), it->second, x, y, n_in, n_out, stream_);
        else
            hk::bf16_proj(w, x, y, n_in, n_out, 1, stream_);
    }

    bool forward_one(int32_t token, int64_t pos, bool need_logits, const float* embed_override = nullptr) {
        const auto t_token = std::chrono::steady_clock::now();
        const Model& m = *m_;
        using namespace kernels;
        if (embed_override != nullptr) {
            if (cudaMemcpyAsync(emb_, embed_override, (size_t) kH * sizeof(float), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess)
                return false;
        } else {
            embed_row(m.tok_emb, token, kH, emb_, stream_);
        }
        kernels::wide_init(emb_, kH, streams_, stream_);
        for (const LayerW& b : m.layers) {
            kernels::wide_read_rms(streams_, b.attn_read, b.attn_norm, kH, kEps, norm_, stream_);
            const bool moe = b.ffn_kind == 2;
            if (moe) kernels::wide_read_rms(streams_, b.shortcut_read, b.shortcut_norm, kH, kEps, shortcut_, stream_);
            if (b.mixer_kind == 0) {
                const size_t state_off = ((size_t) b.gdp_index * kGdpHeads * kGdpV * kGdpK);
                float* state = gdp_state_ + state_off;
                float* hist_base = conv_state_ + (size_t) b.gdp_index * 3 * kConvCh;
                float* qhist = hist_base;
                float* khist = hist_base + 3 * 3072;
                float* vhist = hist_base + 3 * 3072 + 3 * 9216;
                hk::bf16_proj(b.gdp_wq, norm_, qraw_, kH, 3072, 1, stream_);
                hk::bf16_proj(b.gdp_wk, norm_, kraw_, kH, 9216, 1, stream_);
                hk::bf16_proj(b.gdp_wv, norm_, vraw_, kH, 4608, 1, stream_);
                hk::bf16_proj(b.gdp_wo_gate, norm_, gdp_gate_, kH, 1536, 1, stream_);
                hk::bf16_proj(b.gdp_wdecay, norm_, decay_, kH, 24, 1, stream_);
                hk::bf16_proj(b.gdp_wbeta, norm_, beta_, kH, 72, 1, stream_);
                conv4_silu(qraw_, qhist, b.gdp_qconv, 3072, qconv_, stream_);
                conv4_silu(kraw_, khist, b.gdp_kconv, 9216, kconv_, stream_);
                conv4_silu(vraw_, vhist, b.gdp_vconv, 4608, vconv_, stream_);
                gdp_recurrence(qconv_, kconv_, vconv_, decay_, beta_, b.gdp_alog, b.gdp_dtbias, kGdpHeads, kGdpK, kGdpV, kHouse,
                               state, gdp_raw_, stream_);
                rmsnorm_gated_groups(gdp_raw_, gdp_gate_, b.gdp_onorm, kGdpHeads, kGdpV, kEps, gdp_gated_, stream_);
                hk::bf16_proj(b.gdp_wo, gdp_gated_, update_, 1536, kH, 1, stream_);
            } else {
                const int si = b.sparse_index;
                uint16_t* kc = kv_cache_ + (size_t) si * max_ctx_ * kSparseHeadDim * 2;
                uint16_t* vc = kc + (size_t) max_ctx_ * kSparseHeadDim;
                uint16_t* ikc = ik_cache_ + (size_t) si * max_ctx_ * kIdxDim;
                proj(b.sa_wq, norm_, sa_q_, kH, 4096);
                proj(b.sa_wk, norm_, sa_k_, kH, 256);
                proj(b.sa_wv, norm_, sa_v_, kH, 256);
                store_sparse_kv(kc, vc, (int) pos, sa_k_, sa_v_, kSparseHeadDim, stream_);
                layernorm_vec(norm_, b.idx_qin_w, b.idx_qin_b, kH, kIdxEps, idx_qin_, stream_);
                proj(b.idx_wqb, idx_qin_, idx_q_, kH, 512);
                hk::bf16_proj(b.idx_wk, norm_, idx_kraw_, kH, 128, 1, stream_);
                hk::bf16_proj(b.idx_wproj, norm_, idx_w_, kH, 4, 1, stream_);
                layernorm_vec(idx_kraw_, b.idx_kn_w, b.idx_kn_b, kIdxDim, kIdxEps, idx_k_, stream_);
                store_indexer_k(ikc, (int) pos, idx_k_, kIdxDim, stream_);
                indexer_scores(idx_q_, idx_w_, kIdxScale, ikc, (int) pos + 1, kIdxHeads, kIdxDim, scores_, stream_);
                const auto ts = std::chrono::steady_clock::now();
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
                timing_sparse_sync_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                if (cudaMemcpy(host_scores_.data(), scores_, (size_t) (pos + 1) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                    return false;
                top_k_scores(host_scores_.data(), (int) pos + 1, kSparseTopK, host_idx_);
                const int nk = (int) host_idx_.size();
                if (cudaMemcpyAsync(idx_dev_, host_idx_.data(), (size_t) nk * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return false;
                sparse_attn(sa_q_, kc, vc, idx_dev_, nk, kSparseHeads, kSparseHeadDim, 1.0f / 16.0f, sa_attn_, stream_);
                proj(b.sa_wo, sa_attn_, update_, 4096, kH);
            }
            kernels::wide_write(streams_, update_, b.attn_write, b.attn_ret, kH, kMaxForget, stream_);
            if (b.ffn_kind != 0) {
                kernels::wide_read_rms(streams_, b.ffn_read, b.ffn_norm, kH, kEps, ffn_in_, stream_);
                if (b.ffn_kind == 1) {
                    proj(b.dense_w1, ffn_in_, a_, kH, kDenseHidden);
                    clamped_relu2(a_, kDenseHidden, b_, stream_);
                    proj(b.dense_w2, b_, ffn_out_, kDenseHidden, kH);
                } else {
                    // shared expert
                    proj(b.moe_shared_w1, ffn_in_, a_, kH, kMoeHidden);
                    clamped_relu2(a_, kMoeHidden, b_, stream_);
                    proj(b.moe_shared_w2, b_, shared_out_, kMoeHidden, kH);
                    // routed latent input and router logits from the normed shortcut read before attention
                    hk::bf16_proj(b.moe_down, shortcut_, latent_, kH, kMoeLatent, 1, stream_);
                    hk::bf16_proj(b.moe_gate, shortcut_, router_logits_, kH, kExperts, 1, stream_);
                    const auto tr = std::chrono::steady_clock::now();
                    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
                    timing_router_sync_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                    if (cudaMemcpy(host_router_, router_logits_, (size_t) kExperts * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                        return false;
                    std::vector<int32_t> idx((size_t) kExperts);
                    std::iota(idx.begin(), idx.end(), 0);
                    auto key = [&](int32_t e) {
                        const float sc = 1.0f / (1.0f + std::exp(-host_router_[e]));
                        return sc + b.router_bias_host[(size_t) e];
                    };
                    std::partial_sort(idx.begin(), idx.begin() + kTopK, idx.end(),
                                      [&](int32_t a, int32_t c) {
                                          const float ka = key(a), kc = key(c);
                                          return ka != kc ? ka > kc : a < c;
                                      });
                    float wsum = 0.f;
                    for (int i = 0; i < kTopK; ++i) {
                        host_ew_[i] = 1.0f / (1.0f + std::exp(-host_router_[idx[(size_t) i]]));
                        wsum += host_ew_[i];
                    }
                    for (int i = 0; i < kTopK; ++i) host_ew_[i] = host_ew_[i] / wsum * kRoutedScale;
                    if (cudaMemcpyAsync(expert_w_dev_, host_ew_, (size_t) kTopK * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                        return false;
                    const auto tc = std::chrono::steady_clock::now();
                    const int layer = b.moe_index;
                    if (slots_per_layer_ > 0) {
                        const int base = layer * slots_per_layer_;
                        for (int i = 0; i < kTopK; ++i) {
                            const int e = idx[(size_t) i];
                            int32_t slot = expert_slot_[(size_t) layer * kExperts + e];
                            if (slot >= 0) {
                                slot_stamp_[(size_t) base + slot] = ++use_clock_;
                                ++hits_;
                            } else {
                                int s = -1;
                                for (int j = 0; j < slots_per_layer_; ++j)
                                    if (slot_expert_[(size_t) base + j] < 0) { s = j; break; }
                                if (s < 0) {
                                    uint64_t best = UINT64_MAX;
                                    for (int j = 0; j < slots_per_layer_; ++j)
                                        if (slot_stamp_[(size_t) base + j] < best) { best = slot_stamp_[(size_t) base + j]; s = j; }
                                    const int old = slot_expert_[(size_t) base + s];
                                    expert_slot_[(size_t) layer * kExperts + old] = -1;
                                }
                                slot_expert_[(size_t) base + s] = e;
                                expert_slot_[(size_t) layer * kExperts + e] = s;
                                slot_stamp_[(size_t) base + s] = ++use_clock_;
                                slot = s;
                                const uint8_t* src = m.expert_blob(layer, e);
                                if (cudaMemcpyAsync(expert_cache_ + (size_t) (base + s) * kBlobBytes, src, kBlobBytes,
                                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                                    return false;
                            }
                            host_ptrs_[i] = (uint64_t) (expert_cache_ + (size_t) (base + slot) * kBlobBytes);
                        }
                        if (cudaMemcpyAsync(expert_ptrs_dev_, host_ptrs_, (size_t) kTopK * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_) !=
                            cudaSuccess)
                            return false;
                    } else {
                        for (int i = 0; i < kTopK; ++i) {
                            const uint8_t* src = m.expert_blob(layer, idx[(size_t) i]);
                            if (cudaMemcpyAsync(expert_blobs_ + (size_t) i * kBlobBytes, src, kBlobBytes, cudaMemcpyHostToDevice, stream_) !=
                                cudaSuccess)
                                return false;
                            host_ptrs_[i] = (uint64_t) (expert_blobs_ + (size_t) i * kBlobBytes);
                        }
                        if (cudaMemcpyAsync(expert_ptrs_dev_, host_ptrs_, (size_t) kTopK * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_) !=
                            cudaSuccess)
                            return false;
                    }
                    lookups_ += kTopK;
                    timing_host_copy_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
                    mxfp4_expert_ffn((const uint8_t* const*) expert_ptrs_dev_, kTopK, latent_, expert_w_dev_, kMoeLatent, kMoeHidden,
                                     expert_h_, expert_out_, stream_);
                    rmsnorm_vec(expert_out_, b.moe_rnorm, kMoeLatent, kEps, latent_, stream_);
                    hk::bf16_proj(b.moe_up, latent_, routed_up_, kMoeLatent, kH, 1, stream_);
                    hk::add_inplace(shared_out_, routed_up_, kH, stream_);
                }
                const float* ffn_update = b.ffn_kind == 1 ? ffn_out_ : shared_out_;
                kernels::wide_write(streams_, ffn_update, b.ffn_write, b.ffn_ret, kH, kMaxForget, stream_);
            }
        }
        if (!need_logits) {
            timing_total_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_token).count();
            ++timing_tokens_;
            return true;
        }
        kernels::wide_readout_rms(streams_, m.final_read, m.final_norm, kH, kEps, norm_, stream_);
        hk::bf16_proj(m.out_head, norm_, logits_, kH, kVocab, 1, stream_);
        timing_total_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_token).count();
        ++timing_tokens_;
        return true;
    }

    std::shared_ptr<Model> m_;
    int64_t max_ctx_ = 0;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> owned_, pinned_;
    uint16_t* streams_ = nullptr;
    float *emb_ = nullptr, *norm_ = nullptr, *shortcut_ = nullptr, *ffn_in_ = nullptr, *update_ = nullptr, *ffn_out_ = nullptr,
          *routed_up_ = nullptr, *shared_out_ = nullptr;
    float *a_ = nullptr, *b_ = nullptr, *latent_ = nullptr, *expert_h_ = nullptr, *expert_out_ = nullptr, *router_logits_ = nullptr;
    float *qraw_ = nullptr, *kraw_ = nullptr, *vraw_ = nullptr, *qconv_ = nullptr, *kconv_ = nullptr, *vconv_ = nullptr;
    float *gdp_gate_ = nullptr, *gdp_raw_ = nullptr, *gdp_gated_ = nullptr, *decay_ = nullptr, *beta_ = nullptr;
    float *sa_q_ = nullptr, *sa_k_ = nullptr, *sa_v_ = nullptr, *sa_attn_ = nullptr;
    float *idx_qin_ = nullptr, *idx_q_ = nullptr, *idx_kraw_ = nullptr, *idx_k_ = nullptr, *idx_w_ = nullptr;
    float* logits_ = nullptr;
    float* scores_ = nullptr;
    int32_t* idx_dev_ = nullptr;
    int32_t* pick_dev_ = nullptr;
    float* gdp_state_ = nullptr;
    float* conv_state_ = nullptr;
    uint16_t* kv_cache_ = nullptr;
    uint16_t* ik_cache_ = nullptr;
    uint8_t* expert_blobs_ = nullptr;
    float* expert_w_dev_ = nullptr;
    uint8_t* host_stage_ = nullptr;
    float* host_ew_ = nullptr;
    float* host_router_ = nullptr;
    std::vector<float> host_scores_;
    std::vector<int32_t> host_idx_;
    float* d_bias_ = nullptr;
    float* d_mask_ = nullptr;
    float* lp_buf_ = nullptr;
    size_t lp_scratch_ = 0;
    int32_t* lp_picks_ = nullptr;
    int32_t* d_hist_ = nullptr;
    int hist_cap_ = 0;
    int history_len_ = 0;
    bool bias_on_ = false;
    hk::SamplerParams last_sampling_{};
    uint8_t* expert_cache_ = nullptr;
    int slots_per_layer_ = 0;
    uint64_t* expert_ptrs_dev_ = nullptr;
    uint64_t* host_ptrs_ = nullptr;
    std::vector<int32_t> slot_expert_, expert_slot_;
    std::vector<uint64_t> slot_stamp_;
    uint64_t use_clock_ = 0;
    int64_t hits_ = 0, lookups_ = 0;
    double timing_total_ms_ = 0, timing_sparse_sync_ms_ = 0, timing_router_sync_ms_ = 0, timing_host_copy_ms_ = 0;
    int64_t timing_tokens_ = 0;
};

}  // namespace

model::ModelDesc describe_model() {
    model::ModelDesc d;
    d.arch = "mistral5";
    d.n_layers = kBlocks;
    d.n_embd = kH;
    d.n_vocab = kVocab;
    d.n_expert = kExperts;
    d.n_expert_used = kTopK;
    d.n_ff_exp = kMoeHidden;
    d.n_expert_shared = 1;
    d.context_length = 1048576;
    return d;
}

std::shared_ptr<Model> load_model(const std::string& path, const model::LoadRequest& req, std::string& err) {
    auto m = build_model(path, err);
    if (!m) return nullptr;
    if (req.max_context > 1048576) {
        err = "mistral5: --max-context is beyond the model's 1048576 cells";
        return nullptr;
    }
    if (req.vision) {
        core::ModelFile mf;
        std::string e;
        if (!mf.open(path, e)) { err = "mistral5: " + e; return nullptr; }
        const core::FileRange range = mf.range("vision/mmproj");
        if (range.empty()) {
            err = "mistral5: --vision needs a pack with the vision/mmproj section (convert with --vision)";
            return nullptr;
        }
        m->vision = std::make_unique<vision::Encoder>();
        if (!m->vision->open(range, e)) {
            err = "mistral5: " + e;
            return nullptr;
        }
        halo::log::info("halo mistral5", "vision encoder ready: Pixtral %d layers, %d hidden, BF16 mapped from the pack",
                        30, 2048);
    }
    return m;
}

std::unique_ptr<model::ModelSession> make_session(std::shared_ptr<Model> model, int64_t max_context, std::string& err) {
    const int64_t ctx = max_context > 0 ? max_context : 8192;
    auto s = std::make_unique<Session>(std::move(model), ctx);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace halo::models::mistral5
