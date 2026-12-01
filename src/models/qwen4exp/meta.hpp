// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "halo/artifact/gguf_reader.hpp"
#include "halo/model/adapter.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"

#include <string>

namespace halo::models::qwen4exp {

// The compiled kernels and ModelGeometry's defaults name the same shape.
static_assert(core::ModelGeometry{}.n_embd == halo::kernels::cpu::H, "n_embd: ModelGeometry and geometry.hpp differ");
static_assert(core::ModelGeometry{}.n_ff == halo::kernels::cpu::FF, "n_ff: ModelGeometry and geometry.hpp differ");
static_assert(core::ModelGeometry{}.n_expert == halo::kernels::cpu::NE, "n_expert: ModelGeometry and geometry.hpp differ");
static_assert(core::ModelGeometry{}.n_expert_used == halo::kernels::cpu::K, "K: ModelGeometry and geometry.hpp differ");

// The pack's own geometry, every dimension read from its metadata.  The six keys every qwen4exp pack has carried are
// required (block_count first, so a file without its keys is refused by that name); a later key a pack does not carry
// keeps the compiled value.  Empty on success, else the first missing key.
inline std::string read_geometry(const GgufFile& f, core::ModelGeometry& g) {
    g = core::ModelGeometry{};
    struct Key {
        const char* key;
        int64_t* field;
        bool required;
    };
    const Key keys[] = {
        {"qwen4exp.block_count", &g.n_layers, true},
        {"qwen4exp.embedding_length", &g.n_embd, true},
        {"qwen4exp.expert_count", &g.n_expert, true},
        {"qwen4exp.expert_used_count", &g.n_expert_used, true},
        {"qwen4exp.attention.head_count", &g.n_head, true},
        {"qwen4exp.attention.head_count_kv", &g.n_head_kv, true},
        {"qwen4exp.full_attention_interval", &g.qsa_interval, false},
        {"qwen4exp.attention.key_length", &g.head_dim, false},
        {"qwen4exp.attention.indexer.head_count", &g.idx_q_heads, false},
        {"qwen4exp.attention.indexer.key_length", &g.idx_key_dim, false},
        {"qwen4exp.ssm.state_size", &g.ssm_state_size, false},
        {"qwen4exp.ssm.group_count", &g.ssm_k_heads, false},
        {"qwen4exp.ssm.time_step_rank", &g.ssm_v_heads, false},
        {"qwen4exp.ssm.conv_kernel", &g.ssm_d_conv, false},
        {"qwen4exp.ssm.inner_size", &g.ssm_value_dim, false},
        {"qwen4exp.hyper_connection.count", &g.hc, false},
        {"qwen4exp.hyper_connection.low_rank", &g.hc_lr, false},
        {"qwen4exp.expert_feed_forward_length", &g.n_ff, false},
    };
    for (const Key& k : keys) {
        const MetaValue* v = f.get(k.key);
        if (v == nullptr || !v->is_num()) {
            if (k.required) return std::string("missing ") + k.key;
            continue;
        }
        *k.field = (int64_t) v->u;
    }
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    return {};
}

// The shape the Qwen4-35B-A3B leaks describe (2026-11, unconfirmed; docs/qwen4-a3b.md): the Qwen3.6-35B-A3B backbone
// with the Flash-Next layers.  Named so a pack of it is refused by what it is, not only by a list of numbers.
inline bool is_a3b_shape(const core::ModelGeometry& g) {
    return g.n_embd == 2048 && g.n_layers == 40 && g.n_expert == 256 && g.n_expert_used == 8;
}

// Empty when this build's kernels run geometry `g`, else every dimension that differs.  The kernels are compiled for
// one shape (ModelGeometry's defaults); a pruned pack may carry fewer experts than they hold.
inline std::string unsupported_geometry(const core::ModelGeometry& g) {
    const core::ModelGeometry k;
    std::string diff;
    auto cmp = [&](const char* name, int64_t have, int64_t want, bool at_most = false) {
        if (at_most ? (have >= 1 && have <= want) : have == want) return;
        diff += std::string(diff.empty() ? "" : ", ") + name + " " + std::to_string(have) + " (kernels: " +
                (at_most ? "at most " : "") + std::to_string(want) + ")";
    };
    cmp("block_count", g.n_layers, k.n_layers);
    cmp("embedding_length", g.n_embd, k.n_embd);
    cmp("full_attention_interval", g.qsa_interval, k.qsa_interval);
    cmp("expert_count", g.n_expert, k.n_expert, true);
    cmp("expert_used_count", g.n_expert_used, k.n_expert_used);
    cmp("expert_feed_forward_length", g.n_ff, k.n_ff);
    cmp("attention.head_count", g.n_head, k.n_head);
    cmp("attention.head_count_kv", g.n_head_kv, k.n_head_kv);
    cmp("attention.key_length", g.head_dim, k.head_dim);
    cmp("attention.indexer.head_count", g.idx_q_heads, k.idx_q_heads);
    cmp("attention.indexer.key_length", g.idx_key_dim, k.idx_key_dim);
    cmp("ssm.state_size", g.ssm_state_size, k.ssm_state_size);
    cmp("ssm.group_count", g.ssm_k_heads, k.ssm_k_heads);
    cmp("ssm.time_step_rank", g.ssm_v_heads, k.ssm_v_heads);
    cmp("ssm.conv_kernel", g.ssm_d_conv, k.ssm_d_conv);
    cmp("ssm.inner_size", g.ssm_value_dim, k.ssm_value_dim);
    cmp("hyper_connection.count", g.hc, k.hc);
    cmp("hyper_connection.low_rank", g.hc_lr, k.hc_lr);
    if (diff.empty()) return {};
    const std::string what = is_a3b_shape(g) ? "the Qwen4-35B-A3B shape, which needs the A3B kernel variants "
                                               "(docs/qwen4-a3b.md)"
                                             : "a qwen4exp shape this build has no kernels for";
    return "this pack is " + what + ": " + diff;
}

inline std::string validate_meta(const GgufFile& f) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    core::ModelGeometry g;
    if (std::string e = read_geometry(f, g); !e.empty()) return e;
    return unsupported_geometry(g);
}

inline model::ModelDesc describe_meta(const GgufFile& f) {
    core::ModelGeometry g;
    read_geometry(f, g);   // a missing key keeps the compiled value; validate_meta refuses such a file first
    model::ModelDesc d;
    d.arch = "qwen4exp";
    d.n_layers = g.n_layers;
    d.n_embd = g.n_embd;
    d.n_expert = g.n_expert;
    d.n_expert_used = g.n_expert_used;
    d.n_ff_exp = g.n_ff;
    d.n_vocab = 248320;
    return d;
}

}  // namespace halo::models::qwen4exp
