// src/models/mistral5/adapter.cpp - the mistral5 architecture adapter.
#include "halo/model/adapter.hpp"

#include "halo/artifact/gguf_reader.hpp"
#include "halo/program/tokenizer.hpp"
#include "model.hpp"

#include <memory>

namespace halo::models::mistral5 {
namespace {

class Loaded final : public model::LoadedModel {
public:
    Loaded(std::shared_ptr<Model> m, model::ModelDesc d, int64_t max_context) : m_(std::move(m)), d_(std::move(d)), ctx_(max_context) {}

    const model::ModelDesc& desc() const override { return d_; }

    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override {
        std::string err;
        out = mistral5::make_session(m_, ctx_, err);
        if (!out) return {model::Status::Error, err};
        return {};
    }

private:
    std::shared_ptr<Model> m_;
    model::ModelDesc d_;
    int64_t ctx_ = 0;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "mistral5"; }

    std::string validate(const GgufFile& g) const override {
        const MetaValue* a = g.get("general.architecture");
        if (a == nullptr || a->s != "mistral5") return "mistral5: general.architecture is not mistral5";
        for (const char* need : {"tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit",
                                 "layers.5.gate.weight", "layers.0.attention.wq.weight"}) {
            if (g.find(need) == nullptr) return std::string("mistral5: the pack has no ") + need;
        }
        return {};
    }

    model::ModelDesc describe(const GgufFile&) const override { return describe_model(); }

    model::Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        if (req.paths.empty()) return {model::Status::Error, "mistral5: no model file"};
        if (req.vision && !req.vision_in_engine)
            return {model::Status::Error, "mistral5: --vision-external is not supported; use --vision (dynamic)"};
        if (!req.kv.empty() && req.kv != "fp16" && req.kv != "bf16")
            return {model::Status::Error, "mistral5: --kv " + req.kv + " is not supported; this build keeps BF16 K/V"};
        std::string err;
        auto m = load_model(req.paths.front(), req, err);
        if (!m) return {model::Status::Error, err};
        model::ModelDesc d = describe_model();
        out = std::make_unique<Loaded>(std::move(m), std::move(d), req.max_context > 0 ? req.max_context : 8192);
        return {};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer/tekken.json", "mistral5"}; }

    PreTokenizer pretokenizer() const override { return {"mistral", program::tokenizer::pretok_mistral}; }

    model::TokenNames token_names() const override {
        return {{"</s>"}, "", "[IMG]", "", ""};
    }

    program::grammar::ToolForm tool_form() const override { return {}; }
};

}  // namespace
}  // namespace halo::models::mistral5

namespace halo::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }
}  // namespace halo::models::mistral5
