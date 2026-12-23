#pragma once

#include "halo/models/qwen4exp/decode/layer.hpp"
#include "halo/models/qwen4exp/kernels/kv_stream.hpp"

namespace halo::core {

void qsa_set_mflashkv(bool enabled);
bool qsa_mflashkv_enabled();

bool mflashkv_layer_init(QsaState& st, const halo::kernels::QsaShapes& s);
void mflashkv_layer_release(QsaState& st);

void mflashkv_append(const QsaState& st, const halo::kernels::QsaShapes& s, const QsaBuffers& b, void* stream);
void mflashkv_resolve(const QsaState& st, const halo::kernels::QsaShapes& s, const int32_t* ids,
                      const int32_t* steps, int64_t n_q, int64_t cap, void* stream);

}  // namespace halo::core
