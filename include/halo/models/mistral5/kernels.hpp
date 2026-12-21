// include/halo/models/mistral5/kernels.hpp - device kernels of the Mistral 5 Nano (mistral5) model.
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5::kernels {

// A row of the BF16 token embedding table as float32 values.
void embed_row(const uint16_t* table, int32_t token, int n_embd, float* out, void* stream);
// Same, with the token id read from device memory (a draft chain's previous pick).
void embed_row_dev(const uint16_t* table, const int32_t* token, int n_embd, float* out, void* stream);
// out[i] = a[i] + b[i].
void residual_add(const float* a, const float* b, int n, float* out, void* stream);

// Initial wide residual streams: all three streams copy the embedding row as BF16.
void wide_init(const float* embed, int H, uint16_t* streams, void* stream);

// RMSNorm over one vector with a BF16 weight.
void rmsnorm_vec(const float* x, const uint16_t* w, int n, float eps, float* out, void* stream);

// Wide residual: read one or more streams, mix with sigmoid(read_logit), RMSNorm with norm_w.
// streams: [3][H] BF16; read_logit: [3] BF16; norm_w: [H] BF16.
void wide_read_rms(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* norm_w, int H, float eps, float* out,
                   void* stream);

// Wide residual write: stream[s] = BF16(update * write[s] + stream[s] * retention[s]).
void wide_write(uint16_t* streams, const float* update, const uint16_t* write_logit, const uint16_t* retention_logit, int H,
                float max_forget, void* stream);

// Final readout: mix the streams with read_logit, RMSNorm with norm_w.
void wide_readout_rms(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* norm_w, int H, float eps, float* out,
                      void* stream);

// Causal depthwise conv of width 4 followed by SiLU. hist is [3][C] oldest first; conv_w is [C][4] BF16.
void conv4_silu(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, void* stream);

// Per-layer conv history layout: [3][3072] | [3][9216] | [3][4608]. The q, k and v calls write their own
// section of conv_slots_ inside the layer region.
inline int conv4_window_section_offset(int C) {
    return C == 3072 ? 0 : C == 9216 ? 3 * 3072 : C == 4608 ? 3 * 3072 + 3 * 9216 : -1;
}

// The same conv for a window of T rows (T in [1, 4]). raw and out carry T rows at stride C. Thread i owns
// channel i across all rows, so the history shift across rows needs no barrier. conv_slot stores row t's
// post-row triple at conv_slot + (t+1) * slot_stride + gdp_index * 3 * 16896 + section offset. Slot 0 is
// never written and row T-1 writes no slot. slot_stride == 0 selects no slot writes.
void conv4_silu_window(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, float* conv_slot,
                       size_t slot_stride, int gdp_index, int T, void* stream);

// GDP recurrence for one token: 24 heads, kdim 128, vdim 64, 3 householder updates.
// q: [heads][kdim], k: [heads][house][kdim], v: [heads][house][vdim], decay_logits: [heads],
// beta_logits: [heads][house], a_log/dt_bias: [heads] BF16, state: [heads][vdim][kdim] float.
void gdp_recurrence(const float* q, const float* k, const float* v, const float* decay_logits, const float* beta_logits,
                    const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim, int vdim, int house, float* state,
                    float* out, void* stream);

// The same recurrence for a window of T rows (T in [1, 4]): one block per head, the state row staged in
// shared memory across the rows, and the row terms recomputed per row. q, k and v carry their rows at the
// given strides (the model passes 3072, 9216 and 4608), decay_logits T x heads and beta_logits T x heads x house.
// After row t (t < T-1) the post-row state lands at gdp_slot + (t+1) * slot_stride + gdp_index * 24 * 64 * 128;
// slot 0 is never written and the live state keeps the post-row-T-1 values. out is [T][heads][vdim].
void gdp_recurrence_window(const float* q, const float* k, const float* v, const float* decay_logits,
                           const float* beta_logits, const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim,
                           int vdim, int house, int T, int gdp_index, size_t q_stride, size_t k_stride, size_t v_stride,
                           float* state, float* gdp_slot, size_t slot_stride, float* out, size_t out_stride, void* stream);

// RMSNormGated over groups of group_size (x * silu(gate), RMS norm per group, multiply weight). weight: BF16.
void rmsnorm_gated_groups(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size, float eps,
                          float* out, void* stream);

// The same gated RMSNorm for a window of T rows (T in [1, 4]): one block per group per row, x and gate at
// T rows of row_stride, out at T rows of out_stride, and the shared weight at g * group_size + thread.
// The rows share nothing.
void rmsnorm_gated_groups_window(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size,
                                 float eps, int T, size_t row_stride, float* out, size_t out_stride, void* stream);

// LayerNorm over one vector of n values with BF16 weight and bias.
void layernorm_vec(const float* x, const uint16_t* w, const uint16_t* b, int n, float eps, float* out, void* stream);

// Indexer scores against n cached positions: scores[s] = sum_h weights[h] * weights_scale * relu(q_h . k_cache[s]).
void indexer_scores(const float* q, const float* weights, float weights_scale, const uint16_t* k_cache, int n, int heads,
                    int head_dim, float* scores, void* stream);
// n_rows <= 8 adjacent rows of one window scored against the same key cache in one launch: each position's key is
// read and converted once for the whole tile. Row r reads q + r * q_row_stride, weights + r * w_row_stride, scores
// scores + r * score_row_stride, and its causal length is n_base + r * n_inc, the indexer_topk row convention.
// Per-row arithmetic is bit-identical to indexer_scores on the same inputs.
void indexer_scores_rows(const float* q, const float* weights, int64_t q_row_stride, int64_t w_row_stride,
                         float weights_scale, const uint16_t* k_cache, int n_base, int n_inc, int n_rows, int heads,
                         int head_dim, float* scores, int64_t score_row_stride, void* stream);
// Top-k positions per row, descending score then ascending index, into out_idx[row][k].  Row r scores
// scores + r * row_stride, first n_base + r * n_inc (>= 1) positions; k must be a power of two <= 2048.
void indexer_topk(const float* scores, int n_rows, int64_t row_stride, int n_base, int n_inc, int k, int32_t* out_idx,
                  void* stream);

// Store one sparse layer's KV row and one indexer K row.
void store_sparse_kv(uint16_t* k_cache, uint16_t* v_cache, int pos, const float* k, const float* v, int head_dim, void* stream);
void store_indexer_k(uint16_t* k_cache, int pos, const float* k, int head_dim, void* stream);

// Sparse MQA attention over k selected positions. q: [heads][head_dim], kv caches: [max_ctx][head_dim] BF16,
// idx: [k] selected positions or nullptr for contiguous positions [0, k), out: [heads][head_dim].
// One fast path: every call runs the shared K/V tile kernel (G heads per block, C-row K and V tiles in
// dynamic shared). The model geometry is heads % 2 == 0, head_dim 256, 1 <= k <= 2048; any other geometry
// is refused at launch. The tile kernel's barriers: __syncthreads after each K tile load before any dot
// reads it, before the score phase writes shared, before each V tile load overwrites the tile buffer, and
// before the next tile load; the softmax phases keep the per-head barriers of the per-head kernel. Threads
// with j >= rows-in-tile skip work but never a barrier; idx is only read for j < k when it is not null.
void sparse_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx, int k, int heads,
                 int head_dim, float scale, float* out, void* stream);

// The tile kernel stays internal to ops.cu: naming a host function after a __global__ makes CUDA 13.5
// reject the kernel's own launch, so the gpu parity test reaches the frozen per-head kernel through the
// test-only sparse_attn_ref_for_test entry in ops.cu (declared in the test) and reads the block constants
// and shared-size helper above.
inline constexpr int kSparseTileG = 2;
inline constexpr int kSparseTileC = 128;
constexpr size_t sparse_tile_shared_bytes(int g, int c) {
    return static_cast<size_t>(g) * 2048 * 4 + static_cast<size_t>(g) * 256 * 4 + static_cast<size_t>(c) * 516;
}

// Mistral MoE router: scores = sigmoid(logits), keys = scores + bias, top-k by key descending then index
// ascending, weights = selected scores renormalised and multiplied by 3.16.  ids: [n_rows][k] int32,
// weights: [n_rows][k] float (device).
void router_topk(const float* logits, const float* bias, int n_rows, int n_expert, int k, int32_t* ids, float* weights,
                 void* stream);

// MXFP8 block-32 projection: y[t][o] = sum_k x[t][k] * e4m3(code[o,k]) * 2^(scale[o,k/32]-127), t < n_tok.
// codes: [n_out][n_in] E4M3 bytes; scales: [n_out][n_in/32] UE8M0 bytes; x: [n_tok][n_in] fp32; y: [n_tok][n_out] fp32.
void mxfp8_proj(const uint8_t* codes, const uint8_t* scales, const float* x, float* y, int n_in, int n_out, int n_tok,
                void* stream);

// BF16 projection over a large row block: weight row loaded to shared once, tokens processed in groups of eight
// with the same per-column arithmetic order as bf16_proj.  Bit-identical per column to bf16_proj.
void bf16_proj_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream);

// BF16 tensor-core prefill helpers (HALO_MISTRAL_TC=1): round fp32 activations to BF16 (RNE), and dequantize
// MXFP8 block-32 weights to BF16 exactly (E4M3 values have 4 significand bits, so scale * code fits BF16).
void f32_to_bf16(const float* x, uint16_t* out, int64_t n, void* stream);
void mxfp8_to_bf16(const uint8_t* codes, const uint8_t* scales, uint16_t* out, int n_in, int n_out, void* stream);

// Reference FP8 cache paths (selectable --kv fp8):
// 528-byte sparse MQA KV row: [K e4m3(256) | V e4m3(256) | 4 fp32 power-of-two scales]; 132-byte
// indexer K row: [k e4m3(128) | fp32 power-of-two scale]. Inputs to the KV writer and the indexer
// K writer are BF16-rounded first, as the reference receives BF16 projection outputs.
void store_sparse_kv_fp8(uint8_t* cache_rows, int pos, const float* k, const float* v, void* stream);
void sparse_attn_fp8(const float* q, const uint8_t* cache_rows, const int32_t* idx, int k, int heads, float scale,
                     float* out, void* stream);
// Quantize indexer queries q[n_tokens][heads][128] and weights[n_tokens][heads] into q_codes and
// weights_out = bf16(weight) * q_scale * weights_scale (the q scale folded into the head weights).
void quantize_indexer_q_fp8(const float* q, const float* weights, int n_tokens, int heads, float weights_scale,
                            float amax_floor, uint8_t* q_codes, float* weights_out, void* stream);
// Fused indexer K LayerNorm + BF16 rounding + FP8 quantize into one 132-byte row.
void store_indexer_k_norm_fp8(const float* k_raw, const uint16_t* norm_w, const uint16_t* norm_b, float eps,
                              float amax_floor, uint8_t* row, void* stream);
void indexer_scores_fp8(const uint8_t* q_codes, const float* weights_out, const uint8_t* cache_rows, int n, int heads,
                        int head_dim, float* scores, void* stream);

// Clamped squared ReLU with the reference BF16 rounding point.
void clamped_relu2(const float* in, int n, float* out, void* stream);

// One MoE layer's selected experts. blobs: device array of n_exp blob pointers, each blob_bytes; x: [latent];
// weights: [n_exp] routing weights; scratch_h: [n_exp][hidden] float; out: [latent].
void mxfp4_expert_ffn(const uint8_t* const* blobs, int n_exp, const float* x, const float* weights, int latent, int hidden,
                      float* scratch_h, float* out, void* stream);
// Grouped routed experts: for a block's selection entries [start, start+count) sorted by expert, blob_ptrs[e] is
// the blob of entry e, rows[e] its token row and entries[e] its row*topk+sel index.  w1 computes the activation
// for each active entry into h_group, w2 its unweighted latent contribution into partials[entry*latent], and
// combine adds the top-k contributions in selection order into out[rows][latent].
void mxfp4_expert_w1_group(const uint64_t* blob_ptrs, const int32_t* rows, int start, int count, const float* x_rows,
                           float* h_group, int latent, int hidden, void* stream);
void mxfp4_expert_w2_group(const uint64_t* blob_ptrs, const int32_t* entries, int start, int count, const float* h_group,
                           float* partials, int latent, int hidden, void* stream);
void mxfp4_expert_combine(const float* weights, const float* partials, int rows, int topk, int latent, float* out,
                          void* stream);

}  // namespace halo::models::mistral5::kernels
