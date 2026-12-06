#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "halo/models/qwen4exp/decode/verify.hpp"
#include "halo/kernels/gdn_window.hpp"
#include "halo/models/qwen4exp/kernels/dense_tc.hpp"
#include "halo/models/qwen4exp/kernels/mid_chain.hpp"
#include "halo/kernels/native_mmvq.hpp"
#include "halo/kernels/pdl.hpp"
#include "halo/models/qwen4exp/kernels/verify_kernels.hpp"

namespace halo::core {
using namespace verify_detail;

bool Verifier::WindowRecorder::gdn(int64_t l, const LayerView& v, bool read_q8) {
    using namespace halo::kernels;
    const int n = T;
    float* xm = v_.mixed_;
    // ======================= GDN =======================
    const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                    *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                    *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                    *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                    *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
        !native_of(wout, v.name("ssm_out.weight"), err))
        return false;
    const int64_t gi = gdn_idx[(size_t) l];
    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* qkv = v_.qkv_L_ + (size_t) gi * MT * C;
    float* hb = v_.h_L_ + (size_t) gi * MT * C;
    float* gate = v_.gate_L_ + (size_t) gi * MT * HV;
    float* beta = v_.beta_L_ + (size_t) gi * MT * HV;
    PdlScope ps(pdl);   // the layer's GDN kernels, after the hc read
    // the mid chain (one persistent kernel) where it applies, else the unfused sequence below
    {
    // compute capability 8.9 (--exp mid_ada=0 leaves it out, mid_ada=2 takes z on dense_tc): the unfused sequence
    // below as one persistent kernel with its bits (mid_chain.hpp).  It needs every SM, so the L2 read-ahead beside
    // the previous combine is joined first
    if (!v_.batch_rec_ && !v_.prof_on_ && !read_q8 && !ple_open && !lz_open && n <= kMidChainMaxT &&
        v_.mid_yq_ != nullptr) {
        MidChainArgs ma;
        ma.T = n;
        ma.xq = v_.xq_;
        ma.wq = wqkv->native_data; ma.wz = wg->native_data; ma.wo = wout->native_data;
        ma.type_q = wqkv->native_type; ma.type_z = wg->native_type; ma.type_o = wout->native_type;
        DecRecArgs& ra = ma.rec;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.y = v_.y_;
        ra.yq = v_.mid_yq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
        ma.bo = v_.bo_;
        if (mid_chain_supported(ma)) {
            ma.ord = mid_ord++;
            if (l2a_open) {
                cudaStreamWaitEvent(cs, v_.l2a_join_, 0);
                l2a_open = false;
            }
            mid_chain(ma, cs);
            goto gdn_done;
        }
    }
    if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
    dense_proj(1, wqkv->native_type, wqkv->native_data, v_.xq_, qkv, (int) N, (int) C, n, cs, read_q8 ? nullptr : xm);
    stamp(l, 2);
    }
    if (v_.batch_rec_) {   // each row from its segment's conv history, the slots read from the table
        gdn_conv_l2_seg(v_.segb_, (size_t) gi * gdn_floats + (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                        qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs);
    } else
    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, 0);
    stamp(l, 3);
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate, beta, (int) N, (int) HV,
                 n, cs);
    stamp(l, 4);
    dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs, read_q8 ? nullptr : xm);
    stamp(l, 5);
    // the recurrence from the untouched state over tokens [0, T); outputs only for this group's
    if (v_.batch_rec_) {   // each segment's recurrence from its own slot's state
        gdn_step_norm_seg(v_.segb_, (size_t) gi * gdn_floats, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data,
                          EPS, v_.y_, (int) HK, (int) HV, n, cs);
    } else
    gdn_step_norm_multi(state, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data, EPS, v_.y_, (int) HK,
                        (int) HV, T, nullptr, cs, 0);
    stamp(l, 6);
    native_quantize_q8_1(v_.y_, v_.xq_, (int) ZV, n, cs);
    dense_proj(4, wout->native_type, wout->native_data, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs, v_.y_);
    gdn_done:;
    return true;
}

}  // namespace halo::core
