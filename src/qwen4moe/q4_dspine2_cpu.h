// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Exact CPU reference for Qwen4-35B-A3B DSpine2 (matching dspine_mlx/qwen4/drafter.py).
// Uses BF16 roundings at layer boundaries and FP32 reductions; handles target GGUF GDN
// tiled V-head order via h_gguf = (h_hf & 1) * 16 + (h_hf >> 1).

#pragma once

#include "q4_dspine2_model.h"
#include "q4_quant.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace q4 {
namespace dspine2_cpu_detail {

inline float rbf16(float x) {
    return bf16_to_fp32(fp32_to_bf16(x));
}

inline void rbf16_vec(std::vector<float> & v) {
    for (float & x : v) {
        x = rbf16(x);
    }
}

inline void rms_norm(const float * x, const uint16_t * w, int n, float eps, float * y, bool one_plus = false) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        ss += (double) x[i] * (double) x[i];
    }
    const float inv = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
    for (int i = 0; i < n; ++i) {
        const float wi = w ? (one_plus ? 1.0f + bf16_to_fp32(w[i]) : bf16_to_fp32(w[i])) : 1.0f;
        y[i]           = rbf16(x[i] * inv * wi);
    }
}

inline void lin_bf16(const float * x, const uint16_t * w, int n_in, int n_out, int rows, float * y) {
    for (int r = 0; r < rows; ++r) {
        const float * xr = x + (size_t) r * n_in;
        float *       yr = y + (size_t) r * n_out;
        for (int o = 0; o < n_out; ++o) {
            const uint16_t * wr  = w + (size_t) o * n_in;
            float            acc = 0.0f;
            for (int i = 0; i < n_in; ++i) {
                acc += xr[i] * bf16_to_fp32(wr[i]);
            }
            yr[o] = rbf16(acc);
        }
    }
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline void dflash_conv2(const float * x, const float * a0, const float * a1, const uint16_t * base,
                         int rows, int H, int g_dim, float * y) {
    // base is [2, H]: lag0 at [0..H), lag1 at [H..2H)
    const int n_grp = H / g_dim;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < H; ++i) {
            const int   g    = i / g_dim;
            const float b0   = bf16_to_fp32(base[i]);
            const float b1   = bf16_to_fp32(base[H + i]);
            const float cur  = x[r * H + i];
            const float prev = r > 0 ? x[(r - 1) * H + i] : 0.0f;
            y[r * H + i]     = rbf16((b0 + a0[r * n_grp + g]) * cur + (b1 + a1[r * n_grp + g]) * prev);
        }
    }
}

}  // namespace dspine2_cpu_detail

struct dspine2_cpu_inputs {
    int32_t                                      anchor  = 0;
    int32_t                                      anc_pos = 0;
    bool                                         valid   = false;
    const float *                                h_prev  = nullptr;  // [2048]
    const float *                                aux_prev = nullptr; // [5][2048]
    // Per drafter layer: K, V [nkv, n_sel, hd] row-major FP32
    std::array<const float *, dspine2_model::NL> qsa_k{};
    std::array<const float *, dspine2_model::NL> qsa_v{};
    std::array<int32_t, dspine2_model::NL>       qsa_n{};
    // Per capture layer (0=L34, 1=L38): state [Hv, Dv, Dk] FP32 (gguf_v_head_order selects reorder)
    std::array<const float *, dspine2_model::N_GDN_CAP> gdn_state{};
    std::array<const float *, dspine2_model::N_GDN_CAP> gdn_bnd_x{}; // [3][2048]
    std::array<bool, 3>                                 gdn_bnd_valid = {true, true, true};
    bool                                                gguf_v_head_order = true;
    int32_t                                             vocab_override    = 0;
};

struct dspine2_cpu_trace {
    std::vector<float>   h0, h_raw, scores;  // scores: [B][K_CAND]
    std::vector<int32_t> cand;               // [B][K_CAND]
    std::vector<int32_t> tokens;             // [B]
    std::vector<float>   conf;               // [B]
    std::array<std::vector<float>, dspine2_model::NL> h_in, h_mid, h_mlp;
};

template <class EmbedFn, class HeadMatmulFn, class HeadDotFn>
dspine2_cpu_trace dspine2_cpu_forward(const dspine2_model & dm, const dspine2_cpu_inputs & inp,
                                      EmbedFn embed_row, HeadMatmulFn head_matmul, HeadDotFn head_dot,
                                      int32_t k_cand = dspine2_model::K_CAND) {
    using namespace dspine2_cpu_detail;
    constexpr int H     = dspine2_model::H;
    constexpr int B     = dspine2_model::B;
    constexpr int NQ    = dspine2_model::NQ;
    constexpr int NKV   = dspine2_model::NKV;
    constexpr int HD    = dspine2_model::HD;
    constexpr int RD    = dspine2_model::RD;
    constexpr int FFN   = dspine2_model::FFN;
    constexpr int GHk   = dspine2_model::GDN_HK;
    constexpr int GHv   = dspine2_model::GDN_HV;
    constexpr int GD    = dspine2_model::GDN_HD;
    constexpr int GKD   = dspine2_model::GDN_KD;
    constexpr int GVD   = dspine2_model::GDN_VD;
    constexpr int KC    = dspine2_model::CORE_K;
    constexpr int TOPM  = dspine2_model::TOP_M;
    constexpr int SD    = dspine2_model::SPINE_DIM;
    constexpr int SH    = dspine2_model::SPINE_H;
    constexpr int SHD   = SD / SH;
    constexpr int TFFN  = dspine2_model::TAIL_FFN;
    const float   eps   = dm.cfg().rms_norm_eps;
    const float   theta = dm.cfg().rope_theta;
    const bool    valid = inp.valid;

    dspine2_cpu_trace tr;

    // Gather core tables once (for oracle/unit test callers)
    std::vector<float> emb_core((size_t) KC * H), lm_core((size_t) KC * H);
    for (int i = 0; i < KC; ++i) {
        const int32_t id = dm.core_ids()[(size_t) i];
        embed_row(id, emb_core.data() + (size_t) i * H);
        // lm_core gathered via head_dot? Callers typically share emb/lm tables or provide via separate helper.
    }
    (void) lm_core;

    // 1. Entry
    std::vector<float> raw_e(H);
    embed_row(inp.anchor, raw_e.data());
    rbf16_vec(raw_e);

    std::vector<float> h_prev(H, 0.0f);
    if (inp.h_prev) {
        for (int i = 0; i < H; ++i) h_prev[i] = rbf16(inp.h_prev[i]);
    }
    std::vector<float> aux_cat(dspine2_model::N_AUX * H, 0.0f);
    if (valid && inp.aux_prev) {
        for (int j = 0; j < dspine2_model::N_AUX; ++j) {
            std::vector<float> aj(H);
            for (int i = 0; i < H; ++i) aj[i] = rbf16(inp.aux_prev[j * H + i]);
            rms_norm(aj.data(), dm.aux_norms[(size_t) j], H, eps, aux_cat.data() + j * H);
        }
    }
    std::vector<float> aux_lat(dspine2_model::AUX_RANK);
    lin_bf16(aux_cat.data(), dm.aux_down, dspine2_model::N_AUX * H, dspine2_model::AUX_RANK, 1, aux_lat.data());
    for (float & v : aux_lat) v = rbf16(silu(v));
    std::vector<float> aux_delta(H), h_fused(H);
    lin_bf16(aux_lat.data(), dm.aux_up, dspine2_model::AUX_RANK, H, 1, aux_delta.data());
    for (int i = 0; i < H; ++i) h_fused[i] = rbf16(h_prev[i] + aux_delta[i]);

    double e_sq = 0.0;
    for (int i = 0; i < H; ++i) e_sq += (double) raw_e[i] * (double) raw_e[i];
    e_sq /= (double) H;
    const float anc_rms = std::sqrt(std::max((float) e_sq, 1e-6f));
    const float e_inv   = 1.0f / std::sqrt((float) e_sq + eps);

    std::vector<float> mtp_cat(2 * H, 0.0f), si_cat(2 * H, 0.0f);
    for (int i = 0; i < H; ++i) {
        mtp_cat[i] = rbf16(raw_e[i] * e_inv * bf16_to_fp32(dm.mtp_enorm[i]));
        si_cat[i]  = rbf16(raw_e[i] * e_inv * bf16_to_fp32(dm.si_enorm[i]));
    }
    if (valid) {
        rms_norm(h_fused.data(), dm.mtp_hnorm, H, eps, mtp_cat.data() + H);
        rms_norm(h_fused.data(), dm.si_hnorm, H, eps, si_cat.data() + H);
    }
    std::vector<float> mtp_delta(H);
    lin_bf16(mtp_cat.data(), dm.mtp_eh_folded.data(), 2 * H, H, 1, mtp_delta.data());

    std::vector<float> si_lat(6 * dspine2_model::SLOT_RANK);
    lin_bf16(si_cat.data(), dm.si_down, 2 * H, 6 * dspine2_model::SLOT_RANK, 1, si_lat.data());
    for (float & v : si_lat) v = rbf16(silu(v));

    std::vector<float> taps6(6 * H, 0.0f);
    if (valid && inp.aux_prev) {
        for (int j = 0; j < 5; ++j)
            for (int i = 0; i < H; ++i) taps6[j * H + i] = rbf16(inp.aux_prev[j * H + i]);
        for (int i = 0; i < H; ++i) taps6[5 * H + i] = h_prev[i];
    }
    std::vector<float> base_ctx(H);
    lin_bf16(taps6.data(), dm.ctx_proj, 6 * H, H, 1, base_ctx.data());

    std::array<std::vector<float>, dspine2_model::NL> ctx_delta;
    for (int l = 0; l < dspine2_model::NL; ++l) {
        std::vector<float> raw_ctx(H), ctx_n(H);
        for (int i = 0; i < H; ++i) {
            float rc = 0.0f;
            for (int j = 0; j < 6; ++j) rc += dm.probs_5x6[(size_t) (l * 6 + j)] * taps6[j * H + i];
            raw_ctx[i] = rbf16(base_ctx[i] + rbf16(rc));
        }
        rms_norm(raw_ctx.data(), dm.ctx_norm, H, eps, ctx_n.data());
        ctx_delta[(size_t) l].resize(H);
        lin_bf16(ctx_n.data(), dm.ctx_inject_folded[(size_t) l].data(), H, H, 1, ctx_delta[(size_t) l].data());
    }

    std::vector<float> h(B * H, 0.0f), hn(B * H, 0.0f);
    for (int i = 0; i < H; ++i) {
        h[i] = valid ? rbf16(raw_e[i] + mtp_delta[i]) : raw_e[i];
    }
    for (int j = 0; j < 6; ++j) {
        const float *    sl_j = si_lat.data() + j * dspine2_model::SLOT_RANK;
        const uint16_t * up_j = dm.si_up + (size_t) j * dspine2_model::SLOT_RANK * H;
        for (int i = 0; i < H; ++i) {
            float td = 0.0f;
            for (int r = 0; r < dspine2_model::SLOT_RANK; ++r) {
                td += sl_j[r] * bf16_to_fp32(up_j[(size_t) r * H + i]);
            }
            const float td16 = rbf16(td);
            h[(j + 1) * H + i] = rbf16(anc_rms * (bf16_to_fp32(dm.si_embed[(size_t) j * H + i]) + td16));
        }
    }
    if (valid) {
        for (int r = 0; r < B; ++r)
            for (int i = 0; i < H; ++i) h[r * H + i] = rbf16(h[r * H + i] + ctx_delta[0][i]);
    }
    tr.h0 = h;
    for (int r = 0; r < B; ++r) rms_norm(h.data() + r * H, dm.layers[0].in_norm, H, eps, hn.data() + r * H);

    // RoPE cos/sin [B][RD/2]
    constexpr int HALF = RD / 2;
    std::array<float, HALF> inv_freq{};
    for (int i = 0; i < HALF; ++i) {
        inv_freq[i] = 1.0f / std::pow(theta, (float) (2 * i) / (float) RD);
    }
    std::array<float, B * HALF> cos_t{}, sin_t{};
    for (int r = 0; r < B; ++r) {
        const float pos = (float) (inp.anc_pos + r);
        for (int i = 0; i < HALF; ++i) {
            const float ang = pos * inv_freq[i];
            cos_t[r * HALF + i] = std::cos(ang);
            sin_t[r * HALF + i] = std::sin(ang);
        }
    }

    auto qk_prep = [&](const float * x, int nh, const uint16_t * norm_w, const uint16_t * q_scale, float * out) {
        for (int r = 0; r < B; ++r) {
            for (int hh = 0; hh < nh; ++hh) {
                const float * xr = x + (r * nh + hh) * HD;
                float *       yr = out + (r * nh + hh) * HD;
                double        ss = 0.0;
                for (int d = 0; d < HD; ++d) ss += (double) xr[d] * (double) xr[d];
                const float inv = 1.0f / std::sqrt((float) (ss / (double) HD) + eps);
                std::array<float, HD> xn{};
                for (int d = 0; d < HD; ++d) xn[d] = rbf16(xr[d] * inv * (1.0f + bf16_to_fp32(norm_w[d])));
                for (int i = 0; i < HALF; ++i) {
                    const float x1 = xn[i], x2 = xn[i + HALF];
                    const float c = cos_t[r * HALF + i], s = sin_t[r * HALF + i];
                    float r1 = rbf16(x1 * c - x2 * s);
                    float r2 = rbf16(x2 * c + x1 * s);
                    if (q_scale) {
                        r1 = rbf16(r1 * rbf16(1.0f + bf16_to_fp32(q_scale[hh * HD + i])));
                        r2 = rbf16(r2 * rbf16(1.0f + bf16_to_fp32(q_scale[hh * HD + i + HALF])));
                    }
                    yr[i]        = r1;
                    yr[i + HALF] = r2;
                }
                for (int d = RD; d < HD; ++d) {
                    yr[d] = q_scale ? rbf16(xn[d] * rbf16(1.0f + bf16_to_fp32(q_scale[hh * HD + d]))) : xn[d];
                }
            }
        }
    };

    // Core-8192 lm_head rows obtained through head_matmul on identity? No, only use QSP when core_lm callback given;
    // keep bridge_run helper cleanly callable with core_emb / core_lm.
    std::vector<float> tmp_ak(B * dspine2_model::CONV_PROJ);
    std::vector<float> hn_conv(B * H);
    std::vector<float> qg(B * NQ * 2 * HD), q(B * NQ * HD), gate(B * NQ * HD);
    std::vector<float> k_raw(B * NKV * HD), v_blk(B * NKV * HD), k_blk(B * NKV * HD);

    for (int li = 0; li < dspine2_model::NL; ++li) {
        tr.h_in[(size_t) li] = h;
        const auto & L = dm.layers[(size_t) li];
        std::vector<float> res_attn = h;

        lin_bf16(hn.data(), L.attn_proj, H, dspine2_model::CONV_PROJ, B, tmp_ak.data());
        std::vector<float> a0(B * dspine2_model::CONV_G), a1(B * dspine2_model::CONV_G);
        std::vector<float> a2(B * dspine2_model::CONV_G), a3(B * dspine2_model::CONV_G);
        for (int r = 0; r < B; ++r) {
            const float * akr = tmp_ak.data() + r * dspine2_model::CONV_PROJ;
            std::copy_n(akr + 0 * 128, 128, a0.data() + r * 128);
            std::copy_n(akr + 1 * 128, 128, a1.data() + r * 128);
            std::copy_n(akr + 2 * 128, 128, a2.data() + r * 128);
            std::copy_n(akr + 3 * 128, 128, a3.data() + r * 128);
        }
        dflash_conv2(hn.data(), a0.data(), a1.data(), L.attn_base, B, H, 16, hn_conv.data());

        // QSA reader
        lin_bf16(hn_conv.data(), L.wq, H, NQ * 2 * HD, B, qg.data());
        for (int r = 0; r < B; ++r) {
            for (int hh = 0; hh < NQ; ++hh) {
                std::copy_n(qg.data() + (r * NQ + hh) * 2 * HD, HD, q.data() + (r * NQ + hh) * HD);
                std::copy_n(qg.data() + (r * NQ + hh) * 2 * HD + HD, HD, gate.data() + (r * NQ + hh) * HD);
            }
        }
        lin_bf16(hn_conv.data(), L.wk, H, NKV * HD, B, k_raw.data());
        lin_bf16(hn_conv.data(), L.wv, H, NKV * HD, B, v_blk.data());
        qk_prep(q.data(), NQ, L.q_norm, L.q_scale, q.data());
        qk_prep(k_raw.data(), NKV, L.k_norm, nullptr, k_blk.data());

        const float scale = 1.0f / std::sqrt((float) HD);
        const int   n_pre = valid && inp.qsa_k[(size_t) li] && inp.qsa_v[(size_t) li] ? inp.qsa_n[(size_t) li] : 0;
        std::vector<float> ao_heads(B * NQ * HD, 0.0f);
        const int gqa = NQ / NKV;
        for (int hh = 0; hh < NQ; ++hh) {
            const int kvh  = hh / gqa;
            const float sk = L.sink_logits[hh];
            for (int r = 0; r < B; ++r) {
                const float * qr = q.data() + (r * NQ + hh) * HD;
                std::array<float, B> sb{};
                float mx_b = -std::numeric_limits<float>::infinity();
                for (int c = 0; c <= r; ++c) {
                    const float * kc = k_blk.data() + (c * NKV + kvh) * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qr[d] * kc[d];
                    sb[c] = dot * scale;
                    mx_b  = std::max(mx_b, sb[c]);
                }
                float sum_b = 0.0f;
                for (int c = 0; c <= r; ++c) sum_b += std::exp(sb[c] - mx_b);
                const float lse_b = mx_b + std::log(sum_b);
                std::array<float, HD> ob{};
                for (int c = 0; c <= r; ++c) {
                    const float w = std::exp(sb[c] - lse_b);
                    const float * vc = v_blk.data() + (c * NKV + kvh) * HD;
                    for (int d = 0; d < HD; ++d) ob[d] += w * vc[d];
                }
                std::array<float, HD> op{};
                float lse_p = -std::numeric_limits<float>::infinity();
                if (n_pre > 0) {
                    std::vector<float> sp((size_t) n_pre);
                    float mx_p = -std::numeric_limits<float>::infinity();
                    std::array<float, HD> qb{};
                    for (int d = 0; d < HD; ++d) qb[d] = rbf16(qr[d] * scale);
                    const float * kp_base = inp.qsa_k[(size_t) li] + (size_t) kvh * n_pre * HD;
                    const float * vp_base = inp.qsa_v[(size_t) li] + (size_t) kvh * n_pre * HD;
                    for (int c = 0; c < n_pre; ++c) {
                        const float * kc = kp_base + (size_t) c * HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qb[d] * rbf16(kc[d]);
                        sp[(size_t) c] = dot;
                        mx_p           = std::max(mx_p, dot);
                    }
                    float sum_p = 0.0f;
                    for (int c = 0; c < n_pre; ++c) sum_p += std::exp(sp[(size_t) c] - mx_p);
                    lse_p = mx_p + std::log(sum_p);
                    for (int c = 0; c < n_pre; ++c) {
                        const float w = rbf16(std::exp(sp[(size_t) c] - lse_p));
                        const float * vc = vp_base + (size_t) c * HD;
                        for (int d = 0; d < HD; ++d) op[d] += w * rbf16(vc[d]);
                    }
                }
                const float lse_kv  = n_pre > 0 ? std::max(lse_p, lse_b) + std::log(std::exp(lse_p - std::max(lse_p, lse_b)) + std::exp(lse_b - std::max(lse_p, lse_b))) : lse_b;
                const float lse_all = std::max(lse_kv, sk) + std::log(std::exp(lse_kv - std::max(lse_kv, sk)) + std::exp(sk - std::max(lse_kv, sk)));
                const float wb      = std::exp(lse_b - lse_all);
                const float wp      = n_pre > 0 ? std::exp(lse_p - lse_all) : 0.0f;
                const float * gr    = gate.data() + (r * NQ + hh) * HD;
                float *       out   = ao_heads.data() + (r * NQ + hh) * HD;
                for (int d = 0; d < HD; ++d) {
                    const float od = wb * ob[d] + wp * op[d];
                    out[d]         = rbf16(od * sigmoid(gr[d]));
                }
            }
        }
        std::vector<float> ao(B * H);
        lin_bf16(ao_heads.data(), L.wo, NQ * HD, H, B, ao.data());
        // o_adapt residual
        std::vector<float> oad_lat(B * 256), oad_up(B * H);
        lin_bf16(ao.data(), L.o_adapt_down, H, 256, B, oad_lat.data());
        for (float & v : oad_lat) v = rbf16(silu(v));
        lin_bf16(oad_lat.data(), L.o_adapt_up, 256, H, B, oad_up.data());
        for (int i = 0; i < B * H; ++i) ao[i] = rbf16(ao[i] + oad_up[i]);

        // GDN reader (layers 2, 3, 4)
        if (L.gdn.mode != dspine2_gdn_mode::none) {
            const auto & g       = L.gdn;
            const int    ci      = g.cap_idx;
            const float * S_ptr  = valid ? inp.gdn_state[(size_t) ci] : nullptr;
            const float * bnd_x  = inp.gdn_bnd_x[(size_t) ci];
            const float  gscale  = 1.0f / std::sqrt((float) GD);

            std::vector<float> q_d(B * GKD), z(B * GVD), q_bnd(3 * GKD, 0.0f);
            lin_bf16(hn_conv.data(), g.wq, H, GKD, B, q_d.data());
            lin_bf16(hn_conv.data(), g.wz, H, GVD, B, z.data());
            if (bnd_x) {
                std::vector<float> bx16(3 * H);
                for (int i = 0; i < 3 * H; ++i) bx16[i] = rbf16(bnd_x[i]);
                lin_bf16(bx16.data(), g.wq, H, GKD, 3, q_bnd.data());
            }
            auto conv4 = [&](const float * cur, const float * bnd, const uint16_t * cw, int ch, std::vector<float> & out) {
                out.assign((size_t) B * ch, 0.0f);
                for (int r = 0; r < B; ++r) {
                    for (int c = 0; c < ch; ++c) {
                        float acc = 0.0f;
                        for (int tap = 0; tap < 4; ++tap) {
                            const int idx = r + tap;  // 0..2 bnd, 3..3+B-1 cur
                            float val = 0.0f;
                            if (idx < 3) {
                                if (inp.gdn_bnd_valid[(size_t) idx] && bnd) val = bnd[idx * ch + c];
                            } else {
                                val = cur[(idx - 3) * ch + c];
                            }
                            acc += bf16_to_fp32(cw[(size_t) c * 4 + tap]) * val;
                        }
                        out[(size_t) r * ch + c] = acc;
                    }
                }
            };
            auto l2n = [&](float * x) {
                float ss = 0.0f;
                for (int d = 0; d < GD; ++d) ss += x[d] * x[d];
                const float inv = 1.0f / std::sqrt(ss + 1e-6f);
                for (int d = 0; d < GD; ++d) x[d] *= inv;
            };
            auto state_head_ptr = [&](int h_hf) -> const float * {
                if (!S_ptr) return nullptr;
                const int h_src = inp.gguf_v_head_order ? ((h_hf & 1) * GHk + (h_hf >> 1)) : h_hf;
                return S_ptr + (size_t) h_src * GD * GD;
            };

            std::vector<float> o_gdn((size_t) B * GHv * GD, 0.0f);
            if (g.mode == dspine2_gdn_mode::readonly) {
                std::vector<float> qc;
                conv4(q_d.data(), q_bnd.data(), g.conv_q, GKD, qc);
                for (int r = 0; r < B; ++r) {
                    for (int kh = 0; kh < GHk; ++kh) {
                        std::array<float, GD> qv{};
                        for (int d = 0; d < GD; ++d) qv[d] = silu(qc[(size_t) r * GKD + kh * GD + d]);
                        l2n(qv.data());
                        for (int rep = 0; rep < 2; ++rep) {
                            const int     hh = kh * 2 + rep;
                            const float * Sh = state_head_ptr(hh);
                            if (!Sh) continue;
                            float * oh = o_gdn.data() + (size_t) (r * GHv + hh) * GD;
                            for (int vd = 0; vd < GD; ++vd) {
                                float dot = 0.0f;
                                for (int kd = 0; kd < GD; ++kd) {
                                    dot += rbf16(qv[kd]) * rbf16(Sh[vd * GD + kd]);
                                }
                                oh[vd] = dot * gscale;
                            }
                        }
                    }
                }
            } else {
                constexpr int KVD = GKD + GVD;
                std::vector<float> kv(B * KVD), kv_bnd(3 * KVD, 0.0f), a(B * GHv), b(B * GHv);
                lin_bf16(hn_conv.data(), g.wkv, H, KVD, B, kv.data());
                lin_bf16(hn_conv.data(), g.wa, H, GHv, B, a.data());
                lin_bf16(hn_conv.data(), g.wb, H, GHv, B, b.data());
                if (bnd_x) {
                    std::vector<float> bx16(3 * H);
                    for (int i = 0; i < 3 * H; ++i) bx16[i] = rbf16(bnd_x[i]);
                    lin_bf16(bx16.data(), g.wkv, H, KVD, 3, kv_bnd.data());
                }
                std::vector<float> qc, kvc;
                conv4(q_d.data(), q_bnd.data(), g.conv_q, GKD, qc);
                conv4(kv.data(), kv_bnd.data(), g.conv_kv, KVD, kvc);

                for (int hh = 0; hh < GHv; ++hh) {
                    const int kh = hh / 2;
                    float qh[B][GD], khv[B][GD], vh[B][GD], gh[B], bh[B], cg[B];
                    for (int r = 0; r < B; ++r) {
                        for (int d = 0; d < GD; ++d) {
                            qh[r][d]  = silu(qc[(size_t) r * GKD + kh * GD + d]);
                            khv[r][d] = silu(kvc[(size_t) r * KVD + kh * GD + d]);
                            vh[r][d]  = silu(kvc[(size_t) r * KVD + GKD + hh * GD + d]);
                        }
                        l2n(qh[r]);
                        l2n(khv[r]);
                        const float xsp = a[r * GHv + hh] + g.dt_bias[hh];
                        const float sp  = xsp > 20.0f ? xsp : std::log1p(std::exp(std::min(xsp, 20.0f)));
                        gh[r]           = -std::exp(g.a_log[hh]) * sp;
                        bh[r]           = sigmoid(b[r * GHv + hh]);
                        cg[r]           = r > 0 ? cg[r - 1] + gh[r] : gh[r];
                    }
                    // 7x7 compact-WY: inv = (I - L)(I + L^2)(I + L^4)
                    float Lmat[B][B] = {}, pd[B][B] = {};
                    for (int i = 0; i < B; ++i) {
                        for (int j = 0; j < i; ++j) {
                            pd[i][j] = std::exp(cg[i] - cg[j]);
                            float kk = 0.0f;
                            for (int d = 0; d < GD; ++d) kk += khv[i][d] * khv[j][d];
                            Lmat[i][j] = kk * bh[i] * pd[i][j];
                        }
                    }
                    auto matmulB = [](const float A[B][B], const float Bm[B][B], float C[B][B]) {
                        for (int i = 0; i < B; ++i)
                            for (int j = 0; j < B; ++j) {
                                float s = 0.0f;
                                for (int k = 0; k < B; ++k) s += A[i][k] * Bm[k][j];
                                C[i][j] = s;
                            }
                    };
                    float eye[B][B] = {}, imL[B][B] = {}, L2[B][B] = {}, ipL2[B][B] = {}, L4[B][B] = {}, ipL4[B][B] = {};
                    for (int i = 0; i < B; ++i) eye[i][i] = 1.0f;
                    matmulB(Lmat, Lmat, L2);
                    matmulB(L2, L2, L4);
                    for (int i = 0; i < B; ++i)
                        for (int j = 0; j < B; ++j) {
                            imL[i][j]  = eye[i][j] - Lmat[i][j];
                            ipL2[i][j] = eye[i][j] + L2[i][j];
                            ipL4[i][j] = eye[i][j] + L4[i][j];
                        }
                    float tmp[B][B] = {}, inv[B][B] = {};
                    matmulB(imL, ipL2, tmp);
                    matmulB(tmp, ipL4, inv);

                    const float * Sh = state_head_ptr(hh);
                    float rq[B][GD] = {}, rk[B][GD] = {}, rhs[B][GD] = {}, delta[B][GD] = {};
                    if (Sh) {
                        for (int r = 0; r < B; ++r) {
                            for (int vd = 0; vd < GD; ++vd) {
                                float sq = 0.0f, sk = 0.0f;
                                for (int kd = 0; kd < GD; ++kd) {
                                    const float sv = rbf16(Sh[vd * GD + kd]);
                                    sq += rbf16(qh[r][kd]) * sv;
                                    sk += rbf16(khv[r][kd]) * sv;
                                }
                                rq[r][vd] = sq;
                                rk[r][vd] = sk;
                            }
                        }
                    }
                    for (int r = 0; r < B; ++r) {
                        const float ecg = std::exp(cg[r]);
                        for (int vd = 0; vd < GD; ++vd) rhs[r][vd] = (vh[r][vd] - rk[r][vd] * ecg) * bh[r];
                    }
                    for (int i = 0; i < B; ++i)
                        for (int vd = 0; vd < GD; ++vd) {
                            float s = 0.0f;
                            for (int j = 0; j <= i; ++j) s += inv[i][j] * rhs[j][vd];
                            delta[i][vd] = s;
                        }
                    for (int i = 0; i < B; ++i) {
                        const float ecg = std::exp(cg[i]);
                        float * oh = o_gdn.data() + (size_t) (i * GHv + hh) * GD;
                        for (int vd = 0; vd < GD; ++vd) {
                            float intra = 0.0f;
                            for (int j = 0; j <= i; ++j) {
                                float qk = 0.0f;
                                for (int d = 0; d < GD; ++d) qk += qh[i][d] * khv[j][d];
                                intra += (qk * gscale) * (pd[i][j] + (i == j ? 1.0f : 0.0f)) * delta[j][vd];
                            }
                            oh[vd] = rq[i][vd] * gscale * ecg + intra;
                        }
                    }
                }
            }
            std::vector<float> og(B * GVD), gdn_out(B * H);
            for (int r = 0; r < B; ++r) {
                for (int hh = 0; hh < GHv; ++hh) {
                    const float * oh = o_gdn.data() + (size_t) (r * GHv + hh) * GD;
                    const float * zh = z.data() + (size_t) (r * GHv + hh) * GD;
                    double        ss = 0.0;
                    for (int d = 0; d < GD; ++d) ss += (double) oh[d] * (double) oh[d];
                    const float inv = 1.0f / std::sqrt((float) (ss / (double) GD) + eps);
                    for (int d = 0; d < GD; ++d) {
                        og[(size_t) (r * GHv + hh) * GD + d] =
                            rbf16(oh[d] * inv * bf16_to_fp32(g.norm_w[d]) * sigmoid(zh[d]));
                    }
                }
            }
            lin_bf16(og.data(), dm.gdn_out_folded[(size_t) li].data(), GVD, H, B, gdn_out.data());
            for (int i = 0; i < B * H; ++i) ao[i] = rbf16(ao[i] + gdn_out[i]);
        }

        std::vector<float> ao_conv(B * H);
        dflash_conv2(ao.data(), a2.data(), a3.data(), L.attn_base + 2 * H, B, H, 16, ao_conv.data());
        for (int i = 0; i < B * H; ++i) h[i] = rbf16(res_attn[i] + ao_conv[i]);

        // Pre-MLP QSP bridge (layers 3 & 4)
        for (int hop = 0; hop < 2; ++hop) {
            if (dm.cfg().qsp_hop_layers[(size_t) hop] != li) continue;
            const auto & hv = dm.hops[(size_t) hop];
            std::vector<float> hq((B - 1) * H), gd((B - 1) * dspine2_model::QSP_RANK),
                dn((B - 1) * dspine2_model::QSP_RANK), sw((B - 1) * dspine2_model::QSP_RANK),
                up((B - 1) * H), h_q((B - 1) * H);
            for (int r = 0; r < B - 1; ++r) rms_norm(h.data() + r * H, hv.read_norm, H, eps, hq.data() + r * H);
            lin_bf16(hq.data(), hv.read_gate, H, dspine2_model::QSP_RANK, B - 1, gd.data());
            lin_bf16(hq.data(), hv.read_down, H, dspine2_model::QSP_RANK, B - 1, dn.data());
            for (size_t i = 0; i < sw.size(); ++i) sw[i] = rbf16(silu(gd[i]) * dn[i]);
            lin_bf16(sw.data(), dm.bridge_read_up_folded[(size_t) hop].data(), dspine2_model::QSP_RANK, H, B - 1, up.data());
            for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = rbf16(hq[i] + up[i]);

            const int32_t V_q = inp.vocab_override > 0 ? inp.vocab_override : dm.cfg().vocab_size;
            std::vector<float> full_logits((size_t) (B - 1) * V_q);
            head_matmul(h_q.data(), B - 1, full_logits.data());
            std::vector<float> e_in(B * H);
            std::copy_n(raw_e.data(), H, e_in.data());
            for (int r = 0; r < B - 1; ++r) {
                std::array<std::pair<float, int>, TOPM> top{};
                std::vector<int> idx(KC);
                std::iota(idx.begin(), idx.end(), 0);
                const float * lr = full_logits.data() + (size_t) r * V_q;
                std::partial_sort(idx.begin(), idx.begin() + TOPM, idx.end(), [&](int x, int y) {
                    const float lx = rbf16(lr[dm.core_ids()[(size_t) x] % V_q]);
                    const float ly = rbf16(lr[dm.core_ids()[(size_t) y] % V_q]);
                    return lx == ly ? x < y : lx > ly;
                });
                float mx = rbf16(lr[dm.core_ids()[(size_t) idx[0]] % V_q]) * hv.beta;
                float sum = 0.0f;
                for (int m = 0; m < TOPM; ++m) {
                    const float lv = rbf16(lr[dm.core_ids()[(size_t) idx[m]] % V_q]);
                    top[m] = {std::exp(lv * hv.beta - mx), idx[m]};
                    sum += top[m].first;
                }
                float * dst = e_in.data() + (size_t) (r + 1) * H;
                std::fill_n(dst, H, 0.0f);
                for (int m = 0; m < TOPM; ++m) {
                    const float pw = rbf16(top[m].first / sum);
                    const float * er = emb_core.data() + (size_t) top[m].second * H;
                    for (int d = 0; d < H; ++d) dst[d] += pw * er[d];
                }
                for (int d = 0; d < H; ++d) dst[d] = rbf16(dst[d]);
            }
            // Causal 8-head ALiBi spine
            std::vector<float> hsn(B * H), een(B * H), q_sp(B * SD), k_sp(B * SD), v_sp(B * SD);
            for (int r = 0; r < B; ++r) {
                rms_norm(h.data() + r * H, hv.state_norm, H, eps, hsn.data() + r * H);
                rms_norm(e_in.data() + r * H, hv.emb_norm, H, eps, een.data() + r * H);
            }
            lin_bf16(hsn.data(), dm.spine_q, H, SD, B, q_sp.data());
            lin_bf16(een.data(), dm.spine_k, H, SD, B, k_sp.data());
            lin_bf16(een.data(), dm.spine_v, H, SD, B, v_sp.data());
            std::vector<float> u(B * SD, 0.0f);
            const float sp_scale = 1.0f / std::sqrt((float) SHD);
            for (int hh = 0; hh < SH; ++hh) {
                const float slope = -0.25f * std::pow(2.0f, (float) hh / (float) (SH - 1));
                for (int i = 0; i < B; ++i) {
                    std::array<float, B> sc{};
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j <= i; ++j) {
                        float dot = 0.0f;
                        for (int d = 0; d < SHD; ++d) dot += q_sp[i * SD + hh * SHD + d] * k_sp[j * SD + hh * SHD + d];
                        sc[j] = dot * sp_scale + slope * (float) (i - j);
                        mx    = std::max(mx, sc[j]);
                    }
                    float sum = 0.0f;
                    for (int j = 0; j <= i; ++j) sum += std::exp(sc[j] - mx);
                    for (int j = 0; j <= i; ++j) {
                        const float pw = std::exp(sc[j] - mx) / sum;
                        for (int d = 0; d < SHD; ++d) u[i * SD + hh * SHD + d] += pw * v_sp[j * SD + hh * SHD + d];
                    }
                }
            }
            rbf16_vec(u);
            std::vector<float> delta(B * H);
            lin_bf16(u.data(), hv.write_proj, SD, H, B, delta.data());
            for (int r = 0; r < B; ++r) {
                double ss = 0.0;
                for (int d = 0; d < H; ++d) ss += (double) h[r * H + d] * (double) h[r * H + d];
                const float rms = std::sqrt(std::max((float) (ss / (double) H), 1e-30f));
                for (int d = 0; d < H; ++d) h[r * H + d] = rbf16(h[r * H + d] + rms * hv.write_scale * delta[r * H + d]);
            }
        }
        tr.h_mid[(size_t) li] = h;

        // MLP
        for (int r = 0; r < B; ++r) rms_norm(h.data() + r * H, L.post_norm, H, eps, hn.data() + r * H);
        std::vector<float> res_mlp = h;
        lin_bf16(hn.data(), L.mlp_proj, H, dspine2_model::CONV_PROJ, B, tmp_ak.data());
        for (int r = 0; r < B; ++r) {
            const float * mkr = tmp_ak.data() + r * dspine2_model::CONV_PROJ;
            std::copy_n(mkr + 0 * 128, 128, a0.data() + r * 128);
            std::copy_n(mkr + 1 * 128, 128, a1.data() + r * 128);
            std::copy_n(mkr + 2 * 128, 128, a2.data() + r * 128);
            std::copy_n(mkr + 3 * 128, 128, a3.data() + r * 128);
        }
        dflash_conv2(hn.data(), a0.data(), a1.data(), L.mlp_base, B, H, 16, hn_conv.data());
        std::vector<float> mg(B * FFN), mu(B * FFN), mo(B * H), mo_conv(B * H);
        lin_bf16(hn_conv.data(), L.mlp_gate, H, FFN, B, mg.data());
        lin_bf16(hn_conv.data(), L.mlp_up, H, FFN, B, mu.data());
        for (int i = 0; i < B * FFN; ++i) mg[i] = rbf16(silu(mg[i]) * mu[i]);
        lin_bf16(mg.data(), L.mlp_down, FFN, H, B, mo.data());
        dflash_conv2(mo.data(), a2.data(), a3.data(), L.mlp_base + 2 * H, B, H, 16, mo_conv.data());
        for (int i = 0; i < B * H; ++i) h[i] = rbf16(res_mlp[i] + mo_conv[i]);
        tr.h_mlp[(size_t) li] = h;

        if (li == dspine2_model::NL - 1) {
            for (int r = 0; r < B; ++r) rms_norm(h.data() + r * H, dm.final_norm, H, eps, hn.data() + r * H);
        } else {
            if (valid) {
                for (int r = 0; r < B; ++r)
                    for (int i = 0; i < H; ++i) h[r * H + i] = rbf16(h[r * H + i] + ctx_delta[(size_t) (li + 1)][i]);
            }
            for (int r = 0; r < B; ++r) rms_norm(h.data() + r * H, dm.layers[(size_t) (li + 1)].in_norm, H, eps, hn.data() + r * H);
        }
    }

    tr.h_raw = hn;
    const int V = inp.vocab_override > 0 ? inp.vocab_override : dm.cfg().vocab_size;
    const int K = std::min(k_cand, V);
    std::vector<float> p1((size_t) B * V);
    head_matmul(hn.data(), B, p1.data());

    tr.cand.resize((size_t) B * K);
    tr.scores.resize((size_t) B * K);
    tr.tokens.resize(B);
    tr.conf.resize(B);

    std::vector<int> order((size_t) V);
    for (int s = 0; s < B; ++s) {
        std::iota(order.begin(), order.end(), 0);
        const float * row = p1.data() + (size_t) s * V;
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
            return row[a] == row[b] ? a < b : row[a] > row[b];
        });
        for (int k = 0; k < K; ++k) tr.cand[(size_t) s * K + k] = order[(size_t) k];
    }

    std::vector<float> h_tail(B * H);
    for (int s = 0; s < B; ++s) rms_norm(hn.data() + s * H, dm.tail_h_norm, H, eps, h_tail.data() + s * H);

    int32_t cur = inp.anchor;
    for (int s = 0; s < B; ++s) {
        std::vector<float> e_cur(H), cat(2 * H), tg(TFFN), tu(TFFN), sw(H), x(H);
        embed_row(cur, e_cur.data());
        rbf16_vec(e_cur);
        std::copy_n(h_tail.data() + s * H, H, cat.data());
        rms_norm(e_cur.data(), dm.tail_embed_norm, H, eps, cat.data() + H);
        lin_bf16(cat.data(), dm.tail_gate_proj, 2 * H, TFFN, 1, tg.data());
        lin_bf16(cat.data(), dm.tail_up_proj, 2 * H, TFFN, 1, tu.data());
        for (int i = 0; i < TFFN; ++i) tg[i] = rbf16(silu(tg[i]) * tu[i]);
        lin_bf16(tg.data(), dm.tail_down_proj, TFFN, H, 1, sw.data());
        for (int i = 0; i < H; ++i) x[i] = rbf16(hn[s * H + i] + sw[i]);

        float * sc = tr.scores.data() + (size_t) s * K;
        head_dot(tr.cand.data() + (size_t) s * K, K, x.data(), sc);
        int best = 0;
        for (int k = 1; k < K; ++k) {
            if (sc[k] > sc[best]) best = k;
        }
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += std::exp(sc[k] - sc[best]);
        tr.conf[(size_t) s]   = 1.0f / sum;
        cur                   = tr.cand[(size_t) s * K + best];
        tr.tokens[(size_t) s] = cur;
    }
    return tr;
}

}  // namespace q4
