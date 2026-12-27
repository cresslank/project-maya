// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Qwen4-35B-A3B DSpine2 safetensors + config loader (tencent/Qwen4-35B-A3B-DSpine2-b8).
// Self-contained C++17 reader using mapped_file; zero external dependencies.

#pragma once

#include "q4_os.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

enum class dspine2_gdn_mode : uint8_t {
    none       = 0,
    readonly   = 1,
    inblock_wy = 2,
};

struct dspine2_tensor {
    std::string          name;
    std::string          dtype;  // "BF16", "F32", "I64"
    std::vector<int64_t> shape;
    const uint8_t *      data  = nullptr;
    uint64_t             bytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) {
            n *= d;
        }
        return n;
    }
    const uint16_t * bf16() const { return reinterpret_cast<const uint16_t *>(data); }
    const float *    f32() const { return reinterpret_cast<const float *>(data); }
    const int64_t *  i64() const { return reinterpret_cast<const int64_t *>(data); }
};

struct dspine2_config {
    int32_t hidden_size             = 2048;
    int32_t vocab_size              = 248320;
    int32_t num_layers              = 5;
    int32_t dense_intermediate_size = 6144;
    int32_t num_proposals           = 7;
    int32_t block_size              = 8;
    float   rms_norm_eps            = 1e-6f;
    float   rope_theta              = 10000000.0f;

    // target_layer_ids from config are hooked at id + 1 -> mixer inputs of {20,24,28,32,36}
    std::array<int32_t, 5>          target_layer_ids  = {19, 23, 27, 31, 35};
    std::array<int32_t, 5>          aux_capture_layers = {20, 24, 28, 32, 36};
    std::array<int32_t, 5>          qsa_target_layers = {23, 27, 31, 35, 39};
    int32_t                         qsa_head_dim      = 256;
    int32_t                         qsa_rotary_dim    = 64;
    int32_t                         qsa_num_heads     = 16;
    int32_t                         qsa_num_kv_heads  = 2;
    int32_t                         conv_kernel_size  = 2;
    int32_t                         conv_group_size   = 16;
    int32_t                         aux_fusion_rank   = 512;
    int32_t                         ctx_slot_rank     = 512;

    std::array<int32_t, 5>          gdn_layer_map     = {-1, -1, 34, 34, 38};
    std::array<dspine2_gdn_mode, 5> gdn_modes         = {
        dspine2_gdn_mode::none,
        dspine2_gdn_mode::none,
        dspine2_gdn_mode::readonly,
        dspine2_gdn_mode::inblock_wy,
        dspine2_gdn_mode::inblock_wy,
    };
    int32_t gdn_k_heads = 16;
    int32_t gdn_v_heads = 32;
    int32_t gdn_head_dim = 128;

    int32_t qsp_core_k          = 8192;
    int32_t qsp_top_m           = 16;
    std::array<int32_t, 2> qsp_hop_layers = {3, 4};
    int32_t qsp_translator_rank = 384;
    int32_t qsp_spine_dim       = 512;
    int32_t qsp_num_heads       = 8;

    int32_t tail_intermediate_size = 4096;
    int32_t k_sel                  = 2048;
    int32_t w_loc                  = 512;
    int32_t pass1_topk_cand        = 1024;
    int32_t mask_token_id          = 248077;

    // Distinct GDN target layers used by the drafter: {34, 38}
    static constexpr std::array<int32_t, 2> gdn_capture_layers = {34, 38};
};

class dspine2_model {
  public:
    static constexpr int32_t H          = 2048;
    static constexpr int32_t V          = 248320;
    static constexpr int32_t NL         = 5;
    static constexpr int32_t B          = 7;   // num_proposals (block_size = 8)
    static constexpr int32_t FFN        = 6144;
    static constexpr int32_t NQ         = 16;
    static constexpr int32_t NKV        = 2;
    static constexpr int32_t HD         = 256;
    static constexpr int32_t RD         = 64;
    static constexpr int32_t CONV_G     = 128; // H / 16
    static constexpr int32_t CONV_PROJ  = 512; // 4 * CONV_G
    static constexpr int32_t GDN_HK     = 16;
    static constexpr int32_t GDN_HV     = 32;
    static constexpr int32_t GDN_HD     = 128;
    static constexpr int32_t GDN_KD     = GDN_HK * GDN_HD; // 2048
    static constexpr int32_t GDN_VD     = GDN_HV * GDN_HD; // 4096
    static constexpr int32_t CORE_K     = 8192;
    static constexpr int32_t TOP_M      = 16;
    static constexpr int32_t QSP_RANK   = 384;
    static constexpr int32_t SPINE_DIM  = 512;
    static constexpr int32_t SPINE_H    = 8;
    static constexpr int32_t TAIL_FFN   = 4096;
    static constexpr int32_t K_CAND     = 1024;
    static constexpr int32_t K_SEL      = 2048;
    static constexpr int32_t W_LOC      = 512;
    static constexpr int32_t AUX_RANK   = 512;
    static constexpr int32_t SLOT_RANK  = 512;
    static constexpr int32_t N_AUX      = 5;
    static constexpr int32_t N_GDN_CAP  = 2;

    struct gdn_tensors {
        dspine2_gdn_mode mode       = dspine2_gdn_mode::none;
        int32_t          target_lid = -1;
        int32_t          cap_idx    = -1;  // 0 for L34, 1 for L38
        const uint16_t * wq         = nullptr;  // [2048, 2048]
        const uint16_t * wz         = nullptr;  // [4096, 2048]
        const uint16_t * conv_q     = nullptr;  // [2048, 4] BF16
        const uint16_t * norm_w     = nullptr;  // [128]
        const uint16_t * out_proj   = nullptr;  // [2048, 4096]
        const float *    base_scale = nullptr;  // [2048] F32 (clsm_gate.base_scale)
        // inblock_wy only
        const uint16_t * wkv        = nullptr;  // [6144, 2048]
        const uint16_t * wa         = nullptr;  // [32, 2048]
        const uint16_t * wb         = nullptr;  // [32, 2048]
        const uint16_t * conv_kv    = nullptr;  // [6144, 4] BF16
        const float *    dt_bias    = nullptr;  // [32] F32
        const float *    a_log      = nullptr;  // [32] F32
    };

    struct layer_tensors {
        int32_t          qsa_lid      = -1;
        const uint16_t * in_norm      = nullptr;  // [2048]
        const uint16_t * post_norm    = nullptr;  // [2048]
        const uint16_t * attn_base    = nullptr;  // [2, 2, 2048]
        const uint16_t * attn_proj    = nullptr;  // [512, 2048]
        const uint16_t * mlp_base     = nullptr;  // [2, 2, 2048]
        const uint16_t * mlp_proj     = nullptr;  // [512, 2048]
        const uint16_t * ctx_proj     = nullptr;  // [2048, 2048]
        const uint16_t * ctx_gate     = nullptr;  // [2048]
        const uint16_t * wq           = nullptr;  // [8192, 2048]
        const uint16_t * wk           = nullptr;  // [512, 2048]
        const uint16_t * wv           = nullptr;  // [512, 2048]
        const uint16_t * wo           = nullptr;  // [2048, 4096]
        const uint16_t * q_norm       = nullptr;  // [256] (1 + w)
        const uint16_t * k_norm       = nullptr;  // [256] (1 + w)
        const uint16_t * q_scale      = nullptr;  // [16, 256] (1 + w)
        const float *    sink_logits  = nullptr;  // [16] F32
        const uint16_t * o_adapt_down = nullptr;  // [256, 2048]
        const uint16_t * o_adapt_up   = nullptr;  // [2048, 256]
        const uint16_t * mlp_gate     = nullptr;  // [6144, 2048]
        const uint16_t * mlp_up       = nullptr;  // [6144, 2048]
        const uint16_t * mlp_down     = nullptr;  // [2048, 6144]
        gdn_tensors      gdn;
    };

    struct hop_tensors {
        const uint16_t * read_norm  = nullptr;  // [2048]
        const uint16_t * read_gate  = nullptr;  // [384, 2048]
        const uint16_t * read_down  = nullptr;  // [384, 2048]
        const uint16_t * read_up    = nullptr;  // [2048, 384]
        const uint16_t * emb_norm   = nullptr;  // [2048]
        const uint16_t * state_norm = nullptr;  // [2048]
        const uint16_t * write_proj = nullptr;  // [2048, 512]
        float            beta       = 1.0f;
        float            write_scale = 0.0f;
        float            read_res_scale = 0.0f;
    };

    explicit dspine2_model(const std::string & path);

    const dspine2_config &                cfg() const { return cfg_; }
    const std::string &                   weights_path() const { return weights_path_; }
    const std::vector<int32_t> &          core_ids() const { return core_ids_; }

    // Entry
    std::array<const uint16_t *, N_AUX>   aux_norms{};
    const uint16_t *                      aux_down    = nullptr;  // [512, 10240]
    const uint16_t *                      aux_up      = nullptr;  // [2048, 512]
    const uint16_t *                      mtp_enorm   = nullptr;  // [2048]
    const uint16_t *                      mtp_hnorm   = nullptr;  // [2048]
    const uint16_t *                      mtp_eh_proj = nullptr;  // [2048, 4096]
    const uint16_t *                      mtp_gate    = nullptr;  // [2048]
    const uint16_t *                      si_enorm    = nullptr;  // [2048]
    const uint16_t *                      si_hnorm    = nullptr;  // [2048]
    const uint16_t *                      si_down     = nullptr;  // [3072, 4096]
    const uint16_t *                      si_up       = nullptr;  // [6, 512, 2048]
    const uint16_t *                      si_embed    = nullptr;  // [6, 2048]
    const uint16_t *                      ctx_proj    = nullptr;  // [2048, 12288]
    const uint16_t *                      ctx_norm    = nullptr;  // [2048]
    const float *                         layer_fusion_weights = nullptr;  // [5, 6] F32

    // Transformer layers
    std::array<layer_tensors, NL>         layers{};
    const uint16_t *                      final_norm  = nullptr;  // [2048]

    // QSP bridge
    const uint16_t *                      spine_q     = nullptr;  // [512, 2048]
    const uint16_t *                      spine_k     = nullptr;  // [512, 2048]
    const uint16_t *                      spine_v     = nullptr;  // [512, 2048]
    std::array<hop_tensors, 2>            hops{};

    // Tail corrector
    const uint16_t *                      tail_h_norm     = nullptr;  // [2048]
    const uint16_t *                      tail_embed_norm = nullptr;  // [2048]
    const uint16_t *                      tail_gate_proj  = nullptr;  // [4096, 4096]
    const uint16_t *                      tail_up_proj    = nullptr;  // [4096, 4096]
    const uint16_t *                      tail_down_proj  = nullptr;  // [2048, 4096]

    // Access by raw name (for tests/inspection)
    const dspine2_tensor *                find(const std::string & name) const;
    size_t                                tensor_count() const { return tensors_.size(); }

    // Pre-folded matrices (computed in FP32 and stored as BF16, matching drafter.py)
    std::vector<uint16_t>                 mtp_eh_folded;             // [2048, 4096]
    std::array<std::vector<uint16_t>, NL> ctx_inject_folded;         // [2048, 2048]
    std::array<std::vector<uint16_t>, NL> gdn_out_folded;            // [2048, 4096] (layers 2,3,4)
    std::array<std::vector<uint16_t>, 2>  bridge_read_up_folded;     // [2048, 384]
    std::vector<float>                    probs_5x6;                 // softmax(layer_fusion_weights, axis=-1) [5,6] F32

    // Mapped file handle stays alive for the lifetime of this object.
    const std::string &                   dir() const { return dir_; }

  private:
    dspine2_config                                  cfg_;
    std::string                                     dir_;
    std::string                                     weights_path_;
    std::unique_ptr<os::mapped_file>                file_;
    std::unordered_map<std::string, dspine2_tensor> tensors_;
    std::vector<int32_t>                            core_ids_;
};

}  // namespace q4
