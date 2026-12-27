// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Device-neutral interface for the GPU-accelerated Qwen4 DSpine2 drafter.
// Follows the q4_vision_gpu.h function-pointer registration pattern so q4_core
// compiles cleanly with zero GPU headers and non-CUDA/HIP backends stay untouched.

#pragma once

#include "q4_dspine2_model.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

class model;
struct sampling_params;
class rng256;

// Opaque handle holding resident DSpine2 GPU weights and workspace on head_dev.
struct dspine2_gpu_handle {
    virtual ~dspine2_gpu_handle() = default;
    virtual int  device() const   = 0;
    virtual uint64_t vram_bytes() const = 0;
};

// Target KV cache descriptor passed as plain POD (mirrors q4a_kv fields without vendor headers).
struct dspine2_kv_desc {
    void *          pages       = nullptr;
    uint64_t        page_bytes  = 0;
    int32_t         page_cells  = 0;
    const int32_t * page_tab    = nullptr;
    int32_t         max_pages   = 0;
    uint64_t        k_off       = 0;
    uint64_t        v_off       = 0;
    uint64_t        kp_off      = 0;
    uint32_t        kv_type     = 0;  // 0=F32, 1=F16, 8=Q8_0
    int32_t         nkv         = 2;
    int32_t         hd          = 256;
    int32_t         kp          = 8;
    int32_t         ih          = 0;
    int32_t         idim        = 0;
    int32_t         top_k       = 0;
    int32_t         n_rot       = 0;
    float           eps         = 1e-6f;
    float           rope_theta  = 10000000.0f;
    const void *    idx_q_w     = nullptr;  // target layer indexer q_proj weight
    uint32_t        idx_q_type  = 0;
    uint64_t        idx_q_rb    = 0;
    float           idx_q_scale = 1.0f;
    const float *   idx_q_norm  = nullptr;
};

// Target per-sequence state passed to one GPU DSpine2 draft call.
struct dspine2_run_ctx {
    int32_t        seq          = 0;
    int32_t        anchor       = 0;
    int32_t        anc_pos      = 0;   // committed sequence length a
    int32_t        n_prop       = 7;   // 1..7 proposals requested
    bool           valid        = false;
    const float *  h_prev       = nullptr;  // device [2048] FP32
    const float *  aux_prev     = nullptr;  // device [5][2048] FP32
    const float *  qsa_query    = nullptr;  // device [5][2048] FP32
    const float *  idx_rope     = nullptr;  // host [n_rot] (cos, sin) pairs at anc_pos (for a > 2048 pool scoring)
    int32_t        idx_n_rot    = 0;
    const float *  gdn_bnd_x    = nullptr;  // device [2][3][2048] FP32 (oldest first)
    const uint8_t * gdn_bnd_valid = nullptr; // host [3] bool (shared across L34/L38)
    std::array<dspine2_kv_desc, dspine2_model::NL> qsa_kv{};
    std::array<const float *, dspine2_model::N_GDN_CAP> gdn_state{};  // device [32][128][128] FP32 (GGUF V-head order)
    // Target output head (lm_head) on head_dev
    const uint8_t * head_data   = nullptr;
    uint32_t        head_type   = 0;
    uint64_t        head_rb     = 0;
    float           head_scale  = 1.0f;
    int32_t         n_vocab     = dspine2_model::V;
    // Device stream (void* holding cudaStream_t / hipStream_t; nullptr = default stream)
    void *          stream      = nullptr;
    // Sampling parameters (nullptr or temperature <= 0: greedy)
    const sampling_params * smp = nullptr;
    rng256 *                rng = nullptr;
};

// Output of one DSpine2 draft call.
struct dspine2_run_out {
    std::vector<int32_t> tokens;     // n_prop drafted token IDs
    std::vector<float>   conf;       // n_prop top-candidate probabilities
    // Compact sparse proposal distributions when sampled (rows = n_prop, cols = K_CAND)
    std::vector<int32_t> q_ids;      // [n_prop * K_CAND]
    std::vector<float>   q_probs;    // [n_prop * K_CAND]
    int32_t              q_k = 0;    // K_CAND when populated, else 0
};

struct dspine2_gpu_ops {
    // Load drafter weights + pre-gathered Core-8192 emb_core/lm_core (+ optional tok_embd) onto `device`.
    dspine2_gpu_handle * (*load)(const dspine2_model & dm, const model & target, int device, uint64_t free_vram,
                                 std::string & err) = nullptr;
    // Direct raw loader for unit tests (emb_core/lm_core are [8192, 2048] BF16, tok_embd is optional [n_vocab, 2048] BF16).
    dspine2_gpu_handle * (*load_raw)(const dspine2_model & dm, const uint16_t * emb_core, const uint16_t * lm_core,
                                     const uint16_t * tok_embd_bf16, int32_t n_vocab, int device,
                                     std::string & err) = nullptr;
    // Execute one DSpine2 draft round (target QSA KV & GDN state are read-only).
    bool (*propose)(dspine2_gpu_handle * h, const dspine2_run_ctx & ctx, dspine2_run_out & out,
                    std::string & err) = nullptr;
};

void                   set_dspine2_gpu(const dspine2_gpu_ops * ops);
const dspine2_gpu_ops * dspine2_gpu();

// Defined in gpu/q4g_dspine2.cu on CUDA/HIP builds; called from q4_main.cpp.
void register_dspine2_gpu();

}  // namespace q4
