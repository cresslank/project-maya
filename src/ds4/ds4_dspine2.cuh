// src/ds4/ds4_dspine2.cuh - DeepSeek-V4.1-Flash-1214 DSpine2 (B=8, 0 B/tok dedicated persistent draft KV)
// device weights, sequence state, scratch buffers, and CUDA/HIP kernel entry points.
#pragma once

#include "ds4_gguf.cuh"
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace maya::ds4::dsp2 {

namespace x3 = maya::kernels::exl3;

constexpr int kMaxStages = 3;
constexpr int kMaxHops = 2;
constexpr int kMaxBlock = 8;
constexpr int kMaxAux = 4;
constexpr int kSwaWin = 128;
constexpr int kMaxSpineHeads = 8;
constexpr int kMaxTopM = 64;
constexpr int kMaxCand = 1024;
constexpr int kMaxCtxSlots = kMaxBlock - 1;
constexpr int kMaxWin = 32;
constexpr int kChunkTapCap = 128;
constexpr int kSnapCap = 8;

struct Geo {
    bool active = false;
    int num_stages = 3;
    int block_size = 8;
    int aux_rank = 1024;
    int ctx_rank = 512;
    int sparse_topk = 768;
    int global_kv_layer = 20;
    int index_layer = 36;
    int aux_index_layer = 32;
    int num_hops = 2;
    int core_k = 8192;
    int top_m = 16;
    int trans_rank = 512;
    int spine_dim = 512;
    int spine_heads = 8;
    int tail_inter = 5120;
    int pass1_topk = 1024;
    float bridge_eps = 1e-6f;
    bool hybrid_swa_residual = true;
    bool protect_slot0 = true;
    bool tail_protect_slot0 = true;
};

struct Weights {
    // aux_hidden_fusion (target [L21, L37, L38, L39] -> L40)
    float* aux_norms[kMaxAux] = {};
    float** aux_norms_d = nullptr;    // device array of kMaxAux norm pointers
    float* l40_norm = nullptr;
    x3::Mat aux_down, aux_gate, aux_up;
    float* aux_gate_bias = nullptr;

    // Hybrid Own-SWA-128 residual projections per stage (0..2)
    float* swa_in_norm[kMaxStages] = {};
    x3::Mat swa_wkv[kMaxStages];
    float* swa_kv_norm[kMaxStages] = {};
    float* swa_gate[kMaxStages] = {};

    // Stage-0 entry fusion
    float* mtp_enorm = nullptr;
    float* mtp_hnorm = nullptr;
    float* mtp_gate = nullptr;
    x3::Mat mtp_eh_proj;
    uint8_t* mtp_eh_fp8 = nullptr;
    float* mtp_eh_sc = nullptr;
    uint16_t* slot_embed = nullptr;   // BF16 [D, B-1]
    float* ctx_enorm = nullptr;
    float* ctx_hnorm = nullptr;
    x3::Mat ctx_down;
    uint8_t* ctx_down_fp8 = nullptr;
    float* ctx_down_sc = nullptr;
    x3::Mat ctx_up[kMaxCtxSlots];

    // Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine
    int32_t* core_ids = nullptr;      // [core_k]
    float* read_norms[kMaxHops] = {};
    float* emb_norms[kMaxHops] = {};
    float* state_norms[kMaxHops] = {};
    x3::Mat read_down[kMaxHops], read_gate[kMaxHops], read_up[kMaxHops];
    x3::Mat spine_pfx_q, spine_pfx_k, spine_pfx_v;
    x3::Mat write_projs[kMaxHops];
    float* alibi_slopes = nullptr;    // [spine_heads] FP32 device
    float read_res_scales[kMaxHops] = {0.25f, 0.25f};
    float raw_inv_temp[kMaxHops] = {-1.897f, -1.897f};
    float write_scales[kMaxHops] = {0.10f, 0.10f};
    float* rec_gate_biases = nullptr; // [spine_dim] FP32 device
    float tail_scales[3] = {0.10f, 0.10f, 0.10f};

    // Single-Vocab E 1-Hop SwiGLU Tail (split [:, :D] / [:, D:] halves for hoisting)
    float* tail_h_norm = nullptr;
    float* tail_embed_norm = nullptr;
    x3::Mat tail_gate_h, tail_gate_e;
    x3::Mat tail_up_h, tail_up_e;
    x3::Mat tail_down_proj;
    uint8_t* tail_ge_fp8 = nullptr;
    float* tail_ge_sc = nullptr;
    uint8_t* tail_ue_fp8 = nullptr;
    float* tail_ue_sc = nullptr;
    uint8_t* tail_down_fp8 = nullptr;
    float* tail_down_sc = nullptr;

    // Pre-assembled vocab caches on head_dev (built once at load)
    uint16_t* emb_core = nullptr;     // BF16 [core_k, D]
    uint8_t* lm_head_fp8 = nullptr;   // E4M3 [V, D]
    float* lm_head_scale = nullptr;   // FP32 [V]
    uint8_t* lm_core_fp8 = nullptr;   // E4M3 [core_k, D]
    float* lm_core_scale = nullptr;   // FP32 [core_k]

    // Host-mapped (zero extra VRAM) or staged device access to embed_pinned
    const uint16_t* embed_dev = nullptr;
    bool embed_mapped = false;
    uint16_t* embed_stage = nullptr;  // [kMaxWin, D] fallback staging when !embed_mapped
};

struct SeqState {
    uint16_t* swa_ring = nullptr;     // BF16 [num_stages][win][HD]
    uint16_t* last_hidden = nullptr;  // BF16 [D]
    int32_t* sparse_slots = nullptr;  // I32 [sparse_topk]
    bool valid = false;
};

struct HostCheck {
    std::vector<uint16_t> swa;
    std::vector<uint16_t> last_h;
    std::vector<int32_t> sparse;
    bool valid = false;
};

struct Scratch {
    // Decode / verify capture buffers (isolated from chunked prefill!)
    float* h_l40 = nullptr;           // [kMaxWin, D]
    uint16_t* fused_h = nullptr;      // [kMaxWin, D]
    int32_t* l32_topk = nullptr;      // [kMaxWin, 512]
    int32_t* l36_topk = nullptr;      // [kMaxWin, 512]
    float* d_taps = nullptr;          // [kMaxWin, kMaxAux, D]

    // Chunked prefill capture buffers (isolated from layer-yield rounds!)
    float* c_taps = nullptr;          // [kChunkTapCap, kMaxAux, D]
    float* c_hl40 = nullptr;          // [kChunkTapCap, D]
    uint16_t* c_fused = nullptr;      // [kChunkTapCap, D]
    int32_t* c_l32 = nullptr;         // [512]
    int32_t* c_l36 = nullptr;         // [512]
    uint16_t* c_swa_snap[kSnapCap] = {};
    uint16_t* c_lasth_snap[kSnapCap] = {};
    int32_t* c_sparse_snap[kSnapCap] = {};
    bool c_valid_snap[kSnapCap] = {};

    // Fusion / SWA commit temps (<= kChunkTapCap rows)
    float* aux_cat = nullptr;         // [kChunkTapCap, kMaxAux * D]
    float* aux_l40n = nullptr;        // [kChunkTapCap, D]
    float* aux_lat = nullptr;         // [kChunkTapCap, aux_rank]
    float* aux_g = nullptr;           // [kChunkTapCap, aux_rank]
    float* aux_up = nullptr;          // [kChunkTapCap, D]
    float* swa_in = nullptr;          // [kChunkTapCap, D]
    float* swa_tmp = nullptr;         // [kChunkTapCap, HD]

    // Entry temps (max_bs = 8)
    int32_t* anchor_ids_d = nullptr;  // [kMaxBlock]
    int64_t* anchor_pos_d = nullptr;  // [kMaxBlock]
    uint16_t* slot0_raw = nullptr;    // [kMaxBlock, D]
    uint16_t* prev_h_batch = nullptr; // [kMaxBlock, D]
    float* eh_mtp = nullptr;          // [kMaxBlock, 2 * D]
    float* eh_ctx = nullptr;          // [kMaxBlock, 2 * D]
    float* mtp_delta = nullptr;       // [kMaxBlock, D]
    float* ctx_lat = nullptr;         // [kMaxBlock, kMaxCtxSlots * ctx_rank]
    float* ctx_delta = nullptr;       // [kMaxBlock, kMaxCtxSlots * D]

    // Attention temps (shared L20 Global-768 dequantized once per draft pass)
    uint16_t* glob_kv = nullptr;      // [kMaxBlock, sparse_topk, HD] BF16
    int32_t* sparse_batch = nullptr;  // [kMaxBlock, sparse_topk] I32
    float* mqa_part_o = nullptr;      // [kMaxWin, heads, split_k, HD]
    float* mqa_part_m = nullptr;      // [kMaxWin, heads, split_k]
    float* mqa_part_l = nullptr;      // [kMaxWin, heads, split_k]
    const uint16_t** swa_ptrs_d = nullptr;  // [kMaxBlock]

    // Spine temps (<= kMaxWin rows)
    float* h_pre = nullptr;           // [kMaxWin, D]
    float* hn_s = nullptr;            // [kMaxWin, D]
    float* sp_g = nullptr;            // [kMaxWin, trans_rank]
    float* sp_d = nullptr;            // [kMaxWin, trans_rank]
    float* sp_act = nullptr;          // [kMaxWin, trans_rank]
    float* sp_up = nullptr;           // [kMaxWin, D]
    float* sp_hq = nullptr;           // [kMaxWin, D]
    float* core_logits = nullptr;     // [kMaxWin, core_k]
    float* top_vals = nullptr;        // [kMaxWin, kMaxTopM]
    int32_t* top_idx = nullptr;       // [kMaxWin, kMaxTopM]
    float* e_in = nullptr;            // [kMaxWin, D]
    float* en = nullptr;              // [kMaxWin, D]
    float* sn = nullptr;              // [kMaxWin, D]
    float* sp_q = nullptr;            // [kMaxWin, spine_dim]
    float* sp_k = nullptr;            // [kMaxWin, spine_dim]
    float* sp_v = nullptr;            // [kMaxWin, spine_dim]
    float* u_state = nullptr;         // [kMaxBlock, kMaxBlock, spine_dim]
    float* u_tail = nullptr;          // [kMaxWin, spine_dim]
    float* sp_write = nullptr;        // [kMaxWin, D]

    // Tail temps
    uint16_t* h_base_bf16 = nullptr;  // [kMaxWin, D]
    float* rms_base = nullptr;        // [kMaxBlock, kMaxCtxSlots]
    float* p1_vals = nullptr;         // [kMaxWin, pass1_topk]
    int32_t* p1_ids = nullptr;        // [kMaxWin, pass1_topk]
    float* tail_hn = nullptr;         // [kMaxWin, D]
    float* tail_gh = nullptr;         // [kMaxWin, tail_inter]
    float* tail_uh = nullptr;         // [kMaxWin, tail_inter]
    float* tail_en = nullptr;         // [kMaxBlock, D]
    float* tail_ge = nullptr;         // [kMaxBlock, tail_inter]
    float* tail_ue = nullptr;         // [kMaxBlock, tail_inter]
    float* tail_act = nullptr;        // [kMaxBlock, tail_inter]
    float* tail_down = nullptr;       // [kMaxBlock, D]
    float* tail_hcorr = nullptr;      // [kMaxBlock, D]
    float* tail_scores = nullptr;     // [kMaxBlock, pass1_topk]
    int32_t* y_prev_d = nullptr;      // [kMaxBlock]
    int32_t* out_toks_d = nullptr;    // [kMaxWin]
    float* out_conf_d = nullptr;      // [kMaxWin]
    float* s0_vals_d = nullptr;       // [kMaxBlock, pass1_topk]
    int32_t* s0_ids_d = nullptr;      // [kMaxBlock, pass1_topk]
    uint32_t* topk_hist = nullptr;    // [kMaxWin, 256]
    int32_t* topk_tmp = nullptr;      // [kMaxWin, 4] (prefix, mask, rem_k, written)
    // Per-slot DICE / sampling parameters staged for tail walk
    float* dice_temp_d = nullptr;     // [kMaxBlock]
    uint64_t* dice_seed_d = nullptr;  // [kMaxBlock]
    uint64_t* dice_ctr_d = nullptr;   // [kMaxBlock]
    int32_t* h_toks = nullptr;        // pinned [kMaxWin]
    float* h_conf = nullptr;          // pinned [kMaxWin]
};

// --- Helper functions ---
inline size_t state_bytes(const Geo& g, int win, int hd, int dim) {
    const size_t swa = (size_t) g.num_stages * (size_t) win * (size_t) hd * sizeof(uint16_t);
    const size_t lh = (size_t) dim * sizeof(uint16_t);
    const size_t sp = (size_t) g.sparse_topk * sizeof(int32_t);
    return swa + lh + sp + 8;   // +8 byte valid flag (uint64_t)
}

// --- Portable FP8 / BF16 quantization helpers (host + device) ---
void quantize_rows_fp8_host(const float* src, int rows, int dim, uint8_t* dst_q, float* dst_s);
void quantize_rows_fp8_gpu(const float* src, int rows, int dim, uint8_t* dst_q, float* dst_s, cudaStream_t s);
void quantize_rows_bf16_to_fp8_gpu(const uint16_t* src, int rows, int dim, uint8_t* dst_q, float* dst_s,
                                   cudaStream_t s);
void gather_rows_fp8_gpu(const uint8_t* src_q, const float* src_s, const int32_t* ids, int n_ids, int dim,
                         uint8_t* dst_q, float* dst_s, cudaStream_t s);
void gather_rows_bf16_gpu(const uint16_t* src, const int32_t* ids, int n_ids, int dim, uint16_t* dst,
                          cudaStream_t s);

// --- Target-side capture & commit kernels ---
void launch_aux_fusion_prep(const float* h_l40, const float* aux_taps, const float* const* aux_norms,
                            const float* l40_norm, int n_rows, int n_aux, int dim, float eps, float* aux_cat,
                            float* aux_l40n, cudaStream_t s);
void launch_aux_fusion_act(const float* aux_lat, const float* aux_g, const float* gate_bias, int n_rows, int rank,
                           float* out_act, cudaStream_t s);
void launch_aux_fusion_finish(const float* h_l40, const float* up_out, int n_rows, int dim, uint16_t* fused_bf16,
                              cudaStream_t s);

void launch_swa_prep(const uint16_t* fused_bf16, const float* in_norm, int n_rows, int dim, float eps, float* out_f32,
                     cudaStream_t s);
void launch_swa_commit_stage(const float* proj_k, const float* kv_norm, const float* swa_gate,
                             const uint8_t* target_win_fp8, int64_t p0, int n_rows, int win, int hd, int rd,
                             float eps, const float* freqs_comp, uint16_t* dst_ring_bf16, cudaStream_t s);

void launch_capture_topk_pad(const int32_t* src_topk, int src_stride, int n_rows, const int* n_valid, int dst_k,
                             int32_t* dst, cudaStream_t s);
void launch_capture_topk_pad_one(const int32_t* src_topk, int n_valid, int dst_k, int32_t* dst, cudaStream_t s);
void launch_union_l32_l36(const int32_t* l36, const int32_t* l32, int n_rows, int base_k, int out_k,
                          int32_t* dst, cudaStream_t s);

// --- Global KV pre-dequant (kKvFp4 -> BF16) ---
void launch_dequant_global_kv(const uint8_t* ckv_fp4, const int32_t* sparse_slots, const int64_t* anchor_pos,
                              int bs, int sparse_topk, int hd, uint16_t* dst_bf16, cudaStream_t s);

// --- Slot-0 entry fusion ---
void launch_slot0_prep(const uint16_t* embed_dev, const int32_t* anchor_ids, const int64_t* anchor_pos,
                       const uint16_t* const* prev_h_ptrs, const uint16_t* prev_h_flat, int bs, int dim,
                       const float* mtp_enorm, const float* mtp_hnorm,
                       const float* ctx_enorm, const float* ctx_hnorm, float eps,
                       uint16_t* slot0_raw_out, float* eh_mtp, float* eh_ctx, cudaStream_t s);
void launch_silu_f32_bf16(float* x, int n, cudaStream_t s);
void launch_slot0_assemble_expand(const uint16_t* slot0_raw, const uint16_t* mask_row_dev,
                                  const float* mtp_delta, const float* mtp_gate,
                                  const uint16_t* slot_embed, const float* ctx_delta,
                                  const int64_t* anchor_pos, int bs, int B_run, int max_ctx_slots, int dim, int hc,
                                  float* out_h, float* out_pre, cudaStream_t s);

// --- 3-part Shared-KV Flash-MQA ---
void launch_shared_kv_mqa(const float* q, const uint16_t* const* swa_ring_ptrs,
                          const uint16_t* glob_kv_bf16, const int32_t* sparse_slots,
                          const uint16_t* draft_kv_bf16, int draft_kv_stride,
                          const float* sinks, const int64_t* anchor_pos,
                          int bs, int B_run, int win, int sparse_topk, int heads, int hd,
                          float scale, float* part_o, float* part_m, float* part_l, int split_k,
                          float* out_o, cudaStream_t s);

// --- Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine ---
void launch_hc_collapse(const float* h, const float* pre, int n_rows, int hc, int dim, float* out, cudaStream_t s);
void launch_rmsnorm_f32(const float* x, const float* w, int n_rows, int dim, float eps, float* out, cudaStream_t s);
void launch_rmsnorm_bf16_to_f32(const uint16_t* x, const float* w, int n_rows, int dim, float eps, float* out,
                                 cudaStream_t s);
void launch_swiglu_bf16(const float* gate, const float* down, int n, float* out, cudaStream_t s);
void launch_residual_scale_bf16(const float* base, const float* add, float scale, int n, float* out, cudaStream_t s);
void launch_select_sender_rows(const float* src, int bs, int B_run, int dim, float* dst, cudaStream_t s);
void launch_fp8_gemv_rows(const float* x, const uint8_t* w_q, const float* w_s, int n_rows, int n_out, int dim,
                          float* out, cudaStream_t s);
void launch_fp8_gemv_bf16_rows(const uint16_t* x, const uint8_t* w_q, const float* w_s, int n_rows, int n_out,
                               int dim, float* out, cudaStream_t s);
void launch_topk_small(const float* logits, int n_rows, int V, int K, float* out_vals, int32_t* out_ids,
                       cudaStream_t s);
void launch_spine_soft_embed(const uint16_t* embed_dev, const int32_t* anchor_ids,
                             const float* top_vals, const int32_t* top_idx,
                             const uint16_t* emb_core, float raw_inv_temp,
                             int bs, int B_run, int dim, int top_m, float* e_in_out, cudaStream_t s);
void launch_spine_alibi_recur(const float* q, const float* k, const float* v,
                              const float* alibi_slopes, const float* rec_gate_bias,
                              float* u_state, float* u_tail,
                              int bs, int B_run, int max_B, int spine_dim, int heads, int hop, cudaStream_t s);
void launch_spine_lift_streams(const float* h_pre, const float* w_out, const float* pre,
                               float write_scale, int bs, int B_run, int dim, int hc, bool protect_slot0,
                               float* streams_h, cudaStream_t s);

// --- Pass-1 Top-1024 + Hoisted 7-step Tail Walk ---
void launch_f32_to_bf16(const float* src, uint16_t* dst, int n, cudaStream_t s);
void launch_bf16_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t s);
void launch_topk_radix(const float* logits, int n_rows, int V, int K, uint32_t* hist, int32_t* tmp,
                       float* out_vals, int32_t* out_ids, cudaStream_t s);
void launch_tail_rms_and_norm(const uint16_t* h_base, const float* tail_h_norm, int bs, int B_run, int dim,
                              float eps, float* rms_base, float* tail_hn, cudaStream_t s);
void launch_tail_gather_embed_norm(const uint16_t* embed_dev, const int32_t* y_prev, const float* embed_norm,
                                   int bs, int dim, float eps, float* tail_en, cudaStream_t s);
void launch_tail_swiglu_step(const float* gh_all, const float* ge, const float* uh_all, const float* ue,
                             int bs, int B_m1, int step_m1, int inter, float* act_out, cudaStream_t s);
void launch_tail_gate_up_swiglu_fp8(const float* en, const float* gh_all, const float* uh_all,
                                    const uint8_t* ge_fp8, const float* ge_sc,
                                    const uint8_t* ue_fp8, const float* ue_sc,
                                    int bs, int B_m1, int step_m1, int inter, int dim,
                                    float* act_out, cudaStream_t s);
void launch_tail_rms_align(const uint16_t* h_base, const float* down_out, const float* rms_base,
                           float tail_scale_1, int bs, int B_run, int step_j, int dim,
                           float* h_corr_out, cudaStream_t s);
void launch_tail_sparse_dot_fp8(const float* h_corr, const uint8_t* lm_head_fp8, const float* lm_head_scale,
                                const int32_t* p1_ids, int bs, int B_run, int step_j, int K, int dim,
                                float* scores_out, cudaStream_t s);
void launch_tail_select_token(const float* scores, int scores_stride, const int32_t* cand_ids, int bs, int B_run,
                              int step_j, int K,
                              bool use_dice, float dice_alpha, float dice_sigma, bool use_dice_conf,
                              const float* temp_d, const uint64_t* seed_d, const uint64_t* ctr_d,
                              int32_t* y_prev_out, int32_t* out_toks, float* out_conf, cudaStream_t s);

// --- Utility: copy rowwise [bs, K] slots pointer gather for multi-seq drafting ---
void launch_gather_slot_ptrs(const uint16_t* const* src_ptrs, int bs, int n_ptrs, int stride,
                             const uint16_t** dst_ptrs, cudaStream_t s);
void launch_copy_sparse_batch(const int32_t* const* src_ptrs, int bs, int sparse_topk, int32_t* dst, cudaStream_t s);
void launch_copy_prev_h_batch(const uint16_t* const* src_ptrs, int bs, int dim, uint16_t* dst, cudaStream_t s);

}  // namespace maya::ds4::dsp2
