// src/ds4/ds4_sm120a.cuh - Blackwell sm_120a/sm_121a native block-scaled kernels for maya-ds4.
#pragma once

#include "ds4_kernels.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace maya::ds4::sm120a {

// True when the active CUDA device is Blackwell (sm_120 / sm_121) and its native sm_120a cubin is loaded.
bool device_ready();

// Native sm_120a MXFP4 (m16n8k64.e2m1.e2m1.ue8m0) sparse-attention indexer over 80-byte kKvFp4p key rows (hd == 128).
// Returns false if parameters are unsupported or the active device is not sm_120a-capable (caller falls back).
bool index_score_mxfp4(const float* q, const float* w, const uint8_t* kp, int heads, int n, int T,
                       const int* cand, int cand_stride, int blk, const Rows& lim,
                       float* out, long long out_stride, cudaStream_t s);

// Native sm_120a hardware FP4 KV unpack (cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2) for kKvFp4 (hd == 512).
// Returns false if active device is not sm_120a-capable or DS4_UNPACK_SM120A=0 (caller falls back).
bool unpack_sel_fp4(const uint8_t* ckv, const int* sel, int sel_stride, const AttnRows& ar,
                    int T, int cap, uint16_t* out, cudaStream_t s);

// Clean-room fused sm_120a hardware-FP4 sparse decode attention (d == 512, kKvFp4):
// Decodes 16-row tiles directly into SMEM via cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 (zero intermediate
// scr->rows BF16 write/read), uses Split-KV (S=4) at T==1 to saturate all SMs, and 2-head shared-KV for T>=3.
// Returns false if unsupported, non-sm_120a device, or DS4_ATTN_SM120A=0 (caller falls back).
bool sparse_attn_fp4(const float* q, const uint16_t* win, const uint8_t* ckv, const int* sel, int sel_stride,
                     const AttnRows& ar, const float* sink, int heads, int T, float scale, float* out,
                     const AttnScratch* scr, const Finish* fin, bool* fin_done, cudaStream_t s);

// Native sm_120a block-scaled MXFP4 MoE set GEMMs (mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X
// .m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0) for prefill expert sets (set_gate_up / set_down).
// Opt-in via DS4_MX_SET_SM120A=1 (2-pass residual E4M3 activations x exact MXFP4 weights, weight-lossless)
// or DS4_MX_SET_SM120A=2 (1-pass E4M3 activations x exact MXFP4 weights). Default 0 (disabled).
struct MxSetParams {
    const uint8_t* wbase = nullptr;
    size_t stride = 0;
    const unsigned long long* eptr = nullptr;
    size_t tr[3] = {0, 0, 0};
    const int* bounds = nullptr;
    int row0 = 0;
    int n_exp = 0;
    int max_rows = 0;
    int n_embd = 0;
    int n_ff = 0;
    float limit = 0.0f;
    const float* xf = nullptr;   // gate/up: F32 activations x[idx[r]] (stride ldx)
    const int* idx = nullptr;
    const void* xh = nullptr;    // down: FP16 activations h[r] (stride ldx)
    int ldx = 0;
    void* h = nullptr;           // gate/up: FP16 output (stride ldo)
    float* y = nullptr;          // down: F32 output (stride ldo)
    int ldo = 0;
    int skip_le = 0;
    int skip_ge = 0;
};

// True when DS4_MX_SET_SM120A != 0 (or overridden via mx_set_mode) and the active GPU supports sm_120a/sm_121a.
bool mx_set_ready();
// Runtime override for tests: -1 = read DS4_MX_SET_SM120A env, 0 = off, 1 = 2-pass residual E4M3, 2 = 1-pass E4M3.
void mx_set_mode(int mode);
// Returns true if launched on native sm_120a tensor cores; false if disabled, unsupported geometry, or non-sm_120a GPU.
bool mx_set_gate_up(const MxSetParams& p, cudaStream_t s);
bool mx_set_down(const MxSetParams& p, cudaStream_t s);

}  // namespace maya::ds4::sm120a
