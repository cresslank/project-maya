// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// gpu/q4g_dspine2.cu - CUDA/HIP GPU runner for Qwen4-35B-A3B DSpine2
// (tencent/Qwen4-35B-A3B-DSpine2-b8). Strictly lossless against the target distribution.
//
// Compiled with --fmad=false --Werror=all-warnings -Xcompiler=-Wdouble-promotion.
// Uses BF16 weights with FP32 accumulation and BF16 boundary roundings matching
// src/qwen4moe/q4_dspine2_cpu.h and dspine_mlx/qwen4/drafter.py.

#include "q4a_dspine2.h"
#include "q4k_attn.h"
#include "q4k_decode.h"

#include "../q4_dspine2_gpu.h"
#include "../q4_gguf.h"
#include "../q4_model.h"
#include "../q4_quant.h"
#include "../q4_sampler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace q4_dsp2;

struct dsp2_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void ck(q4g_error_t e, const char * what) {
    if (e != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        throw dsp2_error(std::string(what) + ": " + Q4G(GetErrorString)(e));
    }
}

#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)

// ---- Device math helpers (exact BF16 roundings, zero double promotions) -------------------------

__device__ __forceinline__ float d_bf16(uint16_t h) {
    return q4_bf16_to_f32(h);
}

__device__ __forceinline__ float d_rbf16(float x) {
    return q4_bf16_to_f32(q4_f32_to_bf16(x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_warp_sum(float v) {
#if defined(Q4_GPU_CUDA)
    unsigned mask = 0xffffffffu;
#endif
    for (int off = 16; off > 0; off >>= 1) {
#if defined(Q4_GPU_CUDA)
        v += __shfl_xor_sync(mask, v, off);
#else
        v += __shfl_xor(v, off);
#endif
    }
    return v;
}

__device__ __forceinline__ float d_warp_max(float v) {
#if defined(Q4_GPU_CUDA)
    unsigned mask = 0xffffffffu;
#endif
    for (int off = 16; off > 0; off >>= 1) {
#if defined(Q4_GPU_CUDA)
        const float o = __shfl_xor_sync(mask, v, off);
#else
        const float o = __shfl_xor(v, off);
#endif
        v = o > v ? o : v;
    }
    return v;
}

__device__ __forceinline__ float d_shfl_lane(float v, int src_lane) {
#if defined(Q4_GPU_CUDA)
    return __shfl_sync(0xffffffffu, v, src_lane);
#else
    return __shfl(v, src_lane);
#endif
}

__device__ __forceinline__ float d_q8_scale(const uint8_t * bp) {
    return q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(bp));
}

// Load 4 contiguous int8_t weights from a 2-byte-aligned offset (bp + 2 + sub * 4).
__device__ __forceinline__ void d_load_q8_4(const uint8_t * p, float (&w4)[4]) {
    const uint16_t u0 = *reinterpret_cast<const uint16_t *>(p);
    const uint16_t u1 = *reinterpret_cast<const uint16_t *>(p + 2);
    w4[0] = (float) (int8_t) (u0 & 0xffu);
    w4[1] = (float) (int8_t) (u0 >> 8);
    w4[2] = (float) (int8_t) (u1 & 0xffu);
    w4[3] = (float) (int8_t) (u1 >> 8);
}

// Order-preserving float -> uint32 key (NaN mapped below -inf).
__device__ __forceinline__ uint32_t d_fkey(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return 0u;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Device-side dynamic per-round parameters for zero-recapture CUDA Graph replay.
struct dsp2_step_params {
    int32_t anchor;
    int32_t anc_pos;
    int32_t seq;
    int32_t n_pools;
    int32_t n_top;
    int32_t tail_start;
    uint8_t bv[3];
    uint8_t valid;
    uint8_t pad[2];
};

// ---- Kernels: Fast M=1 BF16 GEMV (zero smem staging, zero barriers, L1-cached float4 x) ---------

template <int WARPS, bool ROUND_BF16 = true>
__global__ void __launch_bounds__(WARPS * 32)
dsp2_bf16_mv_kernel(const float * __restrict__ x, const uint16_t * __restrict__ w,
                    int n_in, int n_out, float * __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int row  = blockIdx.x * WARPS + wid;
    if (row >= n_out) {
        return;
    }
    const uint16_t * wr = w + (size_t) row * (size_t) n_in;
    float acc = 0.0f;
    for (int k = lane * 8; k < n_in; k += 256) {
        const uint4 qv = *reinterpret_cast<const uint4 *>(wr + k);
        const float4 x0 = *reinterpret_cast<const float4 *>(x + k);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + k + 4);
        acc += x0.x * d_bf16((uint16_t) (qv.x & 0xffffu)) +
               x0.y * d_bf16((uint16_t) (qv.x >> 16)) +
               x0.z * d_bf16((uint16_t) (qv.y & 0xffffu)) +
               x0.w * d_bf16((uint16_t) (qv.y >> 16)) +
               x1.x * d_bf16((uint16_t) (qv.z & 0xffffu)) +
               x1.y * d_bf16((uint16_t) (qv.z >> 16)) +
               x1.z * d_bf16((uint16_t) (qv.w & 0xffffu)) +
               x1.w * d_bf16((uint16_t) (qv.w >> 16));
    }
    const float s = d_warp_sum(acc);
    if (lane == 0) {
        y[row] = ROUND_BF16 ? d_rbf16(s) : s;
    }
}

// ---- Kernels: Small-M BF16 matmul (warp-per-output-row, uint4 BF16 loads, float4 smem x tile) ---
// Reads every weight byte exactly once across all M <= 7 rows.
// When EXACT_M is true, eliminates all m < rows branches inside the inner loop.

template <int MAXM, int WARPS, bool ROUND_BF16 = true, bool EXACT_M = false, int TILE = 512>
__global__ void __launch_bounds__(WARPS * 32)
dsp2_bf16_mm_kernel(const float * __restrict__ x, const uint16_t * __restrict__ w,
                    int n_in, int n_out, int rows, float * __restrict__ y) {
    __shared__ __align__(16) float sx[MAXM * TILE];

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int row  = blockIdx.x * WARPS + wid;
    const bool ok  = row < n_out;
    const int m_eff = EXACT_M ? MAXM : rows;

    float acc[MAXM];
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        acc[m] = 0.0f;
    }

    const uint16_t * wr = ok ? (w + (size_t) row * (size_t) n_in) : nullptr;
    const bool full_tiles = (n_in & (TILE - 1)) == 0;

    for (int k0 = 0; k0 < n_in; k0 += TILE) {
        const int kl = full_tiles ? TILE : ((n_in - k0) < TILE ? (n_in - k0) : TILE);
        const int total4 = (m_eff * kl) >> 2;
        if ((kl & 3) == 0 && ((((uintptr_t) x) & 15u) == 0u)) {
            const int kl4 = kl >> 2;
            for (int idx = threadIdx.x; idx < total4; idx += WARPS * 32) {
                const int m = idx / kl4;
                const int c4 = (idx - m * kl4) << 2;
                *reinterpret_cast<float4 *>(sx + m * TILE + c4) =
                    *reinterpret_cast<const float4 *>(x + (size_t) m * (size_t) n_in + (size_t) (k0 + c4));
            }
        } else {
            const int total = m_eff * kl;
            for (int idx = threadIdx.x; idx < total; idx += WARPS * 32) {
                const int m = idx / kl;
                const int c = idx - m * kl;
                sx[m * TILE + c] = x[(size_t) m * (size_t) n_in + (size_t) (k0 + c)];
            }
        }
        __syncthreads();

        if (ok) {
            const int k8_end = (k0 + kl) & ~7;
            for (int k = k0 + lane * 8; k < k8_end; k += 256) {
                const uint4 qv = *reinterpret_cast<const uint4 *>(wr + k);
                const float w0 = d_bf16((uint16_t) (qv.x & 0xffffu));
                const float w1 = d_bf16((uint16_t) (qv.x >> 16));
                const float w2 = d_bf16((uint16_t) (qv.y & 0xffffu));
                const float w3 = d_bf16((uint16_t) (qv.y >> 16));
                const float w4 = d_bf16((uint16_t) (qv.z & 0xffffu));
                const float w5 = d_bf16((uint16_t) (qv.z >> 16));
                const float w6 = d_bf16((uint16_t) (qv.w & 0xffffu));
                const float w7 = d_bf16((uint16_t) (qv.w >> 16));
                const int   c  = k - k0;
                #pragma unroll
                for (int m = 0; m < MAXM; ++m) {
                    if (EXACT_M || m < rows) {
                        const float4 x0 = *reinterpret_cast<const float4 *>(sx + m * TILE + c);
                        const float4 x1 = *reinterpret_cast<const float4 *>(sx + m * TILE + c + 4);
                        acc[m] += (x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3) +
                                  (x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7);
                    }
                }
            }
            if (!full_tiles && (k0 + kl) > k8_end) {
                for (int k = k8_end + lane; k < k0 + kl; k += 32) {
                    const float wv = d_bf16(wr[k]);
                    const int   c  = k - k0;
                    #pragma unroll
                    for (int m = 0; m < MAXM; ++m) {
                        if (EXACT_M || m < rows) {
                            acc[m] += sx[m * TILE + c] * wv;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (ok) {
        #pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (EXACT_M || m < rows) {
                const float s = d_warp_sum(acc[m]);
                if (lane == 0) {
                    y[(size_t) m * (size_t) n_out + (size_t) row] = ROUND_BF16 ? d_rbf16(s) : s;
                }
            }
        }
    }
}

// Non-aligned BF16 fallback (when n_in % 8 != 0 or pointer not 16B aligned).
template <int MAXM, int WARPS, bool ROUND_BF16 = true>
__global__ void __launch_bounds__(WARPS * 32)
dsp2_bf16_mm_scalar_kernel(const float * __restrict__ x, const uint16_t * __restrict__ w,
                           int n_in, int n_out, int rows, float * __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int row  = blockIdx.x * WARPS + wid;
    if (row >= n_out) {
        return;
    }
    const uint16_t * wr = w + (size_t) row * (size_t) n_in;
    float acc[MAXM];
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        acc[m] = 0.0f;
    }
    for (int k = lane; k < n_in; k += 32) {
        const float wv = d_bf16(wr[k]);
        #pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m < rows) {
                acc[m] += x[(size_t) m * (size_t) n_in + (size_t) k] * wv;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (m < rows) {
            const float s = d_warp_sum(acc[m]);
            if (lane == 0) {
                y[(size_t) m * (size_t) n_out + (size_t) row] = ROUND_BF16 ? d_rbf16(s) : s;
            }
        }
    }
}

// ---- Elementwise / Norm / Conv kernels ----------------------------------------------------------

__global__ void dsp2_rmsnorm_kernel(const float * __restrict__ x, const uint16_t * __restrict__ w,
                                    int rows, int n, float eps, bool one_plus, float * __restrict__ y) {
    const int r = blockIdx.x;
    if (r >= rows) {
        return;
    }
    const float * xr = x + (size_t) r * (size_t) n;
    float *       yr = y + (size_t) r * (size_t) n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = d_warp_sum(ss);
    __shared__ float sm[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sm[wid] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) {
            tot += sm[i];
        }
        sm[0] = rsqrtf(tot / (float) n + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float wi = w ? (one_plus ? (1.0f + d_bf16(w[i])) : d_bf16(w[i])) : 1.0f;
        yr[i] = d_rbf16(xr[i] * inv * wi);
    }
}

// Normalize 5 aux rows [5][H] each with its own aux_norms[j] weight.
__global__ void dsp2_aux_norm_kernel(const float * __restrict__ aux_in,
                                     const uint16_t * n0, const uint16_t * n1,
                                     const uint16_t * n2, const uint16_t * n3, const uint16_t * n4,
                                     float eps, bool valid, float * __restrict__ out) {
    const int j = blockIdx.x;
    float * dst = out + (size_t) j * (size_t) H;
    if (!valid || !aux_in) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = 0.0f;
        }
        return;
    }
    const uint16_t * w = (j == 0) ? n0 : (j == 1) ? n1 : (j == 2) ? n2 : (j == 3) ? n3 : n4;
    const float * src = aux_in + (size_t) j * (size_t) H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = d_rbf16(src[i]);
        ss += v * v;
    }
    ss = d_warp_sum(ss);
    __shared__ float sm[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sm[wid] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) {
            tot += sm[i];
        }
        sm[0] = rsqrtf(tot / (float) H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = d_rbf16(d_rbf16(src[i]) * inv * d_bf16(w[i]));
    }
}

__global__ void dsp2_silu_kernel(float * __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = d_rbf16(d_silu(x[i]));
    }
}

__global__ void dsp2_swiglu_kernel(const float * __restrict__ g, const float * __restrict__ u,
                                   int n, float * __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = d_rbf16(d_silu(g[i]) * u[i]);
    }
}

__global__ void dsp2_add_rbf16_kernel(const float * __restrict__ a, const float * __restrict__ b,
                                      int n, float * __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = d_rbf16(d_rbf16(a[i]) + d_rbf16(b[i]));
    }
}

__global__ void dsp2_add_bcast_kernel(float * __restrict__ h, const float * __restrict__ delta,
                                      int rows, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * n) {
        const int c = idx % n;
        h[idx] = d_rbf16(h[idx] + delta[c]);
    }
}

__global__ void dsp2_entry_cats_kernel(const float * __restrict__ raw_e, const float * __restrict__ h_fused,
                                       const uint16_t * __restrict__ mtp_enorm,
                                       const uint16_t * __restrict__ mtp_hnorm,
                                       const uint16_t * __restrict__ si_enorm,
                                       const uint16_t * __restrict__ si_hnorm,
                                       const float * __restrict__ aux_in,
                                       const float * __restrict__ h_prev,
                                       float eps, bool valid,
                                       float * __restrict__ mtp_cat, float * __restrict__ si_cat,
                                       float * __restrict__ taps6, float * __restrict__ anc_rms_out) {
    __shared__ float sm[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // 1. raw_e norm
    float es = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = raw_e[i];
        es += v * v;
    }
    es = d_warp_sum(es);
    if (lane == 0) sm[wid] = es;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        const float m = tot / (float) H;
        sm[0] = rsqrtf(m + eps);
        const float ar = sqrtf(m > 1e-6f ? m : 1e-6f);
        *anc_rms_out = ar;
    }
    __syncthreads();
    const float e_inv = sm[0];

    // 2. h_fused norm
    float hs = 0.0f;
    if (valid) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float v = h_fused[i];
            hs += v * v;
        }
    }
    hs = d_warp_sum(hs);
    if (lane == 0) sm[wid] = hs;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        sm[0] = valid ? rsqrtf(tot / (float) H + eps) : 0.0f;
    }
    __syncthreads();
    const float h_inv = sm[0];

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float er = raw_e[i];
        const float hr = h_fused[i];
        mtp_cat[i]     = d_rbf16(er * e_inv * d_bf16(mtp_enorm[i]));
        si_cat[i]      = d_rbf16(er * e_inv * d_bf16(si_enorm[i]));
        mtp_cat[H + i] = valid ? d_rbf16(hr * h_inv * d_bf16(mtp_hnorm[i])) : 0.0f;
        si_cat[H + i]  = valid ? d_rbf16(hr * h_inv * d_bf16(si_hnorm[i])) : 0.0f;
        if (valid && aux_in) {
            for (int j = 0; j < 5; ++j) {
                taps6[j * H + i] = d_rbf16(aux_in[j * H + i]);
            }
            taps6[5 * H + i] = h_prev ? d_rbf16(h_prev[i]) : 0.0f;
        } else {
            for (int j = 0; j < 6; ++j) {
                taps6[j * H + i] = 0.0f;
            }
        }
    }
}

// Compute ctx_raw[l][i] = rbf16(base_ctx[i] + rbf16(sum_j probs[l,j]*taps6[j,i])) for l=0..4.
__global__ void dsp2_ctx_mix_kernel(const float * __restrict__ base_ctx, const float * __restrict__ taps6,
                                    const float * __restrict__ probs_5x6, float * __restrict__ raw_ctx) {
    const int l = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= NL || i >= H) {
        return;
    }
    float rc = 0.0f;
    for (int j = 0; j < 6; ++j) {
        rc += probs_5x6[l * 6 + j] * taps6[j * H + i];
    }
    raw_ctx[l * H + i] = d_rbf16(base_ctx[i] + d_rbf16(rc));
}

// Build initial h[rows][H]: row 0 = valid ? raw_e + mtp_delta : raw_e, rows 1..6 = anc_rms*(si_embed + si_up@si_lat).
__global__ void dsp2_slot_init_kernel(const float * __restrict__ raw_e, const float * __restrict__ mtp_delta,
                                      const float * __restrict__ si_lat, const uint16_t * __restrict__ si_up,
                                      const uint16_t * __restrict__ si_embed, const float * __restrict__ anc_rms_ptr,
                                      const float * __restrict__ ctx_delta0, int rows, bool valid,
                                      float * __restrict__ h) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= H) {
        return;
    }
    float val = 0.0f;
    if (r == 0) {
        val = valid ? d_rbf16(raw_e[i] + mtp_delta[i]) : raw_e[i];
    } else {
        const int j = r - 1;
        const float * sl_j = si_lat + j * SLOT_RANK;
        const uint16_t * up_j = si_up + (size_t) j * (size_t) SLOT_RANK * (size_t) H;
        float td = 0.0f;
        for (int k = 0; k < SLOT_RANK; ++k) {
            td += sl_j[k] * d_bf16(up_j[(size_t) k * (size_t) H + (size_t) i]);
        }
        val = d_rbf16((*anc_rms_ptr) * (d_bf16(si_embed[(size_t) j * (size_t) H + (size_t) i]) + d_rbf16(td)));
    }
    if (valid && ctx_delta0) {
        val = d_rbf16(val + ctx_delta0[i]);
    }
    h[(size_t) r * (size_t) H + (size_t) i] = val;
}

__global__ void dsp2_dflash_conv2_kernel(const float * __restrict__ x, const float * __restrict__ ak,
                                         int ak_off, const uint16_t * __restrict__ base,
                                         int rows, float * __restrict__ y) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= H) {
        return;
    }
    const int g = i / 16;
    const float a0 = ak[(size_t) r * (size_t) CONV_PROJ + (size_t) (ak_off + g)];
    const float a1 = ak[(size_t) r * (size_t) CONV_PROJ + (size_t) (ak_off + CONV_G + g)];
    const float b0 = d_bf16(base[i]);
    const float b1 = d_bf16(base[H + i]);
    const float cur = x[(size_t) r * (size_t) H + (size_t) i];
    const float prev = r > 0 ? x[(size_t) (r - 1) * (size_t) H + (size_t) i] : 0.0f;
    y[(size_t) r * (size_t) H + (size_t) i] = d_rbf16((b0 + a0) * cur + (b1 + a1) * prev);
}

// Split qg [rows, NQ, 2*HD] into q [rows, NQ, HD] and gate [rows, NQ, HD], applying RMSNorm(1+w), RoPE(64), q_scale(1+w).
// Also handles k [rows, NKV, HD] when gate == nullptr and q_scale == nullptr.
__global__ void dsp2_qk_prep_kernel(const float * __restrict__ src, int src_stride_h, int nh, int rows,
                                    const uint16_t * __restrict__ norm_w, const uint16_t * __restrict__ q_scale,
                                    const dsp2_step_params * __restrict__ dp, float rope_theta, float eps,
                                    float * __restrict__ q_out, float * __restrict__ gate_out) {
    const int r  = blockIdx.y;
    const int hh = blockIdx.x;
    if (r >= rows || hh >= nh) {
        return;
    }
    const float * xr = src + ((size_t) r * (size_t) nh + (size_t) hh) * (size_t) src_stride_h;
    float *       yr = q_out + ((size_t) r * (size_t) nh + (size_t) hh) * (size_t) HD;
    if (gate_out) {
        float * gr = gate_out + ((size_t) r * (size_t) nh + (size_t) hh) * (size_t) HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            gr[d] = xr[HD + d];
        }
    }
    __shared__ float xn[HD];
    __shared__ float sm[8];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        const float v = xr[d];
        ss += v * v;
    }
    ss = d_warp_sum(ss);
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / (float) HD + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        xn[d] = d_rbf16(xr[d] * inv * (1.0f + d_bf16(norm_w[d])));
    }
    __syncthreads();
    const float pos = (float) (dp->anc_pos + r);
    for (int i = threadIdx.x; i < RD_HALF; i += blockDim.x) {
        const float freq = 1.0f / powf(rope_theta, (float) (2 * i) / (float) RD);
        const float ang  = pos * freq;
        const float c    = cosf(ang);
        const float s    = sinf(ang);
        const float x1   = xn[i];
        const float x2   = xn[i + RD_HALF];
        float r1 = d_rbf16(x1 * c - x2 * s);
        float r2 = d_rbf16(x2 * c + x1 * s);
        if (q_scale) {
            r1 = d_rbf16(r1 * d_rbf16(1.0f + d_bf16(q_scale[(size_t) hh * (size_t) HD + (size_t) i])));
            r2 = d_rbf16(r2 * d_rbf16(1.0f + d_bf16(q_scale[(size_t) hh * (size_t) HD + (size_t) (i + RD_HALF)])));
        }
        yr[i]           = r1;
        yr[i + RD_HALF] = r2;
    }
    for (int d = RD + threadIdx.x; d < HD; d += blockDim.x) {
        yr[d] = q_scale ? d_rbf16(xn[d] * d_rbf16(1.0f + d_bf16(q_scale[(size_t) hh * (size_t) HD + (size_t) d])))
                        : xn[d];
    }
}

// QSA indexer query prep (norm + target IMRoPE/YaRN row) for a > 2048 pool scoring.
__global__ void dsp2_idx_q_prep_kernel(float * __restrict__ iq, int ih, int idim,
                                       const float * __restrict__ norm_w,
                                       const float * __restrict__ rope_row, int n_rot, float eps) {
    const int hh = blockIdx.x;
    if (hh >= ih) {
        return;
    }
    float * xr = iq + (size_t) hh * (size_t) idim;
    __shared__ float sm[8];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < idim; d += blockDim.x) {
        ss += xr[d] * xr[d];
    }
    ss = d_warp_sum(ss);
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / (float) idim + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = threadIdx.x; d < idim; d += blockDim.x) {
        xr[d] = xr[d] * inv * (norm_w ? norm_w[d] : 1.0f);
    }
    __syncthreads();
    const int half = n_rot / 2;
    if (rope_row && half > 0) {
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const float c  = rope_row[2 * i];
            const float s  = rope_row[2 * i + 1];
            const float x0 = xr[i];
            const float x1 = xr[i + half];
            xr[i]        = x0 * c - x1 * s;
            xr[i + half] = x1 * c + x0 * s;
        }
    }
}

// Generic row-major matmul for target idx_q projection (single row, M=1, warp-per-row using q4k_decode.h).
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
dsp2_idx_q_mm_kernel(const float * __restrict__ x, const uint8_t * __restrict__ w,
                     uint32_t w_type, uint64_t w_rb, float w_scale, int n_in, int n_out, float * __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int row  = blockIdx.x * WARPS + wid;
    if (row >= n_out) {
        return;
    }
    const uint8_t * wr = w + (uint64_t) row * w_rb;
    float acc = 0.0f;
    if (w_type == q4::T_BF16) {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(wr);
        for (int k = lane; k < n_in; k += 32) {
            acc += x[k] * d_bf16(p[k]);
        }
    } else if (w_type == q4::T_F16) {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(wr);
        for (int k = lane; k < n_in; k += 32) {
            acc += x[k] * q4_f16_to_f32(p[k]);
        }
    } else if (w_type == q4::T_Q8_0) {
        const int nb  = n_in / 32;
        const int grp = lane >> 3;  // 0..3: 4 Q8_0 blocks per warp
        const int sub = lane & 7;   // 0..7: 4 contiguous int8 per thread
        for (int bl = grp; bl < nb; bl += 4) {
            const uint8_t * bp = wr + (size_t) bl * 34u;
            const float d = d_shfl_lane(sub == 0 ? d_q8_scale(bp) : 0.0f, grp * 8);
            float w4[4];
            d_load_q8_4(bp + 2 + sub * 4, w4);
            const float4 xv = *reinterpret_cast<const float4 *>(x + bl * 32 + sub * 4);
            acc += (xv.x * w4[0] + xv.y * w4[1] + xv.z * w4[2] + xv.w * w4[3]) * d;
        }
    } else if (w_type == q4::T_F32) {
        const float * p = reinterpret_cast<const float *>(wr);
        for (int k = lane; k < n_in; k += 32) {
            acc += x[k] * p[k];
        }
    } else {
        // Fallback via q4d<T_Q6_K> / T_Q4_K / T_Q5_K if needed
        const float * p = nullptr;
        (void) p;
        for (int k = lane; k < n_in; k += 32) {
            float v = 0.0f;
            if (w_type == q4::T_Q6_K) {
                float tmp[1];
                q4d<q4::T_Q6_K>::run<1>(wr + (k / 256) * 210u, k & 255, tmp);
                v = tmp[0];
            } else if (w_type == q4::T_Q4_K) {
                float tmp[1];
                q4d<q4::T_Q4_K>::run<1>(wr + (k / 256) * 144u, k & 255, tmp);
                v = tmp[0];
            } else if (w_type == q4::T_Q5_K) {
                float tmp[1];
                q4d<q4::T_Q5_K>::run<1>(wr + (k / 256) * 176u, k & 255, tmp);
                v = tmp[0];
            }
            acc += x[k] * v;
        }
    }
    const float s = d_warp_sum(acc) * w_scale;
    if (lane == 0) {
        y[row] = s;
    }
}

// Score all complete pools [0..n_pools) for one QSA layer.
// Barrier-free fast Q8_0 path: 4 pools per 128-thread block (1 warp per pool, 0 loop barriers).
__global__ void __launch_bounds__(128)
dsp2_score_pools_q8_kernel(const float * __restrict__ iq, q4a_kv kv, const dsp2_step_params * __restrict__ dp,
                           int32_t kp, int32_t ih, int32_t idim,
                           float wgt, float * __restrict__ scores) {
    __shared__ __align__(16) float sq[512];  // ih <= 4, idim == 128
    const int n_q = ih * 128;
    for (int i = threadIdx.x; i < n_q / 4; i += 128) {
        *reinterpret_cast<float4 *>(sq + i * 4) = *reinterpret_cast<const float4 *>(iq + i * 4);
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int p    = blockIdx.x * 4 + wid;
    if (p >= dp->n_pools) {
        return;
    }
    const int grp = lane >> 3;  // 0..3: 4 Q8_0 blocks of idim=128
    const int sub = lane & 7;   // 0..7: 4 contiguous int8 per thread
    const uint8_t * pk = q4a_pool_key(kv, dp->seq, p, kp, idim);
    const uint8_t * bp = pk + (size_t) grp * 34u;
    const float sc = d_shfl_lane(sub == 0 ? d_q8_scale(bp) : 0.0f, grp * 8);
    float k4[4];
    d_load_q8_4(bp + 2 + sub * 4, k4);
    k4[0] *= sc; k4[1] *= sc; k4[2] *= sc; k4[3] *= sc;

    float total = 0.0f;
    for (int hh = 0; hh < ih; ++hh) {
        const float4 qv = *reinterpret_cast<const float4 *>(sq + hh * 128 + grp * 32 + sub * 4);
        const float dot = d_warp_sum(qv.x * k4[0] + qv.y * k4[1] + qv.z * k4[2] + qv.w * k4[3]);
        if (lane == 0 && dot > 0.0f) {
            total += dot * wgt;
        }
    }
    if (lane == 0) {
        scores[p] = total;
    }
}

__global__ void dsp2_score_pools_kernel(const float * __restrict__ iq, q4a_kv kv,
                                        const dsp2_step_params * __restrict__ dp,
                                        int32_t kp, int32_t ih, int32_t idim,
                                        float wgt, float * __restrict__ scores) {
    const int p = blockIdx.x;
    if (p >= dp->n_pools) {
        return;
    }
    const uint8_t * pk = q4a_pool_key(kv, dp->seq, p, kp, idim);
    float total = 0.0f;
    for (int hh = 0; hh < ih; ++hh) {
        const float * qh = iq + (size_t) hh * (size_t) idim;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < idim; d += blockDim.x) {
            dot += qh[d] * q4k_kv_get(kv.kv_type, pk, d);
        }
        dot = d_warp_sum(dot);
        if (threadIdx.x == 0 && dot > 0.0f) {
            total += dot * wgt;
        }
    }
    if (threadIdx.x == 0) {
        scores[p] = total;
    }
}

// Single-block radix top-K selector over [0..N) FP32 values (N <= 262144, K <= 1024).
// Writes K selected indices (tie-broken by ascending id) to out_ids[0..K-1].
template <int NT = 512>
__global__ void __launch_bounds__(NT)
dsp2_radix_topk_kernel(const float * __restrict__ scores, int N, int K, int32_t * __restrict__ out_ids) {
    const int row = blockIdx.x;
    const float * s = scores + (size_t) row * (size_t) N;
    int32_t * dst = out_ids + (size_t) row * (size_t) K;

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t prefix;
    __shared__ uint32_t need;
    __shared__ uint32_t thr_key;
    __shared__ uint32_t cnt_gt;
    __shared__ uint32_t cnt_eq;

    const int K_eff = K < N ? K : N;
    if (threadIdx.x == 0) {
        prefix = 0u;
        need   = (uint32_t) K_eff;
    }
    __syncthreads();

    // Pass 0: bits 31..21 (11 bits, 2048 bins)
    for (int i = threadIdx.x; i < 2048; i += NT) hist[i] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += NT) {
        const uint32_t k = d_fkey(s[i]);
        atomicAdd(&hist[k >> 21], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t rem = need;
        for (int b = 2047; b >= 0; --b) {
            if (hist[b] >= rem) {
                prefix = ((uint32_t) b) << 21;
                need = rem;
                break;
            }
            rem -= hist[b];
        }
    }
    __syncthreads();

    // Pass 1: bits 20..10 (11 bits, 2048 bins)
    for (int i = threadIdx.x; i < 2048; i += NT) hist[i] = 0u;
    __syncthreads();
    const uint32_t p0 = prefix;
    for (int i = threadIdx.x; i < N; i += NT) {
        const uint32_t k = d_fkey(s[i]);
        if ((k & 0xffe00000u) == p0) {
            atomicAdd(&hist[(k >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t rem = need;
        for (int b = 2047; b >= 0; --b) {
            if (hist[b] >= rem) {
                prefix = p0 | (((uint32_t) b) << 10);
                need = rem;
                break;
            }
            rem -= hist[b];
        }
    }
    __syncthreads();

    // Pass 2: bits 9..0 (10 bits, 1024 bins)
    for (int i = threadIdx.x; i < 1024; i += NT) hist[i] = 0u;
    __syncthreads();
    const uint32_t p1 = prefix;
    for (int i = threadIdx.x; i < N; i += NT) {
        const uint32_t k = d_fkey(s[i]);
        if ((k & 0xfffffc00u) == p1) {
            atomicAdd(&hist[k & 1023u], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t rem = need;
        for (int b = 1023; b >= 0; --b) {
            if (hist[b] >= rem) {
                thr_key = p1 | (uint32_t) b;
                break;
            }
            rem -= hist[b];
        }
        cnt_gt = 0u;
        cnt_eq = 0u;
    }
    __syncthreads();

    // Gather all strict-greater indices first (deterministic order via sequential scan on thread 0 for ties)
    const uint32_t thr = thr_key;
    for (int i = threadIdx.x; i < N; i += NT) {
        const uint32_t k = d_fkey(s[i]);
        if (k > thr) {
            const uint32_t pos = atomicAdd(&cnt_gt, 1u);
            if (pos < (uint32_t) K_eff) {
                dst[pos] = i;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && cnt_gt < (uint32_t) K_eff) {
        uint32_t pos = cnt_gt;
        for (int i = 0; i < N && pos < (uint32_t) K_eff; ++i) {
            if (d_fkey(s[i]) == thr) {
                dst[pos++] = i;
            }
        }
        cnt_eq = pos;
    }
    (void) cnt_eq;
}

// ---- 2-stage multi-block exact top-K (for V = 248320, K <= 1024) --------------------------------
constexpr int32_t TOPK_GRID     = 64;
constexpr int32_t TOPK_SURV_CAP = 32768;

__global__ void __launch_bounds__(256)
dsp2_topk_hist0_kernel(const float * __restrict__ scores, int N_in, const int32_t * __restrict__ n_ptr,
                       uint32_t * __restrict__ hist_out) {
    __shared__ uint32_t sh[2048];
    const int N = n_ptr ? *n_ptr : N_in;
    const int row = blockIdx.y;
    const float * s = scores + (size_t) row * (size_t) N;
    uint32_t * hg = hist_out + (size_t) row * 2048u;
    for (int i = threadIdx.x; i < 2048; i += 256) sh[i] = 0u;
    __syncthreads();
    const int start = blockIdx.x * 256 + threadIdx.x;
    const int step  = gridDim.x * 256;
    for (int i = start; i < N; i += step) {
        atomicAdd(&sh[d_fkey(s[i]) >> 21], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint32_t c = sh[i];
        if (c) atomicAdd(&hg[i], c);
    }
}

__global__ void __launch_bounds__(32)
dsp2_topk_thr0_kernel(const uint32_t * __restrict__ hist_in, int K_in, const int32_t * __restrict__ k_ptr,
                      uint32_t * __restrict__ thr_out) {
    const int row = blockIdx.x;
    if (threadIdx.x == 0) {
        const int K = k_ptr ? *k_ptr : K_in;
        const uint32_t * hg = hist_in + (size_t) row * 2048u;
        uint32_t rem = (uint32_t) K;
        uint32_t thr = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = hg[b];
            if (c >= rem) {
                thr = (uint32_t) b;
                break;
            }
            rem -= c;
        }
        thr_out[row] = thr;
    }
}

__global__ void __launch_bounds__(256)
dsp2_topk_collect_kernel(const float * __restrict__ scores, int N_in, const int32_t * __restrict__ n_ptr,
                         const uint32_t * __restrict__ thr_in,
                         uint32_t * __restrict__ cnt_out,
                         float * __restrict__ surv_val, int32_t * __restrict__ surv_idx) {
    const int N = n_ptr ? *n_ptr : N_in;
    const int row = blockIdx.y;
    const float * s = scores + (size_t) row * (size_t) N;
    const uint32_t thr = thr_in[row];
    uint32_t * cntp = cnt_out + row;
    float * sv = surv_val + (size_t) row * (size_t) TOPK_SURV_CAP;
    int32_t * si = surv_idx + (size_t) row * (size_t) TOPK_SURV_CAP;
    const int start = blockIdx.x * 256 + threadIdx.x;
    const int step  = gridDim.x * 256;
    for (int i = start; i < N; i += step) {
        const float v = s[i];
        if ((d_fkey(v) >> 21) >= thr) {
            const uint32_t pos = atomicAdd(cntp, 1u);
            if (pos < (uint32_t) TOPK_SURV_CAP) {
                sv[pos] = v;
                si[pos] = i;
            }
        }
    }
}

__global__ void __launch_bounds__(512)
dsp2_topk_finish_kernel(const float * __restrict__ full_scores, int N_in, int K_in,
                        const int32_t * __restrict__ n_ptr, const int32_t * __restrict__ k_ptr,
                        const uint32_t * __restrict__ cnt_in,
                        const float * __restrict__ surv_val, const int32_t * __restrict__ surv_idx,
                        int32_t * __restrict__ out_ids) {
    constexpr int NT = 512;
    const int N = n_ptr ? *n_ptr : N_in;
    const int K = k_ptr ? *k_ptr : K_in;
    const int row = blockIdx.x;
    const uint32_t raw_cnt = cnt_in[row];
    const bool overflow = raw_cnt > (uint32_t) TOPK_SURV_CAP;
    const int M = overflow ? N : (int) raw_cnt;
    const float * sv = overflow ? (full_scores + (size_t) row * (size_t) N)
                                : (surv_val + (size_t) row * (size_t) TOPK_SURV_CAP);
    const int32_t * si = overflow ? nullptr : (surv_idx + (size_t) row * (size_t) TOPK_SURV_CAP);
    int32_t * dst = out_ids + (size_t) row * (size_t) K;

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t prefix;
    __shared__ uint32_t need;
    __shared__ uint32_t thr_key;
    __shared__ uint32_t cnt_gt;

    const int K_eff = K < N ? K : N;
    if (threadIdx.x == 0) {
        prefix = 0u;
        need   = (uint32_t) K_eff;
    }
    __syncthreads();

    // Pass 0: bits 31..21
    for (int i = threadIdx.x; i < 2048; i += NT) hist[i] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < M; i += NT) {
        atomicAdd(&hist[d_fkey(sv[i]) >> 21], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t rem = need;
        for (int b = 2047; b >= 0; --b) {
            if (hist[b] >= rem) {
                prefix = ((uint32_t) b) << 21;
                need = rem;
                break;
            }
            rem -= hist[b];
        }
    }
    __syncthreads();

    // Pass 1: bits 20..10
    for (int i = threadIdx.x; i < 2048; i += NT) hist[i] = 0u;
    __syncthreads();
    const uint32_t p0 = prefix;
    for (int i = threadIdx.x; i < M; i += NT) {
        const uint32_t k = d_fkey(sv[i]);
        if ((k & 0xffe00000u) == p0) atomicAdd(&hist[(k >> 10) & 2047u], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t rem = need;
        for (int b = 2047; b >= 0; --b) {
            if (hist[b] >= rem) {
                prefix = p0 | (((uint32_t) b) << 10);
                need = rem;
                break;
            }
            rem -= hist[b];
        }
    }
    __syncthreads();

    // Pass 2: bits 9..0
    for (int i = threadIdx.x; i < 1024; i += NT) hist[i] = 0u;
    __syncthreads();
    const uint32_t p1 = prefix;
    for (int i = threadIdx.x; i < M; i += NT) {
        const uint32_t k = d_fkey(sv[i]);
        if ((k & 0xfffffc00u) == p1) atomicAdd(&hist[k & 1023u], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t rem = need;
        for (int b = 1023; b >= 0; --b) {
            if (hist[b] >= rem) {
                thr_key = p1 | (uint32_t) b;
                break;
            }
            rem -= hist[b];
        }
        cnt_gt = 0u;
    }
    __syncthreads();

    const uint32_t thr = thr_key;
    for (int i = threadIdx.x; i < M; i += NT) {
        if (d_fkey(sv[i]) > thr) {
            const uint32_t pos = atomicAdd(&cnt_gt, 1u);
            if (pos < (uint32_t) K_eff) {
                dst[pos] = si ? si[i] : i;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && cnt_gt < (uint32_t) K_eff) {
        uint32_t pos = cnt_gt;
        for (int i = 0; i < M && pos < (uint32_t) K_eff; ++i) {
            if (d_fkey(sv[i]) == thr) {
                dst[pos++] = si ? si[i] : i;
            }
        }
    }
}

// Parallel selected cell position list builder: grid 8, block 256 (2048 threads = K_SEL).
__global__ void __launch_bounds__(256)
dsp2_build_sel_cells_kernel(const int32_t * __restrict__ top_pools, const dsp2_step_params * __restrict__ dp,
                            int kp, int32_t * __restrict__ out_cells, int32_t * __restrict__ out_count) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int n_pool_cells = dp->n_top * kp;
    const int n_tail = dp->anc_pos - dp->tail_start;
    const int total = n_pool_cells + n_tail;
    const int cnt = total < K_SEL ? total : K_SEL;
    if (idx == 0) {
        *out_count = cnt;
    }
    if (idx < cnt) {
        if (idx < n_pool_cells) {
            const int p = top_pools[idx / kp];
            out_cells[idx] = p * kp + (idx % kp);
        } else {
            out_cells[idx] = dp->tail_start + (idx - n_pool_cells);
        }
    }
}

// ---- 4-cell shared-memory tiled GQA Split-K QSA reader attention -------------------------------
// Grid: (NKV, rows, QSA_SPLITS), Block: 256 (8 warps = 1 GQA head per warp).
// Cooperatively loads 4 (K, V) cell pairs into 8 KB smem per tile (8x less HBM KV traffic than
// pure warp-per-head, 4x fewer barriers than single-cell sync).
constexpr int32_t QSA_SPLITS = 16;
constexpr int32_t GQA_GROUP  = NQ / NKV;  // 8

__global__ void __launch_bounds__(256)
dsp2_qsa_pre_split_kernel(const float * __restrict__ q,
                          q4a_kv kv, const dsp2_step_params * __restrict__ dp,
                          const int32_t * __restrict__ sel_cells, const int32_t * __restrict__ n_sel_ptr,
                          int n_splits, float * __restrict__ split_o, float * __restrict__ split_lse) {
    const int kvh  = blockIdx.x;
    const int r    = blockIdx.y;
    const int sp   = blockIdx.z;
    const int d    = threadIdx.x;      // 0..255 (HD = 256)
    const int g    = threadIdx.x >> 5; // 0..7: 1 GQA head per warp
    const int lane = threadIdx.x & 31; // 0..31: coalesced across each Q8_0 block
    const int hh   = kvh * GQA_GROUP + g;

    const int anc_pos = dp->anc_pos;
    const int seq     = dp->seq;
    const int max_cells = kv.max_pages * kv.page_cells;
    const int n_pre_raw = n_sel_ptr ? *n_sel_ptr : (anc_pos < K_SEL ? anc_pos : K_SEL);
    const int n_pre = (kv.pages && kv.page_tab && anc_pos > 0 && max_cells > 0)
                          ? (n_pre_raw < max_cells ? n_pre_raw : max_cells)
                          : 0;
    const int chunk = (n_pre + n_splits - 1) / n_splits;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk) < n_pre ? (i0 + chunk) : n_pre;

    const size_t hi = ((size_t) sp * (size_t) B + (size_t) r) * (size_t) NQ + (size_t) hh;
    if (i0 >= i1) {
        // Block-uniform early exit (i0, i1 depend only on blockIdx.z and dp).
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            split_o[hi * (size_t) HD + (size_t) (b * 32 + lane)] = 0.0f;
        }
        if (lane == 0) split_lse[hi] = -1e38f;
        return;
    }

    __shared__ float sm_k[4][HD];
    __shared__ float sm_v[4][HD];

    const float scale = 1.0f / sqrtf((float) HD);
    const float * qr_base = q + ((size_t) r * (size_t) NQ + (size_t) hh) * (size_t) HD;
    float qr[8];
    float oa[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        qr[b] = d_rbf16(qr_base[b * 32 + lane] * scale);
        oa[b] = 0.0f;
    }
    float mr = -1e38f;
    float lr = 0.0f;
    const bool is_q8 = (kv.kv_type == q4a_kv_q8_0);
    const int q8_blk = d >> 5;
    const int q8_sc_off = q8_blk * 34;
    const int q8_off = q8_sc_off + 2 + lane;

    for (int t = i0; t < i1; t += 4) {
        const int nt = (i1 - t) < 4 ? (i1 - t) : 4;
        for (int c = 0; c < nt; ++c) {
            const int cell = sel_cells ? sel_cells[t + c] : (t + c);
            const uint8_t * kr = q4a_k_row(kv, seq, cell, kvh);
            const uint8_t * vr = q4a_v_row(kv, seq, cell, kvh);
            if (is_q8) {
                const float ks = d_shfl_lane(lane == 0 ? d_q8_scale(kr + q8_sc_off) : 0.0f, 0);
                const float vs = d_shfl_lane(lane == 0 ? d_q8_scale(vr + q8_sc_off) : 0.0f, 0);
                sm_k[c][d] = d_rbf16((float) (int8_t) kr[q8_off] * ks);
                sm_v[c][d] = d_rbf16((float) (int8_t) vr[q8_off] * vs);
            } else {
                sm_k[c][d] = d_rbf16(q4k_kv_get(kv.kv_type, kr, d));
                sm_v[c][d] = d_rbf16(q4k_kv_get(kv.kv_type, vr, d));
            }
        }
        __syncthreads();
        for (int c = 0; c < nt; ++c) {
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                dot += qr[b] * sm_k[c][b * 32 + lane];
            }
            dot = d_warp_sum(dot);
            const float m_new = dot > mr ? dot : mr;
            const float alpha = lr > 0.0f ? expf(mr - m_new) : 0.0f;
            const float wt    = expf(dot - m_new);
            lr = lr * alpha + wt;
            mr = m_new;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                oa[b] = oa[b] * alpha + wt * sm_v[c][b * 32 + lane];
            }
        }
        __syncthreads();
    }

    const float inv = lr > 0.0f ? (1.0f / lr) : 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        split_o[hi * (size_t) HD + (size_t) (b * 32 + lane)] = oa[b] * inv;
    }
    if (lane == 0) {
        split_lse[hi] = lr > 0.0f ? (mr + logf(lr)) : -1e38f;
    }
}

__global__ void __launch_bounds__(256)
dsp2_qsa_merge_kernel(const float * __restrict__ q, const float * __restrict__ gate,
                      const float * __restrict__ k_blk, const float * __restrict__ v_blk,
                      const float * __restrict__ sink_logits,
                      const float * __restrict__ split_o, const float * __restrict__ split_lse,
                      int n_splits, int rows, bool has_pre, float * __restrict__ out) {
    const int hh = blockIdx.x;
    const int r  = blockIdx.y;
    if (hh >= NQ || r >= rows) {
        return;
    }
    const int kvh = hh / GQA_GROUP;
    const int d   = threadIdx.x;
    const int lane = d & 31;
    const int wid  = d >> 5;
    const float scale = 1.0f / sqrtf((float) HD);

    const float * qr = q + ((size_t) r * (size_t) NQ + (size_t) hh) * (size_t) HD;
    const float * gr = gate + ((size_t) r * (size_t) NQ + (size_t) hh) * (size_t) HD;

    // 1. Causal self-KV over rows 0..r.
    __shared__ float sb[B];
    __shared__ float wb[B];
    __shared__ float lse_blk_s;
    for (int c = wid; c <= r; c += 8) {
        const float * kc = k_blk + ((size_t) c * (size_t) NKV + (size_t) kvh) * (size_t) HD;
        float dot = 0.0f;
        for (int k = lane; k < HD; k += 32) {
            dot += qr[k] * kc[k];
        }
        dot = d_warp_sum(dot);
        if (lane == 0) sb[c] = dot * scale;
    }
    __syncthreads();
    if (d == 0) {
        float mx = sb[0];
        for (int c = 1; c <= r; ++c) mx = sb[c] > mx ? sb[c] : mx;
        float sum = 0.0f;
        for (int c = 0; c <= r; ++c) {
            wb[c] = expf(sb[c] - mx);
            sum += wb[c];
        }
        lse_blk_s = mx + logf(sum);
        const float inv = 1.0f / sum;
        for (int c = 0; c <= r; ++c) wb[c] *= inv;
    }
    __syncthreads();
    float o_blk_d = 0.0f;
    for (int c = 0; c <= r; ++c) {
        const float * vc = v_blk + ((size_t) c * (size_t) NKV + (size_t) kvh) * (size_t) HD;
        o_blk_d += wb[c] * vc[d];
    }

    // 2. Merge prefix splits + self-KV + sink.
    const float sk = sink_logits[hh];
    const float lse_b = lse_blk_s;
    float m_all = lse_b > sk ? lse_b : sk;
    if (has_pre) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const float ls = split_lse[((size_t) sp * (size_t) B + (size_t) r) * (size_t) NQ + (size_t) hh];
            if (ls > -1e37f && ls > m_all) m_all = ls;
        }
    }
    float den = expf(lse_b - m_all) + expf(sk - m_all);
    float num = expf(lse_b - m_all) * o_blk_d;
    if (has_pre) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const size_t hi = ((size_t) sp * (size_t) B + (size_t) r) * (size_t) NQ + (size_t) hh;
            const float ls = split_lse[hi];
            if (ls > -1e37f) {
                const float ws = expf(ls - m_all);
                den += ws;
                num += ws * split_o[hi * (size_t) HD + (size_t) d];
            }
        }
    }
    const float od = num / den;
    out[((size_t) r * (size_t) NQ + (size_t) hh) * (size_t) HD + (size_t) d] = d_rbf16(od * d_sigmoid(gr[d]));
}

// ---- GDN reader kernels (readonly L2 + inblock_wy L3/L4 with GGUF V-head permutation!) ----------

__global__ void dsp2_gdn_conv4_kernel(const float * __restrict__ cur, const float * __restrict__ bnd,
                                      const uint16_t * __restrict__ cw, int rows, int ch,
                                      const dsp2_step_params * __restrict__ dp, float * __restrict__ out) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= ch) {
        return;
    }
    float acc = 0.0f;
    for (int tap = 0; tap < 4; ++tap) {
        const int idx = r + tap;
        float val = 0.0f;
        if (idx < 3) {
            if (dp->bv[idx] && bnd) {
                val = bnd[(size_t) idx * (size_t) ch + (size_t) c];
            }
        } else {
            val = cur[(size_t) (idx - 3) * (size_t) ch + (size_t) c];
        }
        acc += d_bf16(cw[(size_t) c * 4u + (size_t) tap]) * val;
    }
    out[(size_t) r * (size_t) ch + (size_t) c] = acc;
}

// Read-only GDN L2: grid (GHv, rows), block 128 (one thread per value dim vd).
__global__ void __launch_bounds__(128)
dsp2_gdn_readonly_kernel(const float * __restrict__ qc, const float * __restrict__ S_ptr,
                         int rows, bool valid, float * __restrict__ o_gdn) {
    const int hh = blockIdx.x;
    const int r  = blockIdx.y;
    if (hh >= GDN_HV || r >= rows) {
        return;
    }
    const int kh = hh >> 1;
    const int h_src = ((hh & 1) * GDN_HK) + kh;  // GGUF tiled V-head permutation!
    __shared__ float qv[GDN_HD];
    __shared__ float sm[4];
    const int vd = threadIdx.x;
    const float q_raw = d_silu(qc[(size_t) r * (size_t) GDN_KD + (size_t) kh * (size_t) GDN_HD + (size_t) vd]);
    float ss = d_warp_sum(q_raw * q_raw);
    if ((vd & 31) == 0) sm[vd >> 5] = ss;
    __syncthreads();
    if (vd == 0) {
        sm[0] = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + 1e-6f);
    }
    __syncthreads();
    qv[vd] = d_rbf16(q_raw * sm[0]);
    __syncthreads();

    float out = 0.0f;
    if (valid && S_ptr) {
        const float * Sh = S_ptr + (size_t) h_src * (size_t) (GDN_HD * GDN_HD) + (size_t) vd * (size_t) GDN_HD;
        float dot = 0.0f;
        for (int kd = 0; kd < GDN_HD; kd += 4) {
            const float4 s4 = *reinterpret_cast<const float4 *>(Sh + kd);
            dot += qv[kd]     * d_rbf16(s4.x) +
                   qv[kd + 1] * d_rbf16(s4.y) +
                   qv[kd + 2] * d_rbf16(s4.z) +
                   qv[kd + 3] * d_rbf16(s4.w);
        }
        out = dot / sqrtf((float) GDN_HD);
    }
    o_gdn[((size_t) r * (size_t) GDN_HV + (size_t) hh) * (size_t) GDN_HD + (size_t) vd] = out;
}

// Compact-WY GDN L3/L4: grid (GHv), block 128 (one thread per value dim vd, computes all rows 0..B-1).
__global__ void __launch_bounds__(128)
dsp2_gdn_wy_kernel(const float * __restrict__ qc, const float * __restrict__ kvc,
                   const float * __restrict__ a_in, const float * __restrict__ b_in,
                   const float * __restrict__ dt_bias, const float * __restrict__ a_log,
                   const float * __restrict__ S_ptr, int rows, bool valid, float * __restrict__ o_gdn) {
    const int hh = blockIdx.x;
    if (hh >= GDN_HV) {
        return;
    }
    const int kh = hh >> 1;
    const int h_src = ((hh & 1) * GDN_HK) + kh;  // GGUF tiled V-head permutation!
    const int vd = threadIdx.x;
    const float gscale = 1.0f / sqrtf((float) GDN_HD);

    __shared__ float qh[B][GDN_HD];
    __shared__ float khv[B][GDN_HD];
    __shared__ float vh[B][GDN_HD];
    __shared__ float bh[B];
    __shared__ float cg[B];
    __shared__ float pd[B][B];
    __shared__ float inv[B][B];
    __shared__ float qk_mat[B][B];
    __shared__ float sm[4];

    for (int r = 0; r < rows; ++r) {
        const float qr = d_silu(qc[(size_t) r * (size_t) GDN_KD + (size_t) kh * (size_t) GDN_HD + (size_t) vd]);
        const float kr = d_silu(kvc[(size_t) r * (size_t) GDN_KVD + (size_t) kh * (size_t) GDN_HD + (size_t) vd]);
        vh[r][vd]      = d_silu(kvc[(size_t) r * (size_t) GDN_KVD + (size_t) GDN_KD + (size_t) hh * (size_t) GDN_HD + (size_t) vd]);

        float qss = d_warp_sum(qr * qr);
        float kss = d_warp_sum(kr * kr);
        if ((vd & 31) == 0) {
            sm[vd >> 5] = qss;
        }
        __syncthreads();
        const float qinv = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + 1e-6f);
        __syncthreads();
        if ((vd & 31) == 0) {
            sm[vd >> 5] = kss;
        }
        __syncthreads();
        const float kinv = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + 1e-6f);
        qh[r][vd]  = qr * qinv;
        khv[r][vd] = kr * kinv;
        __syncthreads();
    }

    if (vd == 0) {
        float run = 0.0f;
        for (int r = 0; r < rows; ++r) {
            const float xsp = a_in[(size_t) r * (size_t) GDN_HV + (size_t) hh] + dt_bias[hh];
            const float sp  = xsp > 20.0f ? xsp : log1pf(expf(xsp));
            const float gr  = -expf(a_log[hh]) * sp;
            bh[r] = d_sigmoid(b_in[(size_t) r * (size_t) GDN_HV + (size_t) hh]);
            run += gr;
            cg[r] = run;
        }
        float Lmat[B][B];
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                Lmat[i][j] = 0.0f;
                pd[i][j]   = 0.0f;
                qk_mat[i][j] = 0.0f;
            }
        }
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j <= i; ++j) {
                float qk = 0.0f;
                for (int d = 0; d < GDN_HD; ++d) qk += qh[i][d] * khv[j][d];
                qk_mat[i][j] = qk * gscale;
                if (j < i) {
                    pd[i][j] = expf(cg[i] - cg[j]);
                    float kk = 0.0f;
                    for (int d = 0; d < GDN_HD; ++d) kk += khv[i][d] * khv[j][d];
                    Lmat[i][j] = kk * bh[i] * pd[i][j];
                }
            }
        }
        float L2[B][B], L4[B][B], tmp[B][B];
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                float s = 0.0f;
                for (int k = 0; k < B; ++k) s += Lmat[i][k] * Lmat[k][j];
                L2[i][j] = s;
            }
        }
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                float s = 0.0f;
                for (int k = 0; k < B; ++k) s += L2[i][k] * L2[k][j];
                L4[i][j] = s;
            }
        }
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                const float eye = (i == j) ? 1.0f : 0.0f;
                float s = 0.0f;
                for (int k = 0; k < B; ++k) {
                    const float ek = (k == j) ? 1.0f : 0.0f;
                    s += ((i == k ? 1.0f : 0.0f) - Lmat[i][k]) * (ek + L2[k][j]);
                }
                tmp[i][j] = s;
                (void) eye;
            }
        }
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                float s = 0.0f;
                for (int k = 0; k < B; ++k) {
                    s += tmp[i][k] * ((k == j ? 1.0f : 0.0f) + L4[k][j]);
                }
                inv[i][j] = s;
            }
        }
    }
    __syncthreads();

    float rq[B], rk[B], rhs[B], delta[B];
    const float * Sh = (valid && S_ptr)
                           ? (S_ptr + (size_t) h_src * (size_t) (GDN_HD * GDN_HD) + (size_t) vd * (size_t) GDN_HD)
                           : nullptr;
    for (int r = 0; r < rows; ++r) {
        rq[r] = 0.0f;
        rk[r] = 0.0f;
    }
    if (Sh) {
        for (int kd = 0; kd < GDN_HD; kd += 4) {
            const float4 s4 = *reinterpret_cast<const float4 *>(Sh + kd);
            const float sv0 = d_rbf16(s4.x);
            const float sv1 = d_rbf16(s4.y);
            const float sv2 = d_rbf16(s4.z);
            const float sv3 = d_rbf16(s4.w);
            for (int r = 0; r < rows; ++r) {
                const float4 q4 = *reinterpret_cast<const float4 *>(&qh[r][kd]);
                const float4 k4 = *reinterpret_cast<const float4 *>(&khv[r][kd]);
                rq[r] += d_rbf16(q4.x) * sv0 + d_rbf16(q4.y) * sv1 + d_rbf16(q4.z) * sv2 + d_rbf16(q4.w) * sv3;
                rk[r] += d_rbf16(k4.x) * sv0 + d_rbf16(k4.y) * sv1 + d_rbf16(k4.z) * sv2 + d_rbf16(k4.w) * sv3;
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        rhs[r] = (vh[r][vd] - rk[r] * expf(cg[r])) * bh[r];
    }
    for (int i = 0; i < rows; ++i) {
        float s = 0.0f;
        for (int j = 0; j <= i; ++j) {
            s += inv[i][j] * rhs[j];
        }
        delta[i] = s;
    }
    for (int i = 0; i < rows; ++i) {
        float intra = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float decay = (i == j) ? 1.0f : pd[i][j];
            intra += qk_mat[i][j] * decay * delta[j];
        }
        o_gdn[((size_t) i * (size_t) GDN_HV + (size_t) hh) * (size_t) GDN_HD + (size_t) vd] =
            rq[i] * gscale * expf(cg[i]) + intra;
    }
}

__global__ void __launch_bounds__(128)
dsp2_gdn_norm_gate_kernel(const float * __restrict__ o_gdn, const float * __restrict__ z,
                          const uint16_t * __restrict__ norm_w, int rows, float eps,
                          float * __restrict__ og) {
    const int hh = blockIdx.x;
    const int r  = blockIdx.y;
    if (hh >= GDN_HV || r >= rows) {
        return;
    }
    const int d = threadIdx.x;
    const size_t off = ((size_t) r * (size_t) GDN_HV + (size_t) hh) * (size_t) GDN_HD + (size_t) d;
    const float v = o_gdn[off];
    float ss = d_warp_sum(v * v);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float) GDN_HD + eps);
    }
    __syncthreads();
    og[off] = d_rbf16(v * sm[0] * d_bf16(norm_w[d]) * d_sigmoid(z[off]));
}

// ---- QSP Bridge kernels -------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
dsp2_qsp_topm_emb_kernel(const float * __restrict__ core_logits,
                         const uint16_t * __restrict__ emb_core,
                         const float * __restrict__ raw_e,
                         int rows_m1, float beta,
                         float * __restrict__ e_in) {
    // blockIdx.x == 0 copies raw_e into e_in[0]; blocks 1..rows_m1 compute soft top-16 mixture.
    const int r = blockIdx.x;
    if (r == 0) {
        for (int d = threadIdx.x; d < H; d += 256) {
            e_in[d] = raw_e[d];
        }
        return;
    }
    const int lr_idx = r - 1;
    if (lr_idx >= rows_m1) {
        return;
    }
    const float * lr = core_logits + (size_t) lr_idx * (size_t) CORE_K;

    // Load all 8192 logits into shared memory (32 KB) once coalesced, then 16 parallel argmax rounds.
    __shared__ float slr[CORE_K];
    __shared__ float sm_v[8];
    __shared__ int   sm_i[1];
    __shared__ float top_w[TOP_M];
    __shared__ int   top_id[TOP_M];

    for (int i = threadIdx.x; i < CORE_K; i += 256) {
        slr[i] = d_rbf16(lr[i]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int m = 0; m < TOP_M; ++m) {
        float bv = -1e38f;
        int   bi = CORE_K;
        for (int i = threadIdx.x; i < CORE_K; i += 256) {
            const float v = slr[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        const float wm = d_warp_max(bv);
        if (lane == 0) sm_v[wid] = wm;
        __syncthreads();
        if (threadIdx.x == 0) {
            float gm = sm_v[0];
            for (int w = 1; w < 8; ++w) gm = sm_v[w] > gm ? sm_v[w] : gm;
            sm_v[0] = gm;
            sm_i[0] = CORE_K;
        }
        __syncthreads();
        const float gm = sm_v[0];
        if (bv == gm) {
            atomicMin(&sm_i[0], bi);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int gi = sm_i[0];
            top_w[m]  = gm;
            top_id[m] = gi;
            slr[gi]   = -1e38f;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float mx = top_w[0] * beta;
        float sum = 0.0f;
        for (int m = 0; m < TOP_M; ++m) {
            top_w[m] = expf(top_w[m] * beta - mx);
            sum += top_w[m];
        }
        const float inv = 1.0f / sum;
        for (int m = 0; m < TOP_M; ++m) {
            top_w[m] = d_rbf16(top_w[m] * inv);
        }
    }
    __syncthreads();
    float * dst = e_in + (size_t) r * (size_t) H;
    for (int d = threadIdx.x; d < H; d += 256) {
        float acc = 0.0f;
        for (int m = 0; m < TOP_M; ++m) {
            acc += top_w[m] * d_bf16(emb_core[(size_t) top_id[m] * (size_t) H + (size_t) d]);
        }
        dst[d] = d_rbf16(acc);
    }
}

__global__ void dsp2_spine_alibi_kernel(const float * __restrict__ q, const float * __restrict__ k,
                                        const float * __restrict__ v, int rows, float * __restrict__ u) {
    const int hh = blockIdx.x;
    const int i  = blockIdx.y;
    if (hh >= SPINE_H || i >= rows) {
        return;
    }
    const float slope = -0.25f * powf(2.0f, (float) hh / (float) (SPINE_H - 1));
    const float scale = 1.0f / sqrtf((float) SPINE_HD);
    __shared__ float sc[B];
    __shared__ float pw[B];
    if (threadIdx.x == 0) {
        float mx = -1e38f;
        for (int j = 0; j <= i; ++j) {
            float dot = 0.0f;
            for (int d = 0; d < SPINE_HD; ++d) {
                dot += q[(size_t) i * (size_t) SPINE_DIM + (size_t) (hh * SPINE_HD + d)] *
                       k[(size_t) j * (size_t) SPINE_DIM + (size_t) (hh * SPINE_HD + d)];
            }
            sc[j] = dot * scale + slope * (float) (i - j);
            mx = sc[j] > mx ? sc[j] : mx;
        }
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            pw[j] = expf(sc[j] - mx);
            sum += pw[j];
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j <= i; ++j) pw[j] *= inv;
    }
    __syncthreads();
    const int d = threadIdx.x;
    if (d < SPINE_HD) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            acc += pw[j] * v[(size_t) j * (size_t) SPINE_DIM + (size_t) (hh * SPINE_HD + d)];
        }
        u[(size_t) i * (size_t) SPINE_DIM + (size_t) (hh * SPINE_HD + d)] = d_rbf16(acc);
    }
}

__global__ void dsp2_qsp_write_kernel(float * __restrict__ h, const float * __restrict__ delta,
                                      int rows, float write_scale) {
    const int r = blockIdx.x;
    if (r >= rows) {
        return;
    }
    float * hr = h + (size_t) r * (size_t) H;
    const float * dr = delta + (size_t) r * (size_t) H;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        ss += hr[d] * hr[d];
    }
    ss = d_warp_sum(ss);
    __shared__ float sm[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        const float m = tot / (float) H;
        sm[0] = sqrtf(m > 1e-30f ? m : 1e-30f);
    }
    __syncthreads();
    const float s = sm[0] * write_scale;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        hr[d] = d_rbf16(hr[d] + s * dr[d]);
    }
}

// ---- Target LM head Pass-1 (multi-M warp-per-row) & Tail Walk candidate dots --------------------

// Coalesced Q8_0 multi-M LM head: 8 threads per Q8_0 block (4 blocks per warp),
// 2-byte-aligned uint16_t loads -> 100% coalesced 32B quarter-warp reads, float4 smem TILE=512.
template <int MAXM, int WARPS, bool EXACT_M = false>
__global__ void __launch_bounds__(WARPS * 32)
dsp2_head_q8_0_kernel(const float * __restrict__ x, const uint8_t * __restrict__ w,
                      uint64_t w_rb, float w_scale, int n_in, int n_out, int rows, float * __restrict__ y) {
    constexpr int TILE = 512;  // 16 Q8_0 blocks per tile; MAXM=7 -> 14 KB smem
    __shared__ __align__(16) float sx[MAXM * TILE];

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int grp  = lane >> 3;  // 0..3: 4 Q8_0 blocks per warp
    const int sub  = lane & 7;   // 0..7: 4 contiguous int8 per thread
    const int row  = blockIdx.x * WARPS + wid;
    const bool ok  = row < n_out;
    const uint8_t * wr = ok ? (w + (uint64_t) row * w_rb) : nullptr;
    const int m_eff = EXACT_M ? MAXM : rows;

    float acc[MAXM];
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < n_in; k0 += TILE) {
        const int kl = (n_in - k0) < TILE ? (n_in - k0) : TILE;
        const int kl4 = kl >> 2;
        const int total4 = m_eff * kl4;
        for (int idx = threadIdx.x; idx < total4; idx += WARPS * 32) {
            const int m = idx / kl4;
            const int c4 = (idx - m * kl4) << 2;
            *reinterpret_cast<float4 *>(sx + m * TILE + c4) =
                *reinterpret_cast<const float4 *>(x + (size_t) m * (size_t) n_in + (size_t) (k0 + c4));
        }
        __syncthreads();

        if (ok) {
            const int b0 = k0 >> 5;
            const int nb = kl >> 5;
            for (int bl = grp; bl < nb; bl += 4) {
                const uint8_t * bp = wr + (size_t) (b0 + bl) * 34u;
                const float d = d_shfl_lane(sub == 0 ? d_q8_scale(bp) : 0.0f, grp * 8);
                float w4[4];
                d_load_q8_4(bp + 2 + sub * 4, w4);
                const int c = bl * 32 + sub * 4;
                #pragma unroll
                for (int m = 0; m < MAXM; ++m) {
                    if (EXACT_M || m < rows) {
                        const float4 xv = *reinterpret_cast<const float4 *>(sx + m * TILE + c);
                        acc[m] += (xv.x * w4[0] + xv.y * w4[1] + xv.z * w4[2] + xv.w * w4[3]) * d;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (ok) {
        #pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (EXACT_M || m < rows) {
                const float s = d_warp_sum(acc[m]) * w_scale;
                if (lane == 0) {
                    y[(size_t) m * (size_t) n_out + (size_t) row] = s;
                }
            }
        }
    }
}

template <uint32_t TYPE, int MAXM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
dsp2_head_generic_kernel(const float * __restrict__ x, const uint8_t * __restrict__ w,
                         uint64_t w_rb, float w_scale, int n_in, int n_out, int rows, float * __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int row  = blockIdx.x * WARPS + wid;
    if (row >= n_out) {
        return;
    }
    const uint8_t * wr = w + (uint64_t) row * w_rb;
    constexpr int QK    = q4d<TYPE>::QK;
    constexpr int BYTES = q4d<TYPE>::BYTES;
    const int nb = n_in / QK;
    float acc[MAXM];
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.0f;

    if constexpr (QK == 1) {
        for (int k = lane; k < n_in; k += 32) {
            float v[1];
            q4d<TYPE>::template run<1>(wr + (size_t) k * (size_t) BYTES, 0, v);
            #pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m < rows) acc[m] += x[(size_t) m * (size_t) n_in + (size_t) k] * v[0];
            }
        }
    } else {
        for (int b = lane; b < nb; b += 32) {
            const uint8_t * bp = wr + (size_t) b * (size_t) BYTES;
            for (int i0 = 0; i0 < QK; i0 += 8) {
                float v[8];
                q4d<TYPE>::template run<8>(bp, i0, v);
                #pragma unroll
                for (int m = 0; m < MAXM; ++m) {
                    if (m < rows) {
                        const float * xm = x + (size_t) m * (size_t) n_in + (size_t) (b * QK + i0);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[m] += xm[j] * v[j];
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (m < rows) {
            const float s = d_warp_sum(acc[m]) * w_scale;
            if (lane == 0) {
                y[(size_t) m * (size_t) n_out + (size_t) row] = s;
            }
        }
    }
}

// Tail candidate dot: grid (cdiv(K_CAND, WARPS)), block (WARPS * 32).
// Loads x[H] into shared mem once per block; coalesced 8-threads-per-block Q8_0 path.
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
dsp2_cand_dot_kernel(const float * __restrict__ x, const int32_t * __restrict__ cand_ids,
                     int K, const uint8_t * __restrict__ w, uint32_t w_type,
                     uint64_t w_rb, float w_scale, float * __restrict__ scores) {
    __shared__ __align__(16) float sx[H];
    for (int i = threadIdx.x; i < H / 4; i += WARPS * 32) {
        *reinterpret_cast<float4 *>(sx + i * 4) = *reinterpret_cast<const float4 *>(x + i * 4);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int idx  = blockIdx.x * WARPS + wid;
    if (idx >= K) {
        return;
    }
    const int32_t row = cand_ids[idx];
    const uint8_t * wr = w + (uint64_t) row * w_rb;
    float acc = 0.0f;
    if (w_type == q4::T_Q8_0) {
        const int nb  = H / 32;
        const int grp = lane >> 3;
        const int sub = lane & 7;
        for (int bl = grp; bl < nb; bl += 4) {
            const uint8_t * bp = wr + (size_t) bl * 34u;
            const float d = d_shfl_lane(sub == 0 ? d_q8_scale(bp) : 0.0f, grp * 8);
            float w4[4];
            d_load_q8_4(bp + 2 + sub * 4, w4);
            const float4 xv = *reinterpret_cast<const float4 *>(sx + bl * 32 + sub * 4);
            acc += (xv.x * w4[0] + xv.y * w4[1] + xv.z * w4[2] + xv.w * w4[3]) * d;
        }
    } else if (w_type == q4::T_BF16) {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(wr);
        for (int k = lane; k < H; k += 32) acc += sx[k] * d_bf16(p[k]);
    } else if (w_type == q4::T_F16) {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(wr);
        for (int k = lane; k < H; k += 32) acc += sx[k] * q4_f16_to_f32(p[k]);
    } else if (w_type == q4::T_F32) {
        const float * p = reinterpret_cast<const float *>(wr);
        for (int k = lane; k < H; k += 32) acc += sx[k] * p[k];
    } else if (w_type == q4::T_Q6_K) {
        for (int b = 0; b < H / 256; ++b) {
            float v[8];
            q4d<q4::T_Q6_K>::run<8>(wr + (size_t) b * 210u, lane * 8, v);
            const float * xb = sx + b * 256 + lane * 8;
            for (int j = 0; j < 8; ++j) acc += xb[j] * v[j];
        }
    } else if (w_type == q4::T_Q4_K) {
        for (int b = 0; b < H / 256; ++b) {
            float v[8];
            q4d<q4::T_Q4_K>::run<8>(wr + (size_t) b * 144u, lane * 8, v);
            const float * xb = sx + b * 256 + lane * 8;
            for (int j = 0; j < 8; ++j) acc += xb[j] * v[j];
        }
    } else if (w_type == q4::T_Q5_K) {
        for (int b = 0; b < H / 256; ++b) {
            float v[8];
            q4d<q4::T_Q5_K>::run<8>(wr + (size_t) b * 176u, lane * 8, v);
            const float * xb = sx + b * 256 + lane * 8;
            for (int j = 0; j < 8; ++j) acc += xb[j] * v[j];
        }
    }
    const float s = d_warp_sum(acc) * w_scale;
    if (lane == 0) {
        scores[idx] = s;
    }
}

// Gather one embedding row (from GPU raw tok_embd) and write to dst[H] FP32 (BF16-rounded).
__global__ void dsp2_embed_row_kernel(const uint8_t * __restrict__ tok_embd, uint32_t te_type,
                                      uint64_t te_rb, int32_t tok, const int32_t * __restrict__ tok_ptr,
                                      float * __restrict__ dst) {
    const int32_t id = tok_ptr ? *tok_ptr : tok;
    const uint8_t * row = tok_embd + (uint64_t) id * te_rb;
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= H) {
        return;
    }
    float v = 0.0f;
    if (te_type == q4::T_BF16) {
        v = d_bf16(reinterpret_cast<const uint16_t *>(row)[i]);
    } else if (te_type == q4::T_F16) {
        v = d_rbf16(q4_f16_to_f32(reinterpret_cast<const uint16_t *>(row)[i]));
    } else if (te_type == q4::T_F32) {
        v = d_rbf16(reinterpret_cast<const float *>(row)[i]);
    } else if (te_type == q4::T_Q8_0) {
        const uint8_t * b = row + (i >> 5) * 34;
        const float d = q4_f16_to_f32((uint16_t) (b[0] | ((uint32_t) b[1] << 8)));
        v = d_rbf16((float) (int8_t) b[2 + (i & 31)] * d);
    } else if (te_type == q4::T_Q6_K) {
        float tmp[1];
        q4d<q4::T_Q6_K>::run<1>(row + (i / 256) * 210u, i & 255, tmp);
        v = d_rbf16(tmp[0]);
    } else if (te_type == q4::T_Q4_K) {
        float tmp[1];
        q4d<q4::T_Q4_K>::run<1>(row + (i / 256) * 144u, i & 255, tmp);
        v = d_rbf16(tmp[0]);
    } else if (te_type == q4::T_Q5_K) {
        float tmp[1];
        q4d<q4::T_Q5_K>::run<1>(row + (i / 256) * 176u, i & 255, tmp);
        v = d_rbf16(tmp[0]);
    }
    dst[i] = v;
}

__global__ void dsp2_tail_swiglu_add_kernel(const float * __restrict__ base_g,
                                            const float * __restrict__ g_e,
                                            const float * __restrict__ base_u,
                                            const float * __restrict__ u_e,
                                            int n, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = d_rbf16(base_g[i] + g_e[i]);
        const float u = d_rbf16(base_u[i] + u_e[i]);
        out[i] = d_rbf16(d_silu(g) * u);
    }
}

__global__ void __launch_bounds__(256)
dsp2_tail_argmax_kernel(const float * __restrict__ scores, const int32_t * __restrict__ cand_ids,
                        int K, int s, int32_t * __restrict__ out_toks, float * __restrict__ out_conf) {
    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    auto better = [](float a, int ia, float b, int ib) {
        return a > b || (a == b && ia < ib);
    };
    float best_val = -1e38f;
    int   best_idx = 0;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float v = scores[k];
        if (better(v, k, best_val, best_idx)) {
            best_val = v;
            best_idx = k;
        }
    }
    sm_v[wid] = d_warp_max(best_val);
    __syncthreads();
    if (threadIdx.x == 0) {
        float gmax = sm_v[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > gmax) gmax = sm_v[w];
        }
        sm_v[0] = gmax;
        sm_i[0] = K;
    }
    __syncthreads();
    const float mx = sm_v[0];
    if (best_val == mx) {
        atomicMin(&sm_i[0], best_idx);
    }
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        sum += expf(scores[k] - mx);
    }
    sum = d_warp_sum(sum);
    if (lane == 0) sm_v[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_v[w];
        out_toks[s] = cand_ids[sm_i[0]];
        out_conf[s] = tot > 0.0f ? (1.0f / tot) : 1.0f;
    }
}

// ---- GPU handle & allocator ---------------------------------------------------------------------

struct dsp2_dev_layer {
    const uint16_t * in_norm = nullptr;
    const uint16_t * post_norm = nullptr;
    const uint16_t * attn_base = nullptr;
    const uint16_t * attn_proj = nullptr;
    const uint16_t * mlp_base = nullptr;
    const uint16_t * mlp_proj = nullptr;
    const uint16_t * ctx_inject = nullptr;  // pre-folded [H, H] BF16
    const uint16_t * wq = nullptr;
    const uint16_t * wk = nullptr;
    const uint16_t * wv = nullptr;
    const uint16_t * wo = nullptr;
    const uint16_t * q_norm = nullptr;
    const uint16_t * k_norm = nullptr;
    const uint16_t * q_scale = nullptr;
    const float *    sink_logits = nullptr;
    const uint16_t * o_adapt_down = nullptr;
    const uint16_t * o_adapt_up = nullptr;
    const uint16_t * mlp_gate = nullptr;
    const uint16_t * mlp_up = nullptr;
    const uint16_t * mlp_down = nullptr;
    q4::dspine2_gdn_mode gdn_mode = q4::dspine2_gdn_mode::none;
    int32_t          gdn_cap_idx = -1;
    const uint16_t * g_wq = nullptr;
    const uint16_t * g_wz = nullptr;
    const uint16_t * g_conv_q = nullptr;
    const uint16_t * g_norm_w = nullptr;
    const uint16_t * g_out_proj = nullptr;  // pre-folded [H, GDN_VD] BF16
    const uint16_t * g_wkv = nullptr;
    const uint16_t * g_wa = nullptr;
    const uint16_t * g_wb = nullptr;
    const uint16_t * g_conv_kv = nullptr;
    const float *    g_dt_bias = nullptr;
    const float *    g_a_log = nullptr;
};

struct dsp2_dev_hop {
    const uint16_t * read_norm = nullptr;
    const uint16_t * read_gate = nullptr;
    const uint16_t * read_down = nullptr;
    const uint16_t * read_up = nullptr;  // pre-folded [H, QSP_RANK] BF16
    const uint16_t * emb_norm = nullptr;
    const uint16_t * state_norm = nullptr;
    const uint16_t * write_proj = nullptr;
    float            beta = 1.0f;
    float            write_scale = 0.0f;
};

struct dsp2_handle_impl final : q4::dspine2_gpu_handle {
    int      dev = 0;
    uint64_t bytes = 0;
    int32_t  n_vocab = q4::dspine2_model::V;
    float    eps = 1e-6f;
    float    rope_theta = 10000000.0f;
    std::array<int32_t, 2> qsp_hop_layers = {3, 4};

    std::vector<void *> allocs;
    q4g_stream_t own_stream = nullptr;

    // Entry weights
    std::array<const uint16_t *, N_AUX> aux_norms{};
    const uint16_t * aux_down = nullptr;
    const uint16_t * aux_up = nullptr;
    const uint16_t * mtp_enorm = nullptr;
    const uint16_t * mtp_hnorm = nullptr;
    const uint16_t * mtp_eh_folded = nullptr;
    const uint16_t * si_enorm = nullptr;
    const uint16_t * si_hnorm = nullptr;
    const uint16_t * si_down = nullptr;
    const uint16_t * si_up = nullptr;
    const uint16_t * si_embed = nullptr;
    const uint16_t * ctx_proj = nullptr;
    const uint16_t * ctx_norm = nullptr;
    const float *    probs_5x6 = nullptr;

    std::array<dsp2_dev_layer, NL> layers{};
    const uint16_t * final_norm = nullptr;

    // QSP
    const uint16_t * emb_core = nullptr;
    const uint16_t * lm_core = nullptr;
    const uint16_t * spine_q = nullptr;
    const uint16_t * spine_k = nullptr;
    const uint16_t * spine_v = nullptr;
    std::array<dsp2_dev_hop, 2> hops{};

    // Tail (pre-split into h_tail [0..H) and e_cur [H..2*H) halves to compute h_tail once per round!)
    const uint16_t * tail_h_norm = nullptr;
    const uint16_t * tail_embed_norm = nullptr;
    const uint16_t * tail_gate_h = nullptr;
    const uint16_t * tail_gate_e = nullptr;
    const uint16_t * tail_up_h = nullptr;
    const uint16_t * tail_up_e = nullptr;
    const uint16_t * tail_down_proj = nullptr;

    // Embedding table (either GPU-resident raw copy or host fallback)
    const uint8_t * d_tok_embd = nullptr;
    uint32_t        te_type = 0;
    uint64_t        te_rb = 0;
    const uint8_t * h_tok_embd = nullptr;  // host fallback (mapped target or raw copy)

    // Pre-allocated workspace (zero allocs per draft round!)
    float * raw_e = nullptr;          // [H]
    float * aux_cat = nullptr;        // [5*H]
    float * aux_lat = nullptr;        // [AUX_RANK]
    float * aux_delta = nullptr;      // [H]
    float * h_fused = nullptr;        // [H]
    float * mtp_cat = nullptr;        // [2*H]
    float * si_cat = nullptr;         // [2*H]
    float * mtp_delta = nullptr;      // [H]
    float * si_lat = nullptr;         // [6*SLOT_RANK]
    float * taps6 = nullptr;          // [6*H]
    float * base_ctx = nullptr;       // [H]
    float * raw_ctx = nullptr;        // [NL*H]
    float * ctx_n = nullptr;          // [NL*H]
    float * ctx_delta = nullptr;      // [NL*H]
    float * anc_rms = nullptr;        // [1]
    float * h = nullptr;              // [B*H]
    float * hn = nullptr;             // [B*H]
    float * hn_conv = nullptr;        // [B*H]
    float * ak = nullptr;             // [B*CONV_PROJ]
    float * qg = nullptr;             // [B*NQ*2*HD]
    float * q = nullptr;              // [B*NQ*HD]
    float * gate = nullptr;           // [B*NQ*HD]
    float * k_raw = nullptr;          // [B*NKV*HD]
    float * k_blk = nullptr;          // [B*NKV*HD]
    float * v_blk = nullptr;          // [B*NKV*HD]
    float * ao_heads = nullptr;       // [B*NQ*HD]
    float * ao = nullptr;             // [B*H]
    float * oad_lat = nullptr;        // [B*256]
    float * oad_up = nullptr;         // [B*H]
    float * g_q = nullptr;            // [B*GDN_KD]
    float * g_z = nullptr;            // [B*GDN_VD]
    float * g_qbnd = nullptr;         // [3*GDN_KD]
    float * g_qc = nullptr;           // [B*GDN_KD]
    float * g_kv = nullptr;           // [B*GDN_KVD]
    float * g_kvbnd = nullptr;        // [3*GDN_KVD]
    float * g_kvc = nullptr;          // [B*GDN_KVD]
    float * g_a = nullptr;            // [B*GDN_HV]
    float * g_b = nullptr;            // [B*GDN_HV]
    float * g_o = nullptr;            // [B*GDN_VD]
    float * g_og = nullptr;           // [B*GDN_VD]
    float * g_out = nullptr;          // [B*H]
    float * mg = nullptr;             // [B*FFN]
    float * mu = nullptr;             // [B*FFN]
    float * hq = nullptr;             // [B*H]
    float * qsp_g = nullptr;          // [B*QSP_RANK]
    float * qsp_d = nullptr;          // [B*QSP_RANK]
    float * qsp_up = nullptr;         // [B*H]
    float * core_logits = nullptr;    // [B*CORE_K]
    float * e_in = nullptr;           // [B*H]
    float * hsn = nullptr;            // [B*H]
    float * een = nullptr;            // [B*H]
    float * sp_q = nullptr;           // [B*SPINE_DIM]
    float * sp_k = nullptr;           // [B*SPINE_DIM]
    float * sp_v = nullptr;           // [B*SPINE_DIM]
    float * sp_u = nullptr;           // [B*SPINE_DIM]
    float * p1_logits = nullptr;      // [B*n_vocab]
    int32_t * cand_ids = nullptr;     // [B*K_CAND]
    float * cand_scores = nullptr;    // [B*K_CAND]
    float * h_tail = nullptr;         // [B*H]
    float * e_cur = nullptr;          // [H]
    float * t_en = nullptr;           // [H]
    float * t_base_g = nullptr;       // [B*TAIL_FFN]
    float * t_base_u = nullptr;       // [B*TAIL_FFN]
    float * t_g = nullptr;            // [TAIL_FFN]
    float * t_u = nullptr;            // [TAIL_FFN]
    float * t_sw = nullptr;           // [H]
    float * t_x = nullptr;            // [H]
    int32_t * out_toks = nullptr;     // [B]
    float * out_conf = nullptr;       // [B]
    // QSA split-K scratch
    float * qsa_split_o = nullptr;    // [QSA_SPLITS*B*NQ*HD]
    float * qsa_split_lse = nullptr;  // [QSA_SPLITS*B*NQ]
    // 2-stage multi-block top-K scratch
    uint32_t * topk_hist = nullptr;      // [B*2048]
    uint32_t * topk_thr = nullptr;       // [B]
    uint32_t * topk_cnt = nullptr;       // [B]
    float *    topk_surv_val = nullptr;  // [B*TOPK_SURV_CAP]
    int32_t *  topk_surv_idx = nullptr;  // [B*TOPK_SURV_CAP]
    // QSA selection buffers (for a > 2048)
    float * idx_q = nullptr;          // [1024] (plenty for ih*idim)
    float * idx_rope = nullptr;       // [256]
    float * pool_scores = nullptr;    // [4096]
    int32_t * top_pools = nullptr;    // [512]
    int32_t * sel_cells = nullptr;    // [K_SEL]
    int32_t * n_sel = nullptr;        // [1]
    int32_t   pool_cap = 4096;

    // Host scratch & pinned D2H buffers
    std::vector<float> h_tmp_e;
    int32_t * h_cids_pin = nullptr;
    float *   h_csc_pin  = nullptr;
    int32_t * h_toks_pin = nullptr;
    float *   h_conf_pin = nullptr;
    dsp2_step_params * h_params_pin = nullptr;
    dsp2_step_params * d_params     = nullptr;

#if defined(Q4_GPU_CUDA)
    struct graph_key {
        int32_t  seq = -1, n_prop = 0, pool_grid_cap = 0, V = 0;
        uint32_t kv_type = 0;
        uint8_t  use_sel = 0, has_pre = 0, valid = 0;
        const void * pages = nullptr, * page_tab = nullptr, * head = nullptr;
        const void * h_prev = nullptr, * aux_prev = nullptr, * qsa_query = nullptr;
        const void * gdn_bnd_x = nullptr, * gdn_s0 = nullptr, * gdn_s1 = nullptr;
        const void * pool_scores = nullptr;
        bool operator==(const graph_key & o) const {
            return std::memcmp(this, &o, sizeof(*this)) == 0;
        }
    };
    struct graph_entry {
        graph_key        key{};
        q4g_graph_t      graph = nullptr;
        q4g_graph_exec_t exec  = nullptr;
        uint64_t         used  = 0;
    };
    std::array<graph_entry, 4> graphs{};
    uint64_t                   graph_clock = 0;
#endif

    ~dsp2_handle_impl() override {
        int prev = -1;
        (void) Q4G(GetDevice)(&prev);
        (void) Q4G(SetDevice)(dev);
#if defined(Q4_GPU_CUDA)
        for (auto & ge : graphs) {
            if (ge.exec)  (void) cudaGraphExecDestroy(ge.exec);
            if (ge.graph) (void) cudaGraphDestroy(ge.graph);
            ge.exec = nullptr;
            ge.graph = nullptr;
        }
#endif
        for (void * p : allocs) {
            (void) Q4G(Free)(p);
        }
        if (h_cids_pin)   (void) q4g_free_host(h_cids_pin);
        if (h_csc_pin)    (void) q4g_free_host(h_csc_pin);
        if (h_toks_pin)   (void) q4g_free_host(h_toks_pin);
        if (h_conf_pin)   (void) q4g_free_host(h_conf_pin);
        if (h_params_pin) (void) q4g_free_host(h_params_pin);
        if (own_stream) {
            (void) Q4G(StreamDestroy)(own_stream);
        }
        if (prev >= 0 && prev != dev) {
            (void) Q4G(SetDevice)(prev);
        }
    }

    int      device() const override { return dev; }
    uint64_t vram_bytes() const override { return bytes; }

    template <class T> T * dev_alloc(size_t count) {
        const size_t b = count * sizeof(T);
        void * p = nullptr;
        ck(Q4G(Malloc)(&p, b), "dspine2 Malloc");
        allocs.push_back(p);
        bytes += (uint64_t) b;
        return static_cast<T *>(p);
    }

    template <class T> T * upload(const T * host, size_t count) {
        T * d = dev_alloc<T>(count);
        ck(Q4G(Memcpy)(d, host, count * sizeof(T), Q4G(MemcpyHostToDevice)), "dspine2 upload");
        return d;
    }

    void alloc_workspace() {
        raw_e       = dev_alloc<float>(H);
        aux_cat     = dev_alloc<float>(N_AUX * H);
        aux_lat     = dev_alloc<float>(AUX_RANK);
        aux_delta   = dev_alloc<float>(H);
        h_fused     = dev_alloc<float>(H);
        mtp_cat     = dev_alloc<float>(2 * H);
        si_cat      = dev_alloc<float>(2 * H);
        mtp_delta   = dev_alloc<float>(H);
        si_lat      = dev_alloc<float>(6 * SLOT_RANK);
        taps6       = dev_alloc<float>(6 * H);
        base_ctx    = dev_alloc<float>(H);
        raw_ctx     = dev_alloc<float>(NL * H);
        ctx_n       = dev_alloc<float>(NL * H);
        ctx_delta   = dev_alloc<float>(NL * H);
        anc_rms     = dev_alloc<float>(1);
        h           = dev_alloc<float>(B * H);
        hn          = dev_alloc<float>(B * H);
        hn_conv     = dev_alloc<float>(B * H);
        ak          = dev_alloc<float>(B * CONV_PROJ);
        qg          = dev_alloc<float>(B * NQ * 2 * HD);
        q           = dev_alloc<float>(B * NQ * HD);
        gate        = dev_alloc<float>(B * NQ * HD);
        k_raw       = dev_alloc<float>(B * NKV * HD);
        k_blk       = dev_alloc<float>(B * NKV * HD);
        v_blk       = dev_alloc<float>(B * NKV * HD);
        ao_heads    = dev_alloc<float>(B * NQ * HD);
        ao          = dev_alloc<float>(B * H);
        oad_lat     = dev_alloc<float>(B * 256);
        oad_up      = dev_alloc<float>(B * H);
        g_q         = dev_alloc<float>(B * GDN_KD);
        g_z         = dev_alloc<float>(B * GDN_VD);
        g_qbnd      = dev_alloc<float>(3 * GDN_KD);
        g_qc        = dev_alloc<float>(B * GDN_KD);
        g_kv        = dev_alloc<float>(B * GDN_KVD);
        g_kvbnd     = dev_alloc<float>(3 * GDN_KVD);
        g_kvc       = dev_alloc<float>(B * GDN_KVD);
        g_a         = dev_alloc<float>(B * GDN_HV);
        g_b         = dev_alloc<float>(B * GDN_HV);
        g_o         = dev_alloc<float>(B * GDN_VD);
        g_og        = dev_alloc<float>(B * GDN_VD);
        g_out       = dev_alloc<float>(B * H);
        mg          = dev_alloc<float>(B * FFN);
        mu          = dev_alloc<float>(B * FFN);
        hq          = dev_alloc<float>(B * H);
        qsp_g       = dev_alloc<float>(B * QSP_RANK);
        qsp_d       = dev_alloc<float>(B * QSP_RANK);
        qsp_up      = dev_alloc<float>(B * H);
        core_logits = dev_alloc<float>(B * CORE_K);
        e_in        = dev_alloc<float>(B * H);
        hsn         = dev_alloc<float>(B * H);
        een         = dev_alloc<float>(B * H);
        sp_q        = dev_alloc<float>(B * SPINE_DIM);
        sp_k        = dev_alloc<float>(B * SPINE_DIM);
        sp_v        = dev_alloc<float>(B * SPINE_DIM);
        sp_u        = dev_alloc<float>(B * SPINE_DIM);
        p1_logits   = dev_alloc<float>((size_t) B * (size_t) n_vocab);
        cand_ids    = dev_alloc<int32_t>(B * K_CAND);
        cand_scores = dev_alloc<float>(B * K_CAND);
        h_tail      = dev_alloc<float>(B * H);
        e_cur       = dev_alloc<float>(H);
        t_en        = dev_alloc<float>(H);
        t_base_g    = dev_alloc<float>(B * TAIL_FFN);
        t_base_u    = dev_alloc<float>(B * TAIL_FFN);
        t_g         = dev_alloc<float>(TAIL_FFN);
        t_u         = dev_alloc<float>(TAIL_FFN);
        t_sw        = dev_alloc<float>(H);
        t_x         = dev_alloc<float>(H);
        out_toks    = dev_alloc<int32_t>(B);
        out_conf    = dev_alloc<float>(B);
        qsa_split_o   = dev_alloc<float>((size_t) QSA_SPLITS * B * NQ * HD);
        qsa_split_lse = dev_alloc<float>((size_t) QSA_SPLITS * B * NQ);
        topk_hist     = dev_alloc<uint32_t>((size_t) B * 2048u);
        topk_thr      = dev_alloc<uint32_t>((size_t) B);
        topk_cnt      = dev_alloc<uint32_t>((size_t) B);
        topk_surv_val = dev_alloc<float>((size_t) B * (size_t) TOPK_SURV_CAP);
        topk_surv_idx = dev_alloc<int32_t>((size_t) B * (size_t) TOPK_SURV_CAP);
        idx_q       = dev_alloc<float>(1024);
        idx_rope    = dev_alloc<float>(256);
        pool_scores = dev_alloc<float>((size_t) pool_cap);
        top_pools   = dev_alloc<int32_t>(K_SEL);
        sel_cells   = dev_alloc<int32_t>(K_SEL);
        n_sel       = dev_alloc<int32_t>(1);
        h_tmp_e.resize((size_t) H);
        void * p = nullptr;
        ck(q4g_malloc_host(&p, (size_t) K_CAND * sizeof(int32_t)), "dsp2 pin cids");
        h_cids_pin = static_cast<int32_t *>(p);
        ck(q4g_malloc_host(&p, (size_t) K_CAND * sizeof(float)), "dsp2 pin csc");
        h_csc_pin = static_cast<float *>(p);
        ck(q4g_malloc_host(&p, (size_t) B * sizeof(int32_t)), "dsp2 pin toks");
        h_toks_pin = static_cast<int32_t *>(p);
        ck(q4g_malloc_host(&p, (size_t) B * sizeof(float)), "dsp2 pin conf");
        h_conf_pin = static_cast<float *>(p);
        ck(q4g_malloc_host(&p, sizeof(dsp2_step_params)), "dsp2 pin params");
        h_params_pin = static_cast<dsp2_step_params *>(p);
        std::memset(h_params_pin, 0, sizeof(dsp2_step_params));
        d_params = dev_alloc<dsp2_step_params>(1);
    }

    void ensure_pool_cap(int32_t n_pools) {
        if (n_pools <= pool_cap) {
            return;
        }
        int32_t nc = pool_cap;
        while (nc < n_pools) nc *= 2;
        pool_scores = dev_alloc<float>((size_t) nc);
        pool_cap    = nc;
    }

    void upload_weights(const q4::dspine2_model & dm) {
        eps            = dm.cfg().rms_norm_eps;
        rope_theta     = dm.cfg().rope_theta;
        qsp_hop_layers = dm.cfg().qsp_hop_layers;

        for (int j = 0; j < N_AUX; ++j) {
            aux_norms[(size_t) j] = upload(dm.aux_norms[(size_t) j], H);
        }
        aux_down      = upload(dm.aux_down, (size_t) AUX_RANK * (size_t) (N_AUX * H));
        aux_up        = upload(dm.aux_up, (size_t) H * (size_t) AUX_RANK);
        mtp_enorm     = upload(dm.mtp_enorm, H);
        mtp_hnorm     = upload(dm.mtp_hnorm, H);
        mtp_eh_folded = upload(dm.mtp_eh_folded.data(), (size_t) H * (size_t) (2 * H));
        si_enorm      = upload(dm.si_enorm, H);
        si_hnorm      = upload(dm.si_hnorm, H);
        si_down       = upload(dm.si_down, (size_t) (6 * SLOT_RANK) * (size_t) (2 * H));
        si_up         = upload(dm.si_up, (size_t) 6 * (size_t) SLOT_RANK * (size_t) H);
        si_embed      = upload(dm.si_embed, (size_t) 6 * (size_t) H);
        ctx_proj      = upload(dm.ctx_proj, (size_t) H * (size_t) (6 * H));
        ctx_norm      = upload(dm.ctx_norm, H);
        probs_5x6     = upload(dm.probs_5x6.data(), (size_t) NL * 6u);

        for (int li = 0; li < NL; ++li) {
            const auto & src = dm.layers[(size_t) li];
            auto &       dst = layers[(size_t) li];
            dst.in_norm      = upload(src.in_norm, H);
            dst.post_norm    = upload(src.post_norm, H);
            dst.attn_base    = upload(src.attn_base, (size_t) 2 * 2 * H);
            dst.attn_proj    = upload(src.attn_proj, (size_t) CONV_PROJ * H);
            dst.mlp_base     = upload(src.mlp_base, (size_t) 2 * 2 * H);
            dst.mlp_proj     = upload(src.mlp_proj, (size_t) CONV_PROJ * H);
            dst.ctx_inject   = upload(dm.ctx_inject_folded[(size_t) li].data(), (size_t) H * H);
            dst.wq           = upload(src.wq, (size_t) (NQ * 2 * HD) * H);
            dst.wk           = upload(src.wk, (size_t) (NKV * HD) * H);
            dst.wv           = upload(src.wv, (size_t) (NKV * HD) * H);
            dst.wo           = upload(src.wo, (size_t) H * (NQ * HD));
            dst.q_norm       = upload(src.q_norm, HD);
            dst.k_norm       = upload(src.k_norm, HD);
            dst.q_scale      = upload(src.q_scale, (size_t) NQ * HD);
            dst.sink_logits  = upload(src.sink_logits, NQ);
            dst.o_adapt_down = upload(src.o_adapt_down, (size_t) 256 * H);
            dst.o_adapt_up   = upload(src.o_adapt_up, (size_t) H * 256);
            dst.mlp_gate     = upload(src.mlp_gate, (size_t) FFN * H);
            dst.mlp_up       = upload(src.mlp_up, (size_t) FFN * H);
            dst.mlp_down     = upload(src.mlp_down, (size_t) H * FFN);
            dst.gdn_mode     = src.gdn.mode;
            dst.gdn_cap_idx  = src.gdn.cap_idx;
            if (src.gdn.mode != q4::dspine2_gdn_mode::none) {
                dst.g_wq       = upload(src.gdn.wq, (size_t) GDN_KD * H);
                dst.g_wz       = upload(src.gdn.wz, (size_t) GDN_VD * H);
                dst.g_conv_q   = upload(src.gdn.conv_q, (size_t) GDN_KD * 4u);
                dst.g_norm_w   = upload(src.gdn.norm_w, GDN_HD);
                dst.g_out_proj = upload(dm.gdn_out_folded[(size_t) li].data(), (size_t) H * GDN_VD);
                if (src.gdn.mode == q4::dspine2_gdn_mode::inblock_wy) {
                    dst.g_wkv     = upload(src.gdn.wkv, (size_t) GDN_KVD * H);
                    dst.g_wa      = upload(src.gdn.wa, (size_t) GDN_HV * H);
                    dst.g_wb      = upload(src.gdn.wb, (size_t) GDN_HV * H);
                    dst.g_conv_kv = upload(src.gdn.conv_kv, (size_t) GDN_KVD * 4u);
                    dst.g_dt_bias = upload(src.gdn.dt_bias, GDN_HV);
                    dst.g_a_log   = upload(src.gdn.a_log, GDN_HV);
                }
            }
        }
        final_norm = upload(dm.final_norm, H);
        spine_q    = upload(dm.spine_q, (size_t) SPINE_DIM * H);
        spine_k    = upload(dm.spine_k, (size_t) SPINE_DIM * H);
        spine_v    = upload(dm.spine_v, (size_t) SPINE_DIM * H);
        for (int h_i = 0; h_i < 2; ++h_i) {
            const auto & hs = dm.hops[(size_t) h_i];
            auto &       hd = hops[(size_t) h_i];
            hd.read_norm   = upload(hs.read_norm, H);
            hd.read_gate   = upload(hs.read_gate, (size_t) QSP_RANK * H);
            hd.read_down   = upload(hs.read_down, (size_t) QSP_RANK * H);
            hd.read_up     = upload(dm.bridge_read_up_folded[(size_t) h_i].data(), (size_t) H * QSP_RANK);
            hd.emb_norm    = upload(hs.emb_norm, H);
            hd.state_norm  = upload(hs.state_norm, H);
            hd.write_proj  = upload(hs.write_proj, (size_t) H * SPINE_DIM);
            hd.beta        = hs.beta;
            hd.write_scale = hs.write_scale;
        }
        tail_h_norm     = upload(dm.tail_h_norm, H);
        tail_embed_norm = upload(dm.tail_embed_norm, H);
        {
            std::vector<uint16_t> gh((size_t) TAIL_FFN * H), ge((size_t) TAIL_FFN * H);
            std::vector<uint16_t> uh((size_t) TAIL_FFN * H), ue((size_t) TAIL_FFN * H);
            for (int r = 0; r < TAIL_FFN; ++r) {
                std::memcpy(gh.data() + (size_t) r * H, dm.tail_gate_proj + (size_t) r * (2 * H),     (size_t) H * 2u);
                std::memcpy(ge.data() + (size_t) r * H, dm.tail_gate_proj + (size_t) r * (2 * H) + H, (size_t) H * 2u);
                std::memcpy(uh.data() + (size_t) r * H, dm.tail_up_proj   + (size_t) r * (2 * H),     (size_t) H * 2u);
                std::memcpy(ue.data() + (size_t) r * H, dm.tail_up_proj   + (size_t) r * (2 * H) + H, (size_t) H * 2u);
            }
            tail_gate_h = upload(gh.data(), gh.size());
            tail_gate_e = upload(ge.data(), ge.size());
            tail_up_h   = upload(uh.data(), uh.size());
            tail_up_e   = upload(ue.data(), ue.size());
        }
        tail_down_proj  = upload(dm.tail_down_proj, (size_t) H * TAIL_FFN);
    }
};

// ---- Dispatch helpers ---------------------------------------------------------------------------

void launch_bf16_mm(const float * x, const uint16_t * w, int n_in, int n_out, int rows, float * y,
                    q4g_stream_t st, bool round_bf16 = true) {
    const bool aligned = ((n_in & 7) == 0) && ((((uintptr_t) w) & 15u) == 0u);
    if (rows == 1) {
        if (aligned && ((((uintptr_t) x) & 15u) == 0u)) {
            if (n_out <= 512) {
                const unsigned grid = (unsigned) ((n_out + 1) / 2);
                if (round_bf16) dsp2_bf16_mv_kernel<2, true><<<grid, 64, 0, st>>>(x, w, n_in, n_out, y);
                else            dsp2_bf16_mv_kernel<2, false><<<grid, 64, 0, st>>>(x, w, n_in, n_out, y);
            } else {
                const unsigned grid = (unsigned) ((n_out + 3) / 4);
                if (round_bf16) dsp2_bf16_mv_kernel<4, true><<<grid, 128, 0, st>>>(x, w, n_in, n_out, y);
                else            dsp2_bf16_mv_kernel<4, false><<<grid, 128, 0, st>>>(x, w, n_in, n_out, y);
            }
        } else {
            const unsigned grid = (unsigned) ((n_out + 3) / 4);
            if (round_bf16) dsp2_bf16_mm_scalar_kernel<1, 4, true><<<grid, 128, 0, st>>>(x, w, n_in, n_out, 1, y);
            else            dsp2_bf16_mm_scalar_kernel<1, 4, false><<<grid, 128, 0, st>>>(x, w, n_in, n_out, 1, y);
        }
        return;
    }
    if (rows > B) {
        throw dsp2_error("dspine2 bf16_mm: rows out of range");
    }
    if (!aligned) {
        const unsigned grid = (unsigned) ((n_out + 3) / 4);
        if (round_bf16) dsp2_bf16_mm_scalar_kernel<B, 4, true><<<grid, 128, 0, st>>>(x, w, n_in, n_out, rows, y);
        else            dsp2_bf16_mm_scalar_kernel<B, 4, false><<<grid, 128, 0, st>>>(x, w, n_in, n_out, rows, y);
        return;
    }
    const bool use_w8 = (n_out >= 4096);
    const bool use_w2 = (n_out < 1024);
    const unsigned grid = (unsigned) (use_w8 ? ((n_out + 7) / 8) : use_w2 ? ((n_out + 1) / 2) : ((n_out + 3) / 4));
    const unsigned blk  = use_w8 ? 256u : use_w2 ? 64u : 128u;
    #define DSP2_MM_CASE(MVAL, EX)                                                                   \
        if (use_w8) {                                                                                \
            if (round_bf16) dsp2_bf16_mm_kernel<MVAL, 8, true,  EX, 512><<<grid, blk, 0, st>>>(x, w, n_in, n_out, rows, y); \
            else            dsp2_bf16_mm_kernel<MVAL, 8, false, EX, 512><<<grid, blk, 0, st>>>(x, w, n_in, n_out, rows, y); \
        } else if (use_w2) {                                                                         \
            if (round_bf16) dsp2_bf16_mm_kernel<MVAL, 2, true,  EX, 512><<<grid, blk, 0, st>>>(x, w, n_in, n_out, rows, y); \
            else            dsp2_bf16_mm_kernel<MVAL, 2, false, EX, 512><<<grid, blk, 0, st>>>(x, w, n_in, n_out, rows, y); \
        } else {                                                                                     \
            if (round_bf16) dsp2_bf16_mm_kernel<MVAL, 4, true,  EX, 512><<<grid, blk, 0, st>>>(x, w, n_in, n_out, rows, y); \
            else            dsp2_bf16_mm_kernel<MVAL, 4, false, EX, 512><<<grid, blk, 0, st>>>(x, w, n_in, n_out, rows, y); \
        }
    if (rows == 7) { DSP2_MM_CASE(7, true) }
    else if (rows == 6) { DSP2_MM_CASE(6, true) }
    else if (rows == 3) { DSP2_MM_CASE(3, true) }
    else { DSP2_MM_CASE(B, false) }
    #undef DSP2_MM_CASE
}

void launch_head_mm(const float * x, const uint8_t * w, uint32_t w_type, uint64_t w_rb, float w_scale,
                    int n_in, int n_out, int rows, float * y, q4g_stream_t st) {
    if (w_type == q4::T_Q8_0) {
        constexpr int HW = 8;
        const unsigned hgrid = (unsigned) ((n_out + HW - 1) / HW);
        if (rows == B) dsp2_head_q8_0_kernel<B, HW, true><<<hgrid, HW * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
        else           dsp2_head_q8_0_kernel<B, HW, false><<<hgrid, HW * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
        return;
    }
    constexpr int WARPS = 4;
    const unsigned grid = (unsigned) ((n_out + WARPS - 1) / WARPS);
    if (w_type == q4::T_BF16) {
        dsp2_head_generic_kernel<q4::T_BF16, B, WARPS><<<grid, WARPS * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
    } else if (w_type == q4::T_F16) {
        dsp2_head_generic_kernel<q4::T_F16, B, WARPS><<<grid, WARPS * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
    } else if (w_type == q4::T_F32) {
        dsp2_head_generic_kernel<q4::T_F32, B, WARPS><<<grid, WARPS * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
    } else if (w_type == q4::T_Q6_K) {
        dsp2_head_generic_kernel<q4::T_Q6_K, B, WARPS><<<grid, WARPS * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
    } else if (w_type == q4::T_Q4_K) {
        dsp2_head_generic_kernel<q4::T_Q4_K, B, WARPS><<<grid, WARPS * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
    } else if (w_type == q4::T_Q5_K) {
        dsp2_head_generic_kernel<q4::T_Q5_K, B, WARPS><<<grid, WARPS * 32, 0, st>>>(x, w, w_rb, w_scale, n_in, n_out, rows, y);
    } else {
        throw dsp2_error("dspine2 head_mm: unsupported target head type " + std::to_string(w_type));
    }
}

void fetch_embed_row(dsp2_handle_impl & D, int32_t tok, float * dst_dev, q4g_stream_t st) {
    if (D.d_tok_embd) {
        dsp2_embed_row_kernel<<<8, 256, 0, st>>>(D.d_tok_embd, D.te_type, D.te_rb, tok, nullptr, dst_dev);
    } else if (D.h_tok_embd) {
        q4::dequantize_row(D.te_type, D.h_tok_embd + (uint64_t) tok * D.te_rb, D.h_tmp_e.data(), H);
        for (int i = 0; i < H; ++i) {
            D.h_tmp_e[(size_t) i] = q4::bf16_to_fp32(q4::fp32_to_bf16(D.h_tmp_e[(size_t) i]));
        }
        ck(Q4G(MemcpyAsync)(dst_dev, D.h_tmp_e.data(), (size_t) H * sizeof(float), Q4G(MemcpyHostToDevice), st),
           "dspine2 embed H2D");
    } else {
        throw dsp2_error("dspine2: no embedding table available");
    }
}

// Host helper for sampled mode over the 1024 candidate logits of one tail step.
int32_t sample_candidates(const int32_t * ids, const float * logits, int K, const q4::sampling_params & sp,
                          q4::rng256 & rng, int32_t * q_ids_out, float * q_probs_out, float & conf_out) {
    std::vector<int> ord((size_t) K);
    for (int i = 0; i < K; ++i) ord[(size_t) i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? ids[a] < ids[b] : logits[a] > logits[b];
    });
    int keep = K;
    if (sp.top_k > 0 && sp.top_k < keep) {
        keep = sp.top_k;
    }
    const float mx0 = logits[ord[0]];
    std::vector<double> p0((size_t) keep);
    double s0 = 0.0;
    for (int i = 0; i < keep; ++i) {
        p0[(size_t) i] = std::exp((double) (logits[ord[(size_t) i]] - mx0));
        s0 += p0[(size_t) i];
    }
    for (int i = 0; i < keep; ++i) p0[(size_t) i] /= s0;
    if (sp.top_p < 1.0f) {
        if (sp.top_p <= 0.0f) {
            keep = 1;
        } else {
            double acc = 0.0;
            for (int i = 0; i < keep; ++i) {
                acc += p0[(size_t) i];
                if (acc >= (double) sp.top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
    }
    if (sp.min_p > 0.0f) {
        const double floor_p = (double) sp.min_p * p0[0];
        int nk = 1;
        for (int i = 1; i < keep; ++i) {
            if (p0[(size_t) i] >= floor_p) nk = i + 1;
            else break;
        }
        keep = nk;
    }
    const double inv_t = 1.0 / (double) sp.temperature;
    std::vector<double> pt((size_t) keep);
    double st = 0.0;
    for (int i = 0; i < keep; ++i) {
        pt[(size_t) i] = std::exp((double) (logits[ord[(size_t) i]] - mx0) * inv_t);
        st += pt[(size_t) i];
    }
    for (int i = 0; i < keep; ++i) pt[(size_t) i] /= st;
    const double u = rng.uniform();
    double acc = 0.0;
    int pick = keep - 1;
    for (int i = 0; i < keep; ++i) {
        acc += pt[(size_t) i];
        if (u < acc) {
            pick = i;
            break;
        }
    }
    conf_out = (float) pt[(size_t) pick];
    for (int i = 0; i < K; ++i) {
        q_ids_out[i]   = ids[ord[(size_t) i]];
        q_probs_out[i] = i < keep ? (float) pt[(size_t) i] : 0.0f;
    }
    return ids[ord[(size_t) pick]];
}

// ---- Entry points -------------------------------------------------------------------------------

q4::dspine2_gpu_handle * dsp2_load(const q4::dspine2_model & dm, const q4::model & target, int device,
                                   uint64_t free_vram, std::string & err) {
    err.clear();
    int prev = -1;
    try {
        ck(Q4G(GetDevice)(&prev), "GetDevice");
        ck(Q4G(SetDevice)(device), "SetDevice");

        auto h = std::make_unique<dsp2_handle_impl>();
        h->dev     = device;
        h->n_vocab = (int32_t) target.hp().n_vocab;
        ck(Q4G(StreamCreateWithFlags)(&h->own_stream, Q4G(StreamNonBlocking)), "dspine2 stream");

        h->upload_weights(dm);

        const q4::gguf_tensor * te = target.w().tok_embd;
        const q4::gguf_tensor * lm = target.w().output ? target.w().output : te;
        if (!te || !lm || !te->data || !lm->data) {
            throw dsp2_error("target model missing mapped tok_embd or output tensor");
        }
        const uint64_t te_rb = q4::row_bytes(te->type, H);
        const uint64_t lm_rb = q4::row_bytes(lm->type, H);
        h->te_type    = te->type;
        h->te_rb      = te_rb;
        h->h_tok_embd = te->data;

        std::vector<uint16_t> emb_c((size_t) CORE_K * (size_t) H);
        std::vector<uint16_t> lm_c((size_t) CORE_K * (size_t) H);
        std::vector<float>    row_f((size_t) H);
        for (int i = 0; i < CORE_K; ++i) {
            const int32_t id = dm.core_ids()[(size_t) i];
            q4::dequantize_row(te->type, te->data + (uint64_t) id * te_rb, row_f.data(), H);
            for (int d = 0; d < H; ++d) emb_c[(size_t) i * H + d] = q4::fp32_to_bf16(row_f[(size_t) d]);
            q4::dequantize_row(lm->type, lm->data + (uint64_t) id * lm_rb, row_f.data(), H);
            for (int d = 0; d < H; ++d) lm_c[(size_t) i * H + d] = q4::fp32_to_bf16(row_f[(size_t) d]);
        }
        h->emb_core = h->upload(emb_c.data(), emb_c.size());
        h->lm_core  = h->upload(lm_c.data(), lm_c.size());
        h->alloc_workspace();

        // Upload tok_embd raw bytes onto GPU when VRAM allows >= 1 GiB headroom.
        const uint64_t te_bytes = te_rb * (uint64_t) h->n_vocab;
        if (free_vram == 0 || (h->bytes + te_bytes + (1024ull << 20)) <= free_vram) {
            try {
                uint8_t * d_te = h->dev_alloc<uint8_t>(te_bytes);
                ck(Q4G(Memcpy)(d_te, te->data, te_bytes, Q4G(MemcpyHostToDevice)), "dspine2 tok_embd upload");
                h->d_tok_embd = d_te;
            } catch (...) {
                // Tight VRAM: keep host fallback.
                (void) Q4G(GetLastError)();
                h->d_tok_embd = nullptr;
            }
        }
        if (prev >= 0 && prev != device) (void) Q4G(SetDevice)(prev);
        return h.release();
    } catch (const std::exception & e) {
        err = std::string("dspine2 load: ") + e.what();
        if (prev >= 0 && prev != device) (void) Q4G(SetDevice)(prev);
        return nullptr;
    }
}

q4::dspine2_gpu_handle * dsp2_load_raw(const q4::dspine2_model & dm, const uint16_t * emb_core,
                                       const uint16_t * lm_core, const uint16_t * tok_embd_bf16,
                                       int32_t n_vocab, int device, std::string & err) {
    err.clear();
    int prev = -1;
    try {
        ck(Q4G(GetDevice)(&prev), "GetDevice");
        ck(Q4G(SetDevice)(device), "SetDevice");

        auto h = std::make_unique<dsp2_handle_impl>();
        h->dev     = device;
        h->n_vocab = n_vocab;
        ck(Q4G(StreamCreateWithFlags)(&h->own_stream, Q4G(StreamNonBlocking)), "dspine2 stream");
        h->upload_weights(dm);
        h->emb_core = h->upload(emb_core, (size_t) CORE_K * (size_t) H);
        h->lm_core  = h->upload(lm_core, (size_t) CORE_K * (size_t) H);
        h->te_type  = q4::T_BF16;
        h->te_rb    = (uint64_t) H * 2u;
        if (tok_embd_bf16) {
            h->d_tok_embd = reinterpret_cast<const uint8_t *>(
                h->upload(tok_embd_bf16, (size_t) n_vocab * (size_t) H));
        }
        h->alloc_workspace();
        if (prev >= 0 && prev != device) (void) Q4G(SetDevice)(prev);
        return h.release();
    } catch (const std::exception & e) {
        err = std::string("dspine2 load_raw: ") + e.what();
        if (prev >= 0 && prev != device) (void) Q4G(SetDevice)(prev);
        return nullptr;
    }
}

bool dsp2_propose(q4::dspine2_gpu_handle * handle, const q4::dspine2_run_ctx & ctx,
                  q4::dspine2_run_out & out, std::string & err) {
    err.clear();
    out.tokens.clear();
    out.conf.clear();
    out.q_ids.clear();
    out.q_probs.clear();
    out.q_k = 0;

    if (!handle) {
        err = "dspine2 propose: null handle";
        return false;
    }
    auto & D = *static_cast<dsp2_handle_impl *>(handle);
    const int n_prop = std::max(1, std::min(B, ctx.n_prop));
    const bool valid = ctx.valid;
    const int V = ctx.n_vocab > 0 ? ctx.n_vocab : D.n_vocab;
    const bool sampled = ctx.smp != nullptr && ctx.smp->temperature > 0.0f && ctx.rng != nullptr;

    int prev = -1;
    try {
        ck(Q4G(GetDevice)(&prev), "GetDevice");
        ck(Q4G(SetDevice)(D.dev), "SetDevice");
        q4g_stream_t st = ctx.stream ? static_cast<q4g_stream_t>(ctx.stream) : D.own_stream;

        // Pre-compute dynamic parameters & ensure pool_scores buffer BEFORE any graph capture.
        const auto & kvd0 = ctx.qsa_kv[0];
        const bool use_sel = valid && kvd0.pages && ctx.anc_pos > K_SEL && kvd0.kp > 0 && kvd0.idx_q_w && ctx.qsa_query;
        const bool has_pre = valid && kvd0.pages && kvd0.page_tab && ctx.anc_pos > 0;
        const int32_t tail_start = use_sel ? std::max(0, ctx.anc_pos - W_LOC) : 0;
        const int32_t n_pools    = use_sel ? (tail_start / kvd0.kp) : 0;
        const int32_t n_top      = use_sel ? std::min(n_pools, (K_SEL - W_LOC) / kvd0.kp) : 0;
        int32_t pool_grid_cap = 0;
        if (use_sel) {
            D.ensure_pool_cap(n_pools);
            pool_grid_cap = 256;
            while (pool_grid_cap < n_pools) pool_grid_cap *= 2;
        }
        D.h_params_pin->anchor     = ctx.anchor;
        D.h_params_pin->anc_pos    = ctx.anc_pos;
        D.h_params_pin->seq        = ctx.seq;
        D.h_params_pin->n_pools    = n_pools;
        D.h_params_pin->n_top      = n_top;
        D.h_params_pin->tail_start = tail_start;
        D.h_params_pin->bv[0]      = ctx.gdn_bnd_valid ? ctx.gdn_bnd_valid[0] : 0;
        D.h_params_pin->bv[1]      = ctx.gdn_bnd_valid ? ctx.gdn_bnd_valid[1] : 0;
        D.h_params_pin->bv[2]      = ctx.gdn_bnd_valid ? ctx.gdn_bnd_valid[2] : 0;
        D.h_params_pin->valid      = valid ? 1u : 0u;
        ck(Q4G(MemcpyAsync)(D.d_params, D.h_params_pin, sizeof(dsp2_step_params),
                            Q4G(MemcpyHostToDevice), st), "dspine2 params H2D");
        if (use_sel && ctx.idx_rope && ctx.idx_n_rot > 0) {
            ck(Q4G(MemcpyAsync)(D.idx_rope, ctx.idx_rope, (size_t) ctx.idx_n_rot * sizeof(float),
                                Q4G(MemcpyHostToDevice), st), "dspine2 idx_rope");
        }
        const int K = std::min(K_CAND, V);

        auto enqueue_body = [&]() {
            // 1. Entry fusion
            if (D.d_tok_embd) {
                dsp2_embed_row_kernel<<<8, 256, 0, st>>>(
                    D.d_tok_embd, D.te_type, D.te_rb, 0, &D.d_params->anchor, D.raw_e);
            } else {
                fetch_embed_row(D, ctx.anchor, D.raw_e, st);
            }
            dsp2_aux_norm_kernel<<<N_AUX, 256, 0, st>>>(
                ctx.aux_prev, D.aux_norms[0], D.aux_norms[1], D.aux_norms[2], D.aux_norms[3], D.aux_norms[4],
                D.eps, valid, D.aux_cat);
            launch_bf16_mm(D.aux_cat, D.aux_down, N_AUX * H, AUX_RANK, 1, D.aux_lat, st);
            dsp2_silu_kernel<<<(AUX_RANK + 255) / 256, 256, 0, st>>>(D.aux_lat, AUX_RANK);
            launch_bf16_mm(D.aux_lat, D.aux_up, AUX_RANK, H, 1, D.aux_delta, st);
            if (ctx.h_prev && valid) {
                dsp2_add_rbf16_kernel<<<H / 256, 256, 0, st>>>(ctx.h_prev, D.aux_delta, H, D.h_fused);
            } else {
                dsp2_add_rbf16_kernel<<<H / 256, 256, 0, st>>>(D.aux_delta, D.aux_delta, H, D.h_fused);
            }
            dsp2_entry_cats_kernel<<<1, 256, 0, st>>>(
                D.raw_e, D.h_fused, D.mtp_enorm, D.mtp_hnorm, D.si_enorm, D.si_hnorm,
                ctx.aux_prev, ctx.h_prev, D.eps, valid, D.mtp_cat, D.si_cat, D.taps6, D.anc_rms);
            launch_bf16_mm(D.mtp_cat, D.mtp_eh_folded, 2 * H, H, 1, D.mtp_delta, st);
            launch_bf16_mm(D.si_cat, D.si_down, 2 * H, 6 * SLOT_RANK, 1, D.si_lat, st);
            dsp2_silu_kernel<<<(6 * SLOT_RANK + 255) / 256, 256, 0, st>>>(D.si_lat, 6 * SLOT_RANK);
            launch_bf16_mm(D.taps6, D.ctx_proj, 6 * H, H, 1, D.base_ctx, st);
            dsp2_ctx_mix_kernel<<<dim3(H / 256, NL), 256, 0, st>>>(D.base_ctx, D.taps6, D.probs_5x6, D.raw_ctx);
            dsp2_rmsnorm_kernel<<<NL, 256, 0, st>>>(D.raw_ctx, D.ctx_norm, NL, H, D.eps, false, D.ctx_n);
            for (int l = 0; l < NL; ++l) {
                launch_bf16_mm(D.ctx_n + l * H, D.layers[(size_t) l].ctx_inject, H, H, 1, D.ctx_delta + l * H, st);
            }
            dsp2_slot_init_kernel<<<dim3(H / 256, n_prop), 256, 0, st>>>(
                D.raw_e, D.mtp_delta, D.si_lat, D.si_up, D.si_embed, D.anc_rms,
                valid ? D.ctx_delta : nullptr, n_prop, valid, D.h);
            dsp2_rmsnorm_kernel<<<n_prop, 256, 0, st>>>(D.h, D.layers[0].in_norm, n_prop, H, D.eps, false, D.hn);

            // 2. Five transformer layers
            for (int li = 0; li < NL; ++li) {
                const auto & L = D.layers[(size_t) li];
                ck(Q4G(MemcpyAsync)(D.hsn, D.h, (size_t) n_prop * (size_t) H * sizeof(float),
                                    Q4G(MemcpyDeviceToDevice), st), "dspine2 res save");

                launch_bf16_mm(D.hn, L.attn_proj, H, CONV_PROJ, n_prop, D.ak, st);
                dsp2_dflash_conv2_kernel<<<dim3(H / 256, n_prop), 256, 0, st>>>(
                    D.hn, D.ak, 0, L.attn_base, n_prop, D.hn_conv);

                // QSA reader
                launch_bf16_mm(D.hn_conv, L.wq, H, NQ * 2 * HD, n_prop, D.qg, st);
                launch_bf16_mm(D.hn_conv, L.wk, H, NKV * HD, n_prop, D.k_raw, st);
                launch_bf16_mm(D.hn_conv, L.wv, H, NKV * HD, n_prop, D.v_blk, st);
                dsp2_qk_prep_kernel<<<dim3(NQ, n_prop), 256, 0, st>>>(
                    D.qg, 2 * HD, NQ, n_prop, L.q_norm, L.q_scale, D.d_params, D.rope_theta, D.eps, D.q, D.gate);
                dsp2_qk_prep_kernel<<<dim3(NKV, n_prop), 256, 0, st>>>(
                    D.k_raw, HD, NKV, n_prop, L.k_norm, nullptr, D.d_params, D.rope_theta, D.eps, D.k_blk, nullptr);

                const auto & kvd = ctx.qsa_kv[(size_t) li];
                q4a_kv kv{};
                kv.pages      = static_cast<uint8_t *>(kvd.pages);
                kv.page_bytes = kvd.page_bytes;
                kv.page_cells = kvd.page_cells;
                kv.page_tab   = kvd.page_tab;
                kv.max_pages  = kvd.max_pages;
                kv.k_off      = kvd.k_off;
                kv.v_off      = kvd.v_off;
                kv.kp_off     = kvd.kp_off;
                kv.kv_type    = kvd.kv_type;
                kv.nkv        = kvd.nkv;
                kv.hd         = kvd.hd;

                if (use_sel) {
                    const int32_t ni = kvd.ih * kvd.idim;
                    dsp2_idx_q_mm_kernel<4><<<(ni + 3) / 4, 128, 0, st>>>(
                        ctx.qsa_query + (size_t) li * H, static_cast<const uint8_t *>(kvd.idx_q_w),
                        kvd.idx_q_type, kvd.idx_q_rb, kvd.idx_q_scale, H, ni, D.idx_q);
                    dsp2_idx_q_prep_kernel<<<kvd.ih, 128, 0, st>>>(
                        D.idx_q, kvd.ih, kvd.idim, kvd.idx_q_norm, D.idx_rope, ctx.idx_n_rot, kvd.eps);
                    const float wgt = 1.0f / sqrtf((float) kvd.idim);
                    if (kv.kv_type == q4a_kv_q8_0 && kvd.idim == 128) {
                        dsp2_score_pools_q8_kernel<<<(unsigned) ((pool_grid_cap + 3) / 4), 128, 0, st>>>(
                            D.idx_q, kv, D.d_params, kvd.kp, kvd.ih, kvd.idim, wgt, D.pool_scores);
                    } else {
                        dsp2_score_pools_kernel<<<(unsigned) pool_grid_cap, 32, 0, st>>>(
                            D.idx_q, kv, D.d_params, kvd.kp, kvd.ih, kvd.idim, wgt, D.pool_scores);
                    }
                    ck(Q4G(MemsetAsync)(D.topk_hist, 0, 2048u * sizeof(uint32_t), st), "dsp2 zero sel hist");
                    ck(Q4G(MemsetAsync)(D.topk_cnt,  0, sizeof(uint32_t), st), "dsp2 zero sel cnt");
                    dsp2_topk_hist0_kernel<<<dim3(16, 1), 256, 0, st>>>(
                        D.pool_scores, 0, &D.d_params->n_pools, D.topk_hist);
                    dsp2_topk_thr0_kernel<<<1, 32, 0, st>>>(
                        D.topk_hist, 0, &D.d_params->n_top, D.topk_thr);
                    dsp2_topk_collect_kernel<<<dim3(16, 1), 256, 0, st>>>(
                        D.pool_scores, 0, &D.d_params->n_pools, D.topk_thr, D.topk_cnt,
                        D.topk_surv_val, D.topk_surv_idx);
                    dsp2_topk_finish_kernel<<<1, 512, 0, st>>>(
                        D.pool_scores, 0, 0, &D.d_params->n_pools, &D.d_params->n_top, D.topk_cnt,
                        D.topk_surv_val, D.topk_surv_idx, D.top_pools);
                    dsp2_build_sel_cells_kernel<<<8, 256, 0, st>>>(
                        D.top_pools, D.d_params, kvd.kp, D.sel_cells, D.n_sel);
                }
                const int n_splits = has_pre ? QSA_SPLITS : 1;
                if (has_pre) {
                    dsp2_qsa_pre_split_kernel<<<dim3(NKV, n_prop, n_splits), 256, 0, st>>>(
                        D.q, kv, D.d_params,
                        use_sel ? D.sel_cells : nullptr, use_sel ? D.n_sel : nullptr,
                        n_splits, D.qsa_split_o, D.qsa_split_lse);
                }
                dsp2_qsa_merge_kernel<<<dim3(NQ, n_prop), 256, 0, st>>>(
                    D.q, D.gate, D.k_blk, D.v_blk, L.sink_logits,
                    D.qsa_split_o, D.qsa_split_lse, n_splits, n_prop, has_pre, D.ao_heads);
                launch_bf16_mm(D.ao_heads, L.wo, NQ * HD, H, n_prop, D.ao, st);
                launch_bf16_mm(D.ao, L.o_adapt_down, H, 256, n_prop, D.oad_lat, st);
                dsp2_silu_kernel<<<(n_prop * 256 + 255) / 256, 256, 0, st>>>(D.oad_lat, n_prop * 256);
                launch_bf16_mm(D.oad_lat, L.o_adapt_up, 256, H, n_prop, D.oad_up, st);
                dsp2_add_rbf16_kernel<<<(n_prop * H + 255) / 256, 256, 0, st>>>(D.ao, D.oad_up, n_prop * H, D.ao);

                // GDN reader (layers 2, 3, 4)
                if (L.gdn_mode != q4::dspine2_gdn_mode::none) {
                    const int ci = L.gdn_cap_idx;
                    const float * S_ptr = valid ? ctx.gdn_state[(size_t) ci] : nullptr;
                    const float * bnd_x = ctx.gdn_bnd_x ? (ctx.gdn_bnd_x + (size_t) ci * 3 * H) : nullptr;
                    launch_bf16_mm(D.hn_conv, L.g_wq, H, GDN_KD, n_prop, D.g_q, st);
                    launch_bf16_mm(D.hn_conv, L.g_wz, H, GDN_VD, n_prop, D.g_z, st);
                    if (bnd_x) {
                        launch_bf16_mm(bnd_x, L.g_wq, H, GDN_KD, 3, D.g_qbnd, st);
                    } else {
                        ck(Q4G(MemsetAsync)(D.g_qbnd, 0, 3 * GDN_KD * sizeof(float), st), "dspine2 zero g_qbnd");
                    }
                    dsp2_gdn_conv4_kernel<<<dim3(GDN_KD / 256, n_prop), 256, 0, st>>>(
                        D.g_q, D.g_qbnd, L.g_conv_q, n_prop, GDN_KD, D.d_params, D.g_qc);
                    if (L.gdn_mode == q4::dspine2_gdn_mode::readonly) {
                        dsp2_gdn_readonly_kernel<<<dim3(GDN_HV, n_prop), 128, 0, st>>>(
                            D.g_qc, S_ptr, n_prop, valid, D.g_o);
                    } else {
                        launch_bf16_mm(D.hn_conv, L.g_wkv, H, GDN_KVD, n_prop, D.g_kv, st);
                        launch_bf16_mm(D.hn_conv, L.g_wa, H, GDN_HV, n_prop, D.g_a, st);
                        launch_bf16_mm(D.hn_conv, L.g_wb, H, GDN_HV, n_prop, D.g_b, st);
                        if (bnd_x) {
                            launch_bf16_mm(bnd_x, L.g_wkv, H, GDN_KVD, 3, D.g_kvbnd, st);
                        } else {
                            ck(Q4G(MemsetAsync)(D.g_kvbnd, 0, 3 * GDN_KVD * sizeof(float), st), "dspine2 zero g_kvbnd");
                        }
                        dsp2_gdn_conv4_kernel<<<dim3(GDN_KVD / 256, n_prop), 256, 0, st>>>(
                            D.g_kv, D.g_kvbnd, L.g_conv_kv, n_prop, GDN_KVD, D.d_params, D.g_kvc);
                        dsp2_gdn_wy_kernel<<<GDN_HV, 128, 0, st>>>(
                            D.g_qc, D.g_kvc, D.g_a, D.g_b, L.g_dt_bias, L.g_a_log, S_ptr, n_prop, valid, D.g_o);
                    }
                    dsp2_gdn_norm_gate_kernel<<<dim3(GDN_HV, n_prop), 128, 0, st>>>(
                        D.g_o, D.g_z, L.g_norm_w, n_prop, D.eps, D.g_og);
                    launch_bf16_mm(D.g_og, L.g_out_proj, GDN_VD, H, n_prop, D.g_out, st);
                    dsp2_add_rbf16_kernel<<<(n_prop * H + 255) / 256, 256, 0, st>>>(D.ao, D.g_out, n_prop * H, D.ao);
                }

                dsp2_dflash_conv2_kernel<<<dim3(H / 256, n_prop), 256, 0, st>>>(
                    D.ao, D.ak, 2 * CONV_G, L.attn_base + 2 * H, n_prop, D.hn_conv);
                dsp2_add_rbf16_kernel<<<(n_prop * H + 255) / 256, 256, 0, st>>>(D.hsn, D.hn_conv, n_prop * H, D.h);

                // Pre-MLP QSP bridge (layers 3 & 4)
                if (n_prop > 1) {
                    for (int hop = 0; hop < 2; ++hop) {
                        if (D.qsp_hop_layers[(size_t) hop] != li) continue;
                        const auto & hv = D.hops[(size_t) hop];
                        const int m1 = n_prop - 1;
                        dsp2_rmsnorm_kernel<<<m1, 256, 0, st>>>(D.h, hv.read_norm, m1, H, D.eps, false, D.hq);
                        launch_bf16_mm(D.hq, hv.read_gate, H, QSP_RANK, m1, D.qsp_g, st);
                        launch_bf16_mm(D.hq, hv.read_down, H, QSP_RANK, m1, D.qsp_d, st);
                        dsp2_swiglu_kernel<<<(m1 * QSP_RANK + 255) / 256, 256, 0, st>>>(
                            D.qsp_g, D.qsp_d, m1 * QSP_RANK, D.qsp_g);
                        launch_bf16_mm(D.qsp_g, hv.read_up, QSP_RANK, H, m1, D.qsp_up, st);
                        dsp2_add_rbf16_kernel<<<(m1 * H + 255) / 256, 256, 0, st>>>(D.hq, D.qsp_up, m1 * H, D.hq);

                        launch_bf16_mm(D.hq, D.lm_core, H, CORE_K, m1, D.core_logits, st, true);
                        dsp2_qsp_topm_emb_kernel<<<n_prop, 256, 0, st>>>(
                            D.core_logits, D.emb_core, D.raw_e, m1, hv.beta, D.e_in);

                        dsp2_rmsnorm_kernel<<<n_prop, 256, 0, st>>>(D.h, hv.state_norm, n_prop, H, D.eps, false, D.hsn);
                        dsp2_rmsnorm_kernel<<<n_prop, 256, 0, st>>>(D.e_in, hv.emb_norm, n_prop, H, D.eps, false, D.een);
                        launch_bf16_mm(D.hsn, D.spine_q, H, SPINE_DIM, n_prop, D.sp_q, st);
                        launch_bf16_mm(D.een, D.spine_k, H, SPINE_DIM, n_prop, D.sp_k, st);
                        launch_bf16_mm(D.een, D.spine_v, H, SPINE_DIM, n_prop, D.sp_v, st);
                        dsp2_spine_alibi_kernel<<<dim3(SPINE_H, n_prop), SPINE_HD, 0, st>>>(
                            D.sp_q, D.sp_k, D.sp_v, n_prop, D.sp_u);
                        launch_bf16_mm(D.sp_u, hv.write_proj, SPINE_DIM, H, n_prop, D.ao, st);
                        dsp2_qsp_write_kernel<<<n_prop, 256, 0, st>>>(D.h, D.ao, n_prop, hv.write_scale);
                    }
                }

                // MLP
                ck(Q4G(MemcpyAsync)(D.hsn, D.h, (size_t) n_prop * (size_t) H * sizeof(float),
                                    Q4G(MemcpyDeviceToDevice), st), "dspine2 mlp res save");
                dsp2_rmsnorm_kernel<<<n_prop, 256, 0, st>>>(D.h, L.post_norm, n_prop, H, D.eps, false, D.hn);
                launch_bf16_mm(D.hn, L.mlp_proj, H, CONV_PROJ, n_prop, D.ak, st);
                dsp2_dflash_conv2_kernel<<<dim3(H / 256, n_prop), 256, 0, st>>>(
                    D.hn, D.ak, 0, L.mlp_base, n_prop, D.hn_conv);
                launch_bf16_mm(D.hn_conv, L.mlp_gate, H, FFN, n_prop, D.mg, st);
                launch_bf16_mm(D.hn_conv, L.mlp_up, H, FFN, n_prop, D.mu, st);
                dsp2_swiglu_kernel<<<(n_prop * FFN + 255) / 256, 256, 0, st>>>(D.mg, D.mu, n_prop * FFN, D.mg);
                launch_bf16_mm(D.mg, L.mlp_down, FFN, H, n_prop, D.ao, st);
                dsp2_dflash_conv2_kernel<<<dim3(H / 256, n_prop), 256, 0, st>>>(
                    D.ao, D.ak, 2 * CONV_G, L.mlp_base + 2 * H, n_prop, D.hn_conv);
                dsp2_add_rbf16_kernel<<<(n_prop * H + 255) / 256, 256, 0, st>>>(D.hsn, D.hn_conv, n_prop * H, D.h);

                if (li == NL - 1) {
                    dsp2_rmsnorm_kernel<<<n_prop, 256, 0, st>>>(D.h, D.final_norm, n_prop, H, D.eps, false, D.hn);
                } else {
                    if (valid) {
                        dsp2_add_bcast_kernel<<<(n_prop * H + 255) / 256, 256, 0, st>>>(
                            D.h, D.ctx_delta + (li + 1) * H, n_prop, H);
                    }
                    dsp2_rmsnorm_kernel<<<n_prop, 256, 0, st>>>(
                        D.h, D.layers[(size_t) (li + 1)].in_norm, n_prop, H, D.eps, false, D.hn);
                }
            }

            // 3. Fused Readout: Pass-1 target lm_head + 2-stage Top-1024 + Pre-split Tail Walk
            launch_head_mm(D.hn, ctx.head_data, ctx.head_type, ctx.head_rb, ctx.head_scale, H, V, n_prop, D.p1_logits, st);
            if (V > 8192) {
                ck(Q4G(MemsetAsync)(D.topk_hist, 0, (size_t) n_prop * 2048u * sizeof(uint32_t), st), "dsp2 zero hist");
                ck(Q4G(MemsetAsync)(D.topk_cnt,  0, (size_t) n_prop * sizeof(uint32_t), st), "dsp2 zero cnt");
                dsp2_topk_hist0_kernel<<<dim3(TOPK_GRID, n_prop), 256, 0, st>>>(D.p1_logits, V, nullptr, D.topk_hist);
                dsp2_topk_thr0_kernel<<<n_prop, 32, 0, st>>>(D.topk_hist, K, nullptr, D.topk_thr);
                dsp2_topk_collect_kernel<<<dim3(TOPK_GRID, n_prop), 256, 0, st>>>(
                    D.p1_logits, V, nullptr, D.topk_thr, D.topk_cnt, D.topk_surv_val, D.topk_surv_idx);
                dsp2_topk_finish_kernel<<<n_prop, 512, 0, st>>>(
                    D.p1_logits, V, K, nullptr, nullptr, D.topk_cnt, D.topk_surv_val, D.topk_surv_idx, D.cand_ids);
            } else {
                dsp2_radix_topk_kernel<512><<<n_prop, 512, 0, st>>>(D.p1_logits, V, K, D.cand_ids);
            }
            dsp2_rmsnorm_kernel<<<n_prop, 256, 0, st>>>(D.hn, D.tail_h_norm, n_prop, H, D.eps, false, D.h_tail);

            // Precompute h_tail projections ONCE across all n_prop rows (exact FP32 sums!).
            launch_bf16_mm(D.h_tail, D.tail_gate_h, H, TAIL_FFN, n_prop, D.t_base_g, st, false);
            launch_bf16_mm(D.h_tail, D.tail_up_h,   H, TAIL_FFN, n_prop, D.t_base_u, st, false);

            if (!sampled) {
                for (int s = 0; s < n_prop; ++s) {
                    if (s == 0) {
                        ck(Q4G(MemcpyAsync)(D.e_cur, D.raw_e, (size_t) H * sizeof(float),
                                            Q4G(MemcpyDeviceToDevice), st), "dspine2 e_cur0");
                    } else if (D.d_tok_embd) {
                        dsp2_embed_row_kernel<<<8, 256, 0, st>>>(
                            D.d_tok_embd, D.te_type, D.te_rb, 0, D.out_toks + (s - 1), D.e_cur);
                    } else {
                        int32_t prev_tok = 0;
                        ck(Q4G(MemcpyAsync)(&prev_tok, D.out_toks + (s - 1), sizeof(int32_t),
                                            Q4G(MemcpyDeviceToHost), st), "dspine2 prev_tok");
                        ck(Q4G(StreamSynchronize)(st), "dspine2 prev_tok sync");
                        fetch_embed_row(D, prev_tok, D.e_cur, st);
                    }
                    dsp2_rmsnorm_kernel<<<1, 256, 0, st>>>(D.e_cur, D.tail_embed_norm, 1, H, D.eps, false, D.t_en);
                    launch_bf16_mm(D.t_en, D.tail_gate_e, H, TAIL_FFN, 1, D.t_g, st, false);
                    launch_bf16_mm(D.t_en, D.tail_up_e,   H, TAIL_FFN, 1, D.t_u, st, false);
                    dsp2_tail_swiglu_add_kernel<<<TAIL_FFN / 256, 256, 0, st>>>(
                        D.t_base_g + (size_t) s * TAIL_FFN, D.t_g,
                        D.t_base_u + (size_t) s * TAIL_FFN, D.t_u,
                        TAIL_FFN, D.t_g);
                    launch_bf16_mm(D.t_g, D.tail_down_proj, TAIL_FFN, H, 1, D.t_sw, st);
                    dsp2_add_rbf16_kernel<<<H / 256, 256, 0, st>>>(D.hn + s * H, D.t_sw, H, D.t_x);
                    dsp2_cand_dot_kernel<8><<<(K + 7) / 8, 256, 0, st>>>(
                        D.t_x, D.cand_ids + s * K, K, ctx.head_data, ctx.head_type, ctx.head_rb, ctx.head_scale,
                        D.cand_scores);
                    dsp2_tail_argmax_kernel<<<1, 256, 0, st>>>(
                        D.cand_scores, D.cand_ids + s * K, K, s, D.out_toks, D.out_conf);
                }
            }
        };

        out.tokens.resize((size_t) n_prop);
        out.conf.resize((size_t) n_prop);
        if (sampled) {
            enqueue_body();
            out.q_ids.resize((size_t) n_prop * (size_t) K);
            out.q_probs.resize((size_t) n_prop * (size_t) K);
            out.q_k = K;
            int32_t cur = ctx.anchor;
            for (int s = 0; s < n_prop; ++s) {
                fetch_embed_row(D, cur, D.e_cur, st);
                dsp2_rmsnorm_kernel<<<1, 256, 0, st>>>(D.e_cur, D.tail_embed_norm, 1, H, D.eps, false, D.t_en);
                launch_bf16_mm(D.t_en, D.tail_gate_e, H, TAIL_FFN, 1, D.t_g, st, false);
                launch_bf16_mm(D.t_en, D.tail_up_e,   H, TAIL_FFN, 1, D.t_u, st, false);
                dsp2_tail_swiglu_add_kernel<<<TAIL_FFN / 256, 256, 0, st>>>(
                    D.t_base_g + (size_t) s * TAIL_FFN, D.t_g,
                    D.t_base_u + (size_t) s * TAIL_FFN, D.t_u,
                    TAIL_FFN, D.t_g);
                launch_bf16_mm(D.t_g, D.tail_down_proj, TAIL_FFN, H, 1, D.t_sw, st);
                dsp2_add_rbf16_kernel<<<H / 256, 256, 0, st>>>(D.hn + s * H, D.t_sw, H, D.t_x);
                dsp2_cand_dot_kernel<8><<<(K + 7) / 8, 256, 0, st>>>(
                    D.t_x, D.cand_ids + s * K, K, ctx.head_data, ctx.head_type, ctx.head_rb, ctx.head_scale,
                    D.cand_scores);
                ck(Q4G(MemcpyAsync)(D.h_cids_pin, D.cand_ids + s * K, (size_t) K * sizeof(int32_t),
                                    Q4G(MemcpyDeviceToHost), st), "dspine2 cids D2H");
                ck(Q4G(MemcpyAsync)(D.h_csc_pin, D.cand_scores, (size_t) K * sizeof(float),
                                    Q4G(MemcpyDeviceToHost), st), "dspine2 csc D2H");
                ck(Q4G(StreamSynchronize)(st), "dspine2 tail sync");
                float cf = 1.0f;
                cur = sample_candidates(D.h_cids_pin, D.h_csc_pin, K, *ctx.smp, *ctx.rng,
                                        out.q_ids.data() + (size_t) s * (size_t) K,
                                        out.q_probs.data() + (size_t) s * (size_t) K, cf);
                out.tokens[(size_t) s] = cur;
                out.conf[(size_t) s]   = cf;
            }
        } else {
#if defined(Q4_GPU_CUDA)
            const bool use_graph = (D.d_tok_embd != nullptr);
            if (use_graph) {
                dsp2_handle_impl::graph_key gk{};
                gk.seq           = ctx.seq;
                gk.n_prop        = n_prop;
                gk.pool_grid_cap = pool_grid_cap;
                gk.V             = V;
                gk.kv_type       = kvd0.kv_type;
                gk.use_sel       = use_sel ? 1u : 0u;
                gk.has_pre       = has_pre ? 1u : 0u;
                gk.valid         = valid ? 1u : 0u;
                gk.pages         = kvd0.pages;
                gk.page_tab      = kvd0.page_tab;
                gk.head          = ctx.head_data;
                gk.h_prev        = ctx.h_prev;
                gk.aux_prev      = ctx.aux_prev;
                gk.qsa_query     = ctx.qsa_query;
                gk.gdn_bnd_x     = ctx.gdn_bnd_x;
                gk.gdn_s0        = ctx.gdn_state[0];
                gk.gdn_s1        = ctx.gdn_state[1];
                gk.pool_scores   = D.pool_scores;

                int hit = -1;
                for (int i = 0; i < (int) D.graphs.size(); ++i) {
                    if (D.graphs[(size_t) i].exec && D.graphs[(size_t) i].key == gk) {
                        hit = i;
                        break;
                    }
                }
                if (hit < 0) {
                    int ev_i = 0;
                    for (int i = 1; i < (int) D.graphs.size(); ++i) {
                        if (!D.graphs[(size_t) i].exec ||
                            (D.graphs[(size_t) ev_i].exec && D.graphs[(size_t) i].used < D.graphs[(size_t) ev_i].used)) {
                            ev_i = i;
                        }
                    }
                    auto & ge = D.graphs[(size_t) ev_i];
                    if (ge.exec)  { (void) cudaGraphExecDestroy(ge.exec); ge.exec = nullptr; }
                    if (ge.graph) { (void) cudaGraphDestroy(ge.graph); ge.graph = nullptr; }
                    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "dsp2 graph begin");
                    enqueue_body();
                    ck(cudaStreamEndCapture(st, &ge.graph), "dsp2 graph end");
                    ck(q4g_graph_instantiate(&ge.exec, ge.graph), "dsp2 graph instantiate");
                    ge.key = gk;
                    hit = ev_i;
                }
                D.graphs[(size_t) hit].used = ++D.graph_clock;
                ck(cudaGraphLaunch(D.graphs[(size_t) hit].exec, st), "dsp2 graph launch");
            } else {
                enqueue_body();
            }
#else
            enqueue_body();
#endif
            ck(Q4G(MemcpyAsync)(D.h_toks_pin, D.out_toks, (size_t) n_prop * sizeof(int32_t),
                                Q4G(MemcpyDeviceToHost), st), "dspine2 tokens D2H");
            ck(Q4G(MemcpyAsync)(D.h_conf_pin, D.out_conf, (size_t) n_prop * sizeof(float),
                                Q4G(MemcpyDeviceToHost), st), "dspine2 conf D2H");
            ck(Q4G(StreamSynchronize)(st), "dspine2 done sync");
            std::memcpy(out.tokens.data(), D.h_toks_pin, (size_t) n_prop * sizeof(int32_t));
            std::memcpy(out.conf.data(),   D.h_conf_pin, (size_t) n_prop * sizeof(float));
        }
        if (prev >= 0 && prev != D.dev) (void) Q4G(SetDevice)(prev);
        return true;
    } catch (const std::exception & e) {
        err = std::string("dspine2 propose: ") + e.what();
        (void) Q4G(GetLastError)();
        if (prev >= 0 && prev != D.dev) (void) Q4G(SetDevice)(prev);
        return false;
    }
}

const q4::dspine2_gpu_ops g_dsp2_ops = {
    &dsp2_load,
    &dsp2_load_raw,
    &dsp2_propose,
};

#endif  // Q4_GPU_CUDA || Q4_GPU_HIP

}  // namespace

namespace q4 {

void register_dspine2_gpu() {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    set_dspine2_gpu(&g_dsp2_ops);
#endif
}

}  // namespace q4
