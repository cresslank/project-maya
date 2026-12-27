// src/ds4/ds4_dspine2.cu - DeepSeek-V4.1-Flash-1214 DSpine2 CUDA/HIP kernels.
#include "ds4_dspine2.cuh"
#include "../spec/dice_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && (__CUDA_ARCH__ >= 890)
#include <cuda_fp8.h>
#endif

namespace maya::ds4::dsp2 {
namespace {

__host__ __device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
#if defined(__CUDA_ARCH__)
    uint32_t u = __float_as_uint(x);
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
#endif
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

__host__ __device__ __forceinline__ float round_bf16_f32(float x) {
    return bf16_bits_to_f32(f32_to_bf16_bits(x));
}

__host__ __device__ __forceinline__ float e4m3_to_f32(uint8_t c) {
#if defined(__CUDA_ARCH__) && !defined(MAYA_USE_HIP) && (__CUDA_ARCH__ >= 890)
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
    return (c == 0x7Fu || c == 0xFFu) ? 0.0f : __half2float(__half(hr));
#else
    const uint32_t s = c >> 7;
    const uint32_t e = (c >> 3) & 15u;
    const uint32_t m = c & 7u;
    float v = 0.0f;
    if (e == 15u && m == 7u) {
        v = 0.0f;
    } else if (e == 0u) {
        v = (float) m * (1.0f / 512.0f);
    } else {
        // Branchless exponent: 2^(e - 7) = IEEE F32 exponent (e + 120) << 23.
        const uint32_t eb = ((uint32_t) (e + 120u)) << 23;
        float sc;
#if defined(__CUDA_ARCH__)
        sc = __uint_as_float(eb);
#else
        std::memcpy(&sc, &eb, 4);
#endif
        v = (1.0f + (float) m * 0.125f) * sc;
    }
    return s ? -v : v;
#endif
}

__host__ __device__ __forceinline__ size_t kv_fp8_row_bytes(int hd) {
    return ((size_t) hd + (size_t) (hd / 32) + 15u) / 16u * 16u;
}

__host__ __device__ __forceinline__ size_t kv_fp4_row_bytes(int hd) {
    return ((size_t) (hd / 2) + (size_t) (hd / 16) + 15u) / 16u * 16u;
}

__host__ __device__ __forceinline__ uint8_t f32_to_e4m3_bits(float x) {
#if defined(__CUDA_ARCH__) && !defined(MAYA_USE_HIP) && (__CUDA_ARCH__ >= 890)
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#else
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float a = fabsf(x);
    if (a > 448.0f) a = 448.0f;
    if (!(a > 0.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        // Subnormal: step is 2^-9
        int m = (int) nearbyintf(a * 512.0f);
        if (m < 0) m = 0;
        if (m > 7) return (uint8_t) (sign | 0x08u);
        return (uint8_t) (sign | (uint8_t) m);
    }
    int e = 0;
    float mant = frexpf(a, &e);   // a = mant * 2^e, mant in [0.5, 1)
    mant *= 2.0f;
    e -= 1;
    int m = (int) nearbyintf((mant - 1.0f) * 8.0f);
    if (m >= 8) {
        m = 0;
        e += 1;
    }
    int eb = e + 7;
    if (eb > 15 || (eb == 15 && m >= 7)) {
        return (uint8_t) (sign | 0x7Eu);   // max finite 448.0
    }
    if (eb <= 0) return sign;
    return (uint8_t) (sign | ((uint8_t) eb << 3) | (uint8_t) m);
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    return b == 0 ? 0.0f : __uint_as_float((uint32_t) b << 23);
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t code) {
    // Low 3 bits: 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3: sign.
    const uint32_t m = code & 7u;
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[m];
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nwarps = kThreads / 32;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nwarps) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

template <int kThreads>
__device__ __forceinline__ float block_max(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nwarps = kThreads / 32;
    v = warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nwarps) ? smem[lane] : -INFINITY;
        x = warp_max(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint32_t float_desc_key(float x) {
    if (isnan(x)) return 0xFFFFFFFFu;
    const uint32_t u = __float_as_uint(x);
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ~asc;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-fmaxf(fminf(x, 88.0f), -88.0f)));
}

__device__ __forceinline__ float sig_f32(float x) {
    return 1.0f / (1.0f + expf(-fmaxf(fminf(x, 88.0f), -88.0f)));
}

// ================================================================== FP8 / BF16 quantization & gather kernels
__global__ void quant_rows_fp8_kernel(const float* __restrict__ src, int rows, int dim,
                                      uint8_t* __restrict__ dst_q, float* __restrict__ dst_s) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = src + (size_t) r * dim;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) mx = fmaxf(mx, fabsf(row[i]));
    mx = block_max<256>(mx, smem);
    const float sc = fmaxf(mx, 1e-12f) * (1.0f / 448.0f);
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) dst_s[r] = sc;
    uint8_t* out = dst_q + (size_t) r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = f32_to_e4m3_bits(row[i] * inv);
}

__global__ void quant_rows_bf16_to_fp8_kernel(const uint16_t* __restrict__ src, int rows, int dim,
                                              uint8_t* __restrict__ dst_q, float* __restrict__ dst_s) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* row = src + (size_t) r * dim;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) mx = fmaxf(mx, fabsf(bf16_bits_to_f32(row[i])));
    mx = block_max<256>(mx, smem);
    const float sc = fmaxf(mx, 1e-12f) * (1.0f / 448.0f);
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) dst_s[r] = sc;
    uint8_t* out = dst_q + (size_t) r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = f32_to_e4m3_bits(bf16_bits_to_f32(row[i]) * inv);
}

__global__ void gather_rows_fp8_kernel(const uint8_t* __restrict__ src_q, const float* __restrict__ src_s,
                                       const int32_t* __restrict__ ids, int n_ids, int dim,
                                       uint8_t* __restrict__ dst_q, float* __restrict__ dst_s) {
    const int r = blockIdx.x;
    if (r >= n_ids) return;
    const int id = ids[r];
    if (threadIdx.x == 0) dst_s[r] = src_s[id];
    const uint8_t* in = src_q + (size_t) id * dim;
    uint8_t* out = dst_q + (size_t) r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = in[i];
}

__global__ void gather_rows_bf16_kernel(const uint16_t* __restrict__ src, const int32_t* __restrict__ ids,
                                        int n_ids, int dim, uint16_t* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= n_ids) return;
    const uint16_t* in = src + (size_t) ids[r] * dim;
    uint16_t* out = dst + (size_t) r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = in[i];
}

// ================================================================== aux_hidden_fusion
__global__ void aux_fusion_prep_kernel(const float* __restrict__ h_l40, const float* __restrict__ aux_taps,
                                       const float* const* __restrict__ aux_norms, const float* __restrict__ l40_norm,
                                       int n_rows, int n_aux, int dim, float eps,
                                       float* __restrict__ aux_cat, float* __restrict__ aux_l40n) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    const int seg = blockIdx.y;   // 0..n_aux-1: aux taps; n_aux: h_l40
    if (r >= n_rows || seg > n_aux) return;
    const float* src = (seg < n_aux) ? (aux_taps + ((size_t) r * n_aux + seg) * dim) : (h_l40 + (size_t) r * dim);
    const float* w = (seg < n_aux) ? aux_norms[seg] : l40_norm;
    float* dst = (seg < n_aux) ? (aux_cat + ((size_t) r * n_aux + seg) * dim) : (aux_l40n + (size_t) r * dim);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = src[i];
        ss += v * v;
    }
    ss = block_sum<256>(ss, smem);
    const float inv = rsqrtf(ss / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = round_bf16_f32(src[i] * inv * w[i]);
}

__global__ void aux_fusion_act_kernel(const float* __restrict__ aux_lat, const float* __restrict__ aux_g,
                                      const float* __restrict__ gate_bias, int n_rows, int rank,
                                      float* __restrict__ out_act) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rows * rank;
    if (idx >= total) return;
    const int c = idx % rank;
    const float a = silu_f32(aux_lat[idx]);
    const float g = sig_f32(aux_g[idx] + gate_bias[c]);
    out_act[idx] = round_bf16_f32(a * g);
}

__global__ void aux_fusion_finish_kernel(const float* __restrict__ h_l40, const float* __restrict__ up_out,
                                         int n_total, uint16_t* __restrict__ fused_bf16) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) return;
    fused_bf16[idx] = f32_to_bf16_bits(h_l40[idx] + up_out[idx]);
}

// ================================================================== Hybrid Own-SWA-128 residual commit
__global__ void swa_prep_kernel(const uint16_t* __restrict__ fused_bf16, const float* __restrict__ in_norm,
                                int n_rows, int dim, float eps, float* __restrict__ out_f32) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const uint16_t* src = fused_bf16 + (size_t) r * dim;
    float* dst = out_f32 + (size_t) r * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = bf16_bits_to_f32(src[i]);
        ss += v * v;
    }
    ss = block_sum<256>(ss, smem);
    const float inv = rsqrtf(ss / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        dst[i] = round_bf16_f32(bf16_bits_to_f32(src[i]) * inv * in_norm[i]);
}

__global__ void swa_commit_stage_kernel(const float* __restrict__ proj_k, const float* __restrict__ kv_norm,
                                        const float* __restrict__ swa_gate,
                                        const uint8_t* __restrict__ target_win_fp8,
                                        int64_t p0, int n_rows, int win, int hd, int rd, float eps,
                                        const float* __restrict__ freqs_comp, uint16_t* __restrict__ dst_ring_bf16) {
    __shared__ float smem[32];
    __shared__ float kbuf[512];   // HD <= 512
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int64_t p = p0 + r;
    const int slot = (int) (p % (int64_t) win);
    const float* src = proj_k + (size_t) r * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = src[i];
        ss += v * v;
    }
    ss = block_sum<256>(ss, smem);
    const float inv = rsqrtf(ss / (float) hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x)
        kbuf[i] = src[i] * inv * kv_norm[i] * swa_gate[i];
    __syncthreads();

    const int n_nope = hd - rd;
    const int n_rot_pairs = rd >> 1;
    const uint8_t* trow = target_win_fp8 + (size_t) slot * kv_fp8_row_bytes(hd);
    const uint8_t* tsc = trow + hd;
    uint16_t* dst = dst_ring_bf16 + (size_t) slot * hd;

    for (int i = threadIdx.x; i < n_nope; i += blockDim.x) {
        const float kv_t = e4m3_to_f32(trow[i]) * ue8m0_to_f32(tsc[i >> 5]);
        dst[i] = f32_to_bf16_bits(kv_t + kbuf[i]);
    }
    for (int j = threadIdx.x; j < n_rot_pairs; j += blockDim.x) {
        const int i0 = n_nope + 2 * j;
        const int i1 = i0 + 1;
        const float a = kbuf[i0];
        const float b = kbuf[i1];
        const float th = (float) p * freqs_comp[j];
        const float c = cosf(th);
        const float s = sinf(th);
        const float r0 = a * c - b * s;
        const float r1 = a * s + b * c;
        const float t0 = e4m3_to_f32(trow[i0]) * ue8m0_to_f32(tsc[i0 >> 5]);
        const float t1 = e4m3_to_f32(trow[i1]) * ue8m0_to_f32(tsc[i1 >> 5]);
        dst[i0] = f32_to_bf16_bits(t0 + r0);
        dst[i1] = f32_to_bf16_bits(t1 + r1);
    }
}

// ================================================================== L32/L36 capture & union
__global__ void capture_topk_pad_kernel(const int32_t* __restrict__ src_topk, int src_stride, int n_rows,
                                        const int* __restrict__ n_valid, int dst_k, int32_t* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int nv = n_valid[r];
    const int32_t* in = src_topk + (size_t) r * src_stride;
    int32_t* out = dst + (size_t) r * dst_k;
    for (int i = threadIdx.x; i < dst_k; i += blockDim.x) out[i] = (i < nv) ? in[i] : -1;
}

__global__ void capture_topk_pad_one_kernel(const int32_t* __restrict__ src_topk, int n_valid, int dst_k,
                                            int32_t* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dst_k) return;
    dst[i] = (i < n_valid) ? src_topk[i] : -1;
}

// Single-block open-addressing hash set union (exact order-preserving l36 + novel l32 up to out_k, pad -1)
__global__ void union_l32_l36_kernel(const int32_t* __restrict__ l36, const int32_t* __restrict__ l32,
                                     int n_rows, int base_k, int out_k, int32_t* __restrict__ dst) {
    constexpr int kHashCap = 2048;   // power of 2 >= 4 * 512
    constexpr int kHashMask = kHashCap - 1;
    __shared__ int32_t ht[kHashCap];
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int32_t* a = l36 + (size_t) r * base_k;
    const int32_t* b = l32 + (size_t) r * base_k;
    int32_t* out = dst + (size_t) r * out_k;

    for (int i = threadIdx.x; i < kHashCap; i += blockDim.x) ht[i] = -1;
    __syncthreads();

    const int copy_k = (out_k < base_k) ? out_k : base_k;
    for (int i = threadIdx.x; i < copy_k; i += blockDim.x) {
        const int32_t v = a[i];
        out[i] = v;
        if (v >= 0) {
            uint32_t h = ((uint32_t) v * 2654435761u) & (uint32_t) kHashMask;
            for (int probe = 0; probe < kHashCap; ++probe) {
                const int32_t prev = atomicCAS(&ht[h], -1, v);
                if (prev == -1 || prev == v) break;
                h = (h + 1u) & (uint32_t) kHashMask;
            }
        }
    }
    __syncthreads();

    if (out_k <= base_k) return;
    // Sequential scan on thread 0 guarantees exact order preservation (512 probes into L1 smem takes < 2 us).
    if (threadIdx.x == 0) {
        int w = base_k;
        for (int i = 0; i < base_k && w < out_k; ++i) {
            const int32_t v = b[i];
            if (v < 0) continue;
            uint32_t h = ((uint32_t) v * 2654435761u) & (uint32_t) kHashMask;
            bool found = false;
            for (int probe = 0; probe < kHashCap; ++probe) {
                const int32_t cur = ht[h];
                if (cur == -1) break;
                if (cur == v) {
                    found = true;
                    break;
                }
                h = (h + 1u) & (uint32_t) kHashMask;
            }
            if (!found) {
                ht[h] = v;
                out[w++] = v;
            }
        }
        while (w < out_k) out[w++] = -1;
    }
}

// ================================================================== Global-768 kKvFp4 -> BF16 pre-dequant
__global__ void dequant_global_kv_kernel(const uint8_t* __restrict__ ckv_fp4,
                                         const int32_t* __restrict__ sparse_slots,
                                         const int64_t* __restrict__ anchor_pos,
                                         int bs, int sparse_topk, int hd, uint16_t* __restrict__ dst_bf16) {
    const int b = blockIdx.y;
    const int k = blockIdx.x;
    if (b >= bs || k >= sparse_topk) return;
    const size_t row_bytes = kv_fp4_row_bytes(hd);
    const int32_t slot = sparse_slots[(size_t) b * sparse_topk + k];
    const bool vis = (anchor_pos[b] > 0) && (slot >= 0);
    uint16_t* out = dst_bf16 + ((size_t) b * sparse_topk + k) * hd;
    if (!vis) {
        for (int i = threadIdx.x; i < hd; i += blockDim.x) out[i] = 0;
        return;
    }
    const uint8_t* row = ckv_fp4 + (size_t) slot * row_bytes;
    const uint8_t* sb = row + (hd >> 1);
    const int n_bytes = hd >> 1;
    for (int i = threadIdx.x; i < n_bytes; i += blockDim.x) {
        const uint8_t pk = row[i];
        const int d0 = i << 1;
        const float sc = e4m3_to_f32(sb[d0 >> 4]);
        out[d0] = f32_to_bf16_bits(e2m1_to_f32(pk & 0xFu) * sc);
        out[d0 + 1] = f32_to_bf16_bits(e2m1_to_f32(pk >> 4) * sc);
    }
}

// ================================================================== Slot-0 entry fusion
__global__ void slot0_prep_kernel(const uint16_t* __restrict__ embed_dev, const int32_t* __restrict__ anchor_ids,
                                  const int64_t* __restrict__ anchor_pos,
                                  const uint16_t* const* __restrict__ prev_h_ptrs,
                                  const uint16_t* __restrict__ prev_h_flat, int bs, int dim,
                                  const float* __restrict__ mtp_enorm, const float* __restrict__ mtp_hnorm,
                                  const float* __restrict__ ctx_enorm, const float* __restrict__ ctx_hnorm,
                                  float eps, uint16_t* __restrict__ slot0_raw_out,
                                  float* __restrict__ eh_mtp, float* __restrict__ eh_ctx) {
    __shared__ float smem[32];
    const int b = blockIdx.x;
    if (b >= bs) return;
    const int anc = (anchor_ids != nullptr) ? anchor_ids[b] : b;
    const float valid = (anchor_pos[b] > 0) ? 1.0f : 0.0f;
    const uint16_t* erow = embed_dev + (size_t) anc * dim;
    const uint16_t* hrow = (prev_h_ptrs != nullptr) ? prev_h_ptrs[b] : (prev_h_flat + (size_t) b * dim);

    float ss_e = 0.0f, ss_h = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const uint16_t eb = erow[i];
        slot0_raw_out[(size_t) b * dim + i] = eb;
        const float ev = bf16_bits_to_f32(eb);
        const float hv = bf16_bits_to_f32(hrow[i]);
        ss_e += ev * ev;
        ss_h += hv * hv;
    }
    ss_e = block_sum<256>(ss_e, smem);
    ss_h = block_sum<256>(ss_h, smem);
    const float inv_e = rsqrtf(ss_e / (float) dim + eps);
    const float inv_h = rsqrtf(ss_h / (float) dim + eps);

    float* om = eh_mtp + (size_t) b * (2 * dim);
    float* oc = eh_ctx + (size_t) b * (2 * dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float ev = bf16_bits_to_f32(erow[i]);
        const float hv = bf16_bits_to_f32(hrow[i]);
        om[i] = round_bf16_f32(ev * inv_e * mtp_enorm[i]);
        om[dim + i] = round_bf16_f32(hv * inv_h * mtp_hnorm[i]);
        oc[i] = round_bf16_f32(ev * inv_e * ctx_enorm[i]);
        oc[dim + i] = round_bf16_f32(hv * inv_h * ctx_hnorm[i] * valid);
    }
}

__global__ void silu_f32_bf16_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = round_bf16_f32(silu_f32(x[i]));
}

__global__ void slot0_assemble_expand_kernel(const uint16_t* __restrict__ slot0_raw,
                                             const uint16_t* __restrict__ mask_row_dev,
                                             const float* __restrict__ mtp_delta,
                                             const float* __restrict__ mtp_gate,
                                             const uint16_t* __restrict__ slot_embed,
                                             const float* __restrict__ ctx_delta,
                                             const int64_t* __restrict__ anchor_pos,
                                             int bs, int B_run, int max_ctx_slots, int dim, int hc,
                                             float* __restrict__ out_h, float* __restrict__ out_pre) {
    __shared__ float smem[32];
    const int b = blockIdx.x;
    if (b >= bs) return;
    const float valid = (anchor_pos[b] > 0) ? 1.0f : 0.0f;
    const uint16_t* r0 = slot0_raw + (size_t) b * dim;
    const float* md = mtp_delta + (size_t) b * dim;

    // 1. Compute fused slot-0 + fused_rms and raw_rms
    float ss_fused = 0.0f, ss_raw = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float rv = bf16_bits_to_f32(r0[i]);
        const float s0 = round_bf16_f32(rv + md[i] * mtp_gate[i] * valid);
        ss_raw += rv * rv;
        ss_fused += s0 * s0;
        const size_t base = ((size_t) b * B_run) * hc * dim + i;
        for (int s = 0; s < hc; ++s) out_h[base + (size_t) s * dim] = s0;
    }
    ss_fused = block_sum<256>(ss_fused, smem);
    ss_raw = block_sum<256>(ss_raw, smem);
    const float fused_rms = sqrtf(fmaxf(ss_fused / (float) dim, 1e-6f));
    const float raw_rms = sqrtf(fmaxf(ss_raw / (float) dim, 1e-6f));

    // 2. Proposal slots 1..B_run-1: mask + fused_rms * slot_embed[:, sl-1] + raw_rms * ctx_delta
    for (int sl = 1; sl < B_run; ++sl) {
        const float* cd = ctx_delta + ((size_t) b * max_ctx_slots + (sl - 1)) * dim;
        const size_t rbase = ((size_t) b * B_run + sl) * hc * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float mv = bf16_bits_to_f32(mask_row_dev[i]);
            const float se = bf16_bits_to_f32(slot_embed[(size_t) i * max_ctx_slots + (sl - 1)]);
            const float v1 = round_bf16_f32(mv + fused_rms * se);
            const float v2 = round_bf16_f32(v1 + raw_rms * cd[i]);
            for (int s = 0; s < hc; ++s) out_h[rbase + (size_t) s * dim + i] = v2;
        }
    }
    if (threadIdx.x == 0) {
        for (int sl = 0; sl < B_run; ++sl) {
            float* pr = out_pre + ((size_t) b * B_run + sl) * 8;
            for (int s = 0; s < hc; ++s) pr[s] = 1.0f / (float) hc;
            for (int s = hc; s < 8; ++s) pr[s] = 0.0f;
        }
    }
}

// ================================================================== 3-Part Shared-KV Flash-MQA (Split-K)
// Warp-per-head, 4 heads per 128-thread block: zero __syncthreads() in KV loop, L1 shares KV across 4 heads.
__global__ void shared_kv_mqa_split_kernel(const float* __restrict__ q,
                                           const uint16_t* const* __restrict__ swa_ring_ptrs,
                                           const uint16_t* __restrict__ glob_kv_bf16,
                                           const int32_t* __restrict__ sparse_slots,
                                           const uint16_t* __restrict__ draft_kv_bf16, int draft_kv_stride,
                                           const int64_t* __restrict__ anchor_pos,
                                           int bs, int B_run, int win, int sparse_topk, int heads, int hd,
                                           float scale, int split_k,
                                           float* __restrict__ part_o, float* __restrict__ part_m,
                                           float* __restrict__ part_l) {
    // blockIdx.x = r (0..bs*B_run-1), blockIdx.y = h_blk (0..ceil(heads/4)-1), blockIdx.z = sp (0..split_k-1)
    constexpr int kHeadsPerBlk = 4;
    constexpr int kMaxDPer = 16;   // 32 lanes * 16 = 512 (hd <= 512)
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x;
    const int h = blockIdx.y * kHeadsPerBlk + wid;
    const int sp = blockIdx.z;
    if (r >= bs * B_run || h >= heads) return;

    const int b = r / B_run;
    const int slot_q = r - b * B_run;
    const int64_t anc = anchor_pos[b];
    const int total_k = win + sparse_topk + B_run;
    const int k_per = (total_k + split_k - 1) / split_k;
    const int k0 = sp * k_per;
    const int k1 = (k0 + k_per < total_k) ? (k0 + k_per) : total_k;

    const int n_p = (hd + 31) >> 5;
    float q_reg[kMaxDPer];
    float acc[kMaxDPer];
    const float* q_ptr = q + ((size_t) r * heads + h) * hd;
    for (int p = 0; p < kMaxDPer; ++p) {
        const int d = lane + p * 32;
        q_reg[p] = (d < hd) ? q_ptr[d] : 0.0f;
        acc[p] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    const uint16_t* swa_ring = swa_ring_ptrs[b];
    const uint16_t* gkv = glob_kv_bf16 + (size_t) b * sparse_topk * hd;
    const int32_t* sp_slots = sparse_slots + (size_t) b * sparse_topk;
    const uint16_t* dkv = draft_kv_bf16 + (size_t) b * draft_kv_stride * hd;

    for (int k = k0; k < k1; ++k) {
        const uint16_t* krow = nullptr;
        if (k < win) {
            const int64_t kp = anc - (int64_t) win + (int64_t) k;
            if (kp < 0) continue;
            const int rs = (int) (kp % (int64_t) win);
            krow = swa_ring + (size_t) rs * hd;
        } else if (k < win + sparse_topk) {
            const int gk = k - win;
            if (anc <= 0 || sp_slots[gk] < 0) continue;
            krow = gkv + (size_t) gk * hd;
        } else {
            const int j = k - win - sparse_topk;
            if (j > slot_q) continue;   // strictly causal draft block attention
            krow = dkv + (size_t) j * hd;
        }

        float dot = 0.0f;
        float kv[kMaxDPer];
        for (int p = 0; p < n_p; ++p) {
            const int d = lane + p * 32;
            const float val = (d < hd) ? bf16_bits_to_f32(krow[d]) : 0.0f;
            kv[p] = val;
            dot += q_reg[p] * val;
        }
        dot = warp_sum(dot) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float beta = expf(dot - m_new);
        l = l * alpha + beta;
        for (int p = 0; p < n_p; ++p) acc[p] = acc[p] * alpha + beta * kv[p];
        m = m_new;
    }

    const size_t base_ml = ((size_t) r * heads + h) * split_k + sp;
    if (lane == 0) {
        part_m[base_ml] = m;
        part_l[base_ml] = l;
    }
    float* po = part_o + base_ml * hd;
    for (int p = 0; p < n_p; ++p) {
        const int d = lane + p * 32;
        if (d < hd) po[d] = acc[p];
    }
}

__global__ void shared_kv_mqa_reduce_kernel(const float* __restrict__ part_o, const float* __restrict__ part_m,
                                            const float* __restrict__ part_l, const float* __restrict__ sinks,
                                            int n_rows, int heads, int hd, int split_k, float* __restrict__ out_o) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    if (r >= n_rows || h >= heads) return;
    const size_t base_ml = ((size_t) r * heads + h) * split_k;
    float m = sinks[h];
    for (int sp = 0; sp < split_k; ++sp) m = fmaxf(m, part_m[base_ml + sp]);
    float l = expf(sinks[h] - m);
    for (int sp = 0; sp < split_k; ++sp) {
        const float mp = part_m[base_ml + sp];
        if (mp > -INFINITY) l += part_l[base_ml + sp] * expf(mp - m);
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* dst = out_o + ((size_t) r * heads + h) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < split_k; ++sp) {
            const float mp = part_m[base_ml + sp];
            if (mp > -INFINITY) acc += part_o[(base_ml + sp) * hd + d] * expf(mp - m);
        }
        dst[d] = acc * inv_l;
    }
}

// ================================================================== Spine kernels
__global__ void hc_collapse_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                                   int n_rows, int hc, int dim, float* __restrict__ out) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* hr = h + (size_t) r * hc * dim;
    const float* pr = pre + (size_t) r * 8;
    float* dst = out + (size_t) r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) acc += pr[s] * hr[(size_t) s * dim + i];
        dst[i] = acc;
    }
}

__global__ void rmsnorm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                   int n_rows, int dim, float eps, float* __restrict__ out) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* src = x + (size_t) r * dim;
    float* dst = out + (size_t) r * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = src[i];
        ss += v * v;
    }
    ss = block_sum<256>(ss, smem);
    const float inv = rsqrtf(ss / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = round_bf16_f32(src[i] * inv * w[i]);
}

__global__ void rmsnorm_bf16_to_f32_kernel(const uint16_t* __restrict__ x, const float* __restrict__ w,
                                           int n_rows, int dim, float eps, float* __restrict__ out) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const uint16_t* src = x + (size_t) r * dim;
    float* dst = out + (size_t) r * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = bf16_bits_to_f32(src[i]);
        ss += v * v;
    }
    ss = block_sum<256>(ss, smem);
    const float inv = rsqrtf(ss / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        dst[i] = round_bf16_f32(bf16_bits_to_f32(src[i]) * inv * w[i]);
}

__global__ void swiglu_bf16_kernel(const float* __restrict__ gate, const float* __restrict__ down,
                                   int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = round_bf16_f32(silu_f32(gate[i]) * down[i]);
}

__global__ void residual_scale_bf16_kernel(const float* __restrict__ base, const float* __restrict__ add,
                                           float scale, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = round_bf16_f32(base[i] + scale * add[i]);
}

__global__ void select_sender_rows_kernel(const float* __restrict__ src, int bs, int B_run, int dim,
                                          float* __restrict__ dst) {
    const int b = blockIdx.y;
    const int s = blockIdx.x;
    if (b >= bs || s >= B_run - 1) return;
    const float* in = src + ((size_t) b * B_run + s) * dim;
    float* out = dst + ((size_t) b * (B_run - 1) + s) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = in[i];
}

// Fast vectorized Rowwise-FP8 GEMV: [n_rows, dim] @ [n_out, dim]^T -> [n_rows, n_out].
// Each block processes 1 output vocab row per warp (8 warps / block), sharing activations across n_rows <= 32.
template <bool kBf16X>
__global__ void fp8_gemv_rows_kernel(const void* __restrict__ x_ptr, const uint8_t* __restrict__ w_q,
                                     const float* __restrict__ w_s, int n_rows, int n_out, int dim,
                                     float* __restrict__ out) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * 8 + wid;
    if (v >= n_out) return;
    const uint8_t* wrow = w_q + (size_t) v * dim;
    const float ws = w_s[v];
    // Handle up to 32 rows in 4 passes of 8 rows to keep register pressure low.
    for (int r0 = 0; r0 < n_rows; r0 += 8) {
        const int rn = (n_rows - r0 < 8) ? (n_rows - r0) : 8;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int d16 = dim >> 4;
        const uint4* w16 = reinterpret_cast<const uint4*>(wrow);
        for (int i = lane; i < d16; i += 32) {
            const uint4 pk4 = w16[i];
            const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
            float wf[16];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t pk = words[w];
                wf[w * 4 + 0] = e4m3_to_f32((uint8_t) (pk & 0xFFu));
                wf[w * 4 + 1] = e4m3_to_f32((uint8_t) ((pk >> 8) & 0xFFu));
                wf[w * 4 + 2] = e4m3_to_f32((uint8_t) ((pk >> 16) & 0xFFu));
                wf[w * 4 + 3] = e4m3_to_f32((uint8_t) ((pk >> 24) & 0xFFu));
            }
            for (int r = 0; r < rn; ++r) {
                float s_acc = acc[r];
                if constexpr (kBf16X) {
                    const uint4* xr4 = reinterpret_cast<const uint4*>(
                        static_cast<const uint16_t*>(x_ptr) + (size_t) (r0 + r) * dim) + (i << 1);
                    const uint4 a = xr4[0];
                    const uint4 b = xr4[1];
                    s_acc += bf16_bits_to_f32((uint16_t) (a.x & 0xFFFFu)) * wf[0]
                           + bf16_bits_to_f32((uint16_t) (a.x >> 16)) * wf[1]
                           + bf16_bits_to_f32((uint16_t) (a.y & 0xFFFFu)) * wf[2]
                           + bf16_bits_to_f32((uint16_t) (a.y >> 16)) * wf[3]
                           + bf16_bits_to_f32((uint16_t) (a.z & 0xFFFFu)) * wf[4]
                           + bf16_bits_to_f32((uint16_t) (a.z >> 16)) * wf[5]
                           + bf16_bits_to_f32((uint16_t) (a.w & 0xFFFFu)) * wf[6]
                           + bf16_bits_to_f32((uint16_t) (a.w >> 16)) * wf[7]
                           + bf16_bits_to_f32((uint16_t) (b.x & 0xFFFFu)) * wf[8]
                           + bf16_bits_to_f32((uint16_t) (b.x >> 16)) * wf[9]
                           + bf16_bits_to_f32((uint16_t) (b.y & 0xFFFFu)) * wf[10]
                           + bf16_bits_to_f32((uint16_t) (b.y >> 16)) * wf[11]
                           + bf16_bits_to_f32((uint16_t) (b.z & 0xFFFFu)) * wf[12]
                           + bf16_bits_to_f32((uint16_t) (b.z >> 16)) * wf[13]
                           + bf16_bits_to_f32((uint16_t) (b.w & 0xFFFFu)) * wf[14]
                           + bf16_bits_to_f32((uint16_t) (b.w >> 16)) * wf[15];
                } else {
                    const float4* xr4 = reinterpret_cast<const float4*>(
                        static_cast<const float*>(x_ptr) + (size_t) (r0 + r) * dim) + (i << 2);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float4 xf = xr4[w];
                        s_acc += xf.x * wf[w * 4 + 0] + xf.y * wf[w * 4 + 1]
                               + xf.z * wf[w * 4 + 2] + xf.w * wf[w * 4 + 3];
                    }
                }
                acc[r] = s_acc;
            }
        }
        // Tail elements if dim % 16 != 0
        for (int c = (d16 << 4) + lane; c < dim; c += 32) {
            const float wv = e4m3_to_f32(wrow[c]);
            for (int r = 0; r < rn; ++r) {
                const float xv = kBf16X
                    ? bf16_bits_to_f32(static_cast<const uint16_t*>(x_ptr)[(size_t) (r0 + r) * dim + c])
                    : static_cast<const float*>(x_ptr)[(size_t) (r0 + r) * dim + c];
                acc[r] += xv * wv;
            }
        }
        for (int r = 0; r < rn; ++r) {
            const float sum = warp_sum(acc[r]);
            if (lane == 0) out[(size_t) (r0 + r) * n_out + v] = sum * ws;
        }
    }
}

// Small Top-K (K <= 64, e.g., Spine Top-16) with exact smaller-index tie breaking.
__global__ void topk_small_kernel(const float* __restrict__ logits, int n_rows, int V, int K,
                                  float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
    constexpr int kMaxW = 8;   // 256 threads = 8 warps
    __shared__ float sv[kMaxW];
    __shared__ int32_t si[kMaxW];
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* row = logits + (size_t) r * V;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float prev_v = INFINITY;
    int32_t prev_id = -1;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
        for (int i = tid; i < V; i += blockDim.x) {
            const float v = row[i];
            if (k > 0 && (v > prev_v || (v == prev_v && i <= prev_id))) continue;
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[wid] = bv;
            si[wid] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = 0x7FFFFFFF;
            for (int w = 0; w < kMaxW; ++w) {
                if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) {
                    gv = sv[w];
                    gi = si[w];
                }
            }
            out_vals[(size_t) r * K + k] = gv;
            out_ids[(size_t) r * K + k] = gi;
            sv[0] = gv;
            si[0] = gi;
        }
        __syncthreads();
        prev_v = sv[0];
        prev_id = si[0];
    }
}

__global__ void spine_soft_embed_kernel(const uint16_t* __restrict__ embed_dev,
                                        const int32_t* __restrict__ anchor_ids,
                                        const float* __restrict__ top_vals,
                                        const int32_t* __restrict__ top_idx,
                                        const uint16_t* __restrict__ emb_core,
                                        float raw_inv_temp, int bs, int B_run, int dim, int top_m,
                                        float* __restrict__ e_in_out) {
    const int b = blockIdx.y;
    const int slot = blockIdx.x;
    if (b >= bs || slot >= B_run) return;
    float* dst = e_in_out + ((size_t) b * B_run + slot) * dim;
    if (slot == 0) {
        const int anc = (anchor_ids != nullptr) ? anchor_ids[b] : b;
        const uint16_t* er = embed_dev + (size_t) anc * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = bf16_bits_to_f32(er[i]);
        return;
    }
    __shared__ float p_sh[kMaxTopM];
    __shared__ int32_t id_sh[kMaxTopM];
    if (threadIdx.x == 0) {
        const int sr = b * (B_run - 1) + (slot - 1);
        const float* tv = top_vals + (size_t) sr * top_m;
        const int32_t* ti = top_idx + (size_t) sr * top_m;
        const float beta = 0.5f + 11.5f * sig_f32(raw_inv_temp);
        float mx = -INFINITY;
        for (int m = 0; m < top_m; ++m) {
            id_sh[m] = ti[m];
            mx = fmaxf(mx, tv[m] * beta);
        }
        float sum = 0.0f;
        for (int m = 0; m < top_m; ++m) {
            const float e = expf(tv[m] * beta - mx);
            p_sh[m] = e;
            sum += e;
        }
        const float inv = 1.0f / fmaxf(sum, 1e-20f);
        for (int m = 0; m < top_m; ++m) p_sh[m] *= inv;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int m = 0; m < top_m; ++m) acc += p_sh[m] * bf16_bits_to_f32(emb_core[(size_t) id_sh[m] * dim + i]);
        dst[i] = round_bf16_f32(acc);
    }
}

__global__ void spine_alibi_recur_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                         const float* __restrict__ v,
                                         const float* __restrict__ alibi_slopes,
                                         const float* __restrict__ rec_gate_bias,
                                         float* __restrict__ u_state, float* __restrict__ u_tail,
                                         int bs, int B_run, int max_B, int spine_dim, int heads, int hop) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= bs || h >= heads) return;
    const int hdim = spine_dim / heads;
    const int h_off = h * hdim;
    const float slope = alibi_slopes[h];
    const float scale = rsqrtf((float) hdim);

    for (int i = 0; i < B_run; ++i) {
        const float* qi = q + ((size_t) b * B_run + i) * spine_dim + h_off;
        float sc[kMaxBlock];
        float mx = -INFINITY;
        for (int j = 0; j <= i; ++j) {
            const float* kj = k + ((size_t) b * B_run + j) * spine_dim + h_off;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < hdim; d += blockDim.x) dot += qi[d] * kj[d];
            // hdim <= 64, single warp blockDim.x == 32
            dot = warp_sum(dot) * scale - slope * (float) (i - j);
            sc[j] = dot;
            mx = fmaxf(mx, dot);
        }
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            sc[j] = expf(sc[j] - mx);
            sum += sc[j];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-20f);
        for (int j = 0; j <= i; ++j) sc[j] *= inv;
        float* ust = u_state + ((size_t) b * max_B + i) * spine_dim + h_off;
        for (int d = threadIdx.x; d < hdim; d += blockDim.x) {
            float msg = 0.0f;
            for (int j = 0; j <= i; ++j)
                msg += sc[j] * v[((size_t) b * B_run + j) * spine_dim + h_off + d];
            const float u_next = (hop == 0) ? msg : (sig_f32(rec_gate_bias[h_off + d]) * ust[d] + msg);
            ust[d] = u_next;
            if (i >= 1)
                u_tail[((size_t) b * (B_run - 1) + (i - 1)) * spine_dim + h_off + d] = round_bf16_f32(u_next);
        }
    }
}

__global__ void spine_lift_streams_kernel(const float* __restrict__ h_pre, const float* __restrict__ w_out,
                                          const float* __restrict__ pre, float write_scale,
                                          int bs, int B_run, int dim, int hc, bool protect_slot0,
                                          float* __restrict__ streams_h) {
    __shared__ float smem[32];
    const int b = blockIdx.y;
    const int slot = blockIdx.x;
    if (b >= bs || slot >= B_run) return;
    if (protect_slot0 && slot == 0) return;
    const int r = b * B_run + slot;
    const int w_r = protect_slot0 ? (b * (B_run - 1) + (slot - 1)) : r;
    const float* hp = h_pre + (size_t) r * dim;
    const float* wo = w_out + (size_t) w_r * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += hp[i] * hp[i];
    ss = block_sum<256>(ss, smem);
    const float rms_h = sqrtf(fmaxf(ss / (float) dim, 1e-6f));
    const float* pr = pre + (size_t) r * 8;
    float psum = 0.0f;
    for (int s = 0; s < hc; ++s) psum += pr[s];
    const float inv_p = 1.0f / fmaxf(psum, 1e-6f);
    float* hr = streams_h + (size_t) r * hc * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float delta = round_bf16_f32(rms_h * write_scale * wo[i]);
        const float lift = delta * inv_p;
        for (int s = 0; s < hc; ++s) hr[(size_t) s * dim + i] += lift;
    }
}

// ================================================================== Exact 4-pass 8-bit Radix Top-K (K <= 1024)
__global__ void topk_radix_kernel(const float* __restrict__ logits, int n_rows, int V, int K,
                                  float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
    __shared__ uint32_t hist[256];
    __shared__ int32_t eq_buf[1024];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_mask;
    __shared__ int32_t sh_rem;
    __shared__ int32_t sh_written;
    __shared__ int32_t sh_eq_cnt;

    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* row = logits + (size_t) r * V;
    float* ov = out_vals + (size_t) r * K;
    int32_t* oi = out_ids + (size_t) r * K;
    const int tid = threadIdx.x;

    if (tid == 0) {
        sh_prefix = 0u;
        sh_mask = 0u;
        sh_rem = K;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += blockDim.x) hist[b] = 0u;
        __syncthreads();
        const uint32_t pref = sh_prefix;
        const uint32_t msk = sh_mask;
        for (int i = tid; i < V; i += blockDim.x) {
            const uint32_t key = float_desc_key(row[i]);
            if ((key & msk) == pref) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int rem = sh_rem;
            uint32_t pick = 255u;
            int before = 0;
            for (int b = 0; b < 256; ++b) {
                const int cnt = (int) hist[b];
                if (before + cnt >= rem) {
                    pick = (uint32_t) b;
                    break;
                }
                before += cnt;
            }
            sh_prefix |= (pick << shift);
            sh_mask |= (0xFFu << shift);
            sh_rem = rem - before;
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;
    if (tid == 0) {
        sh_written = 0;
        sh_eq_cnt = 0;
    }
    __syncthreads();
    // Pass A (strictly > thresh) + parallel Pass B collection (== thresh) in one memory pass
    for (int i = tid; i < V; i += blockDim.x) {
        const float val = row[i];
        const uint32_t key = float_desc_key(val);
        if (key < thresh) {
            const int pos = atomicAdd(&sh_written, 1);
            if (pos < K) {
                ov[pos] = val;
                oi[pos] = i;
            }
        } else if (key == thresh) {
            const int slot = atomicAdd(&sh_eq_cnt, 1);
            if (slot < 1024) eq_buf[slot] = i;
        }
    }
    __syncthreads();
    // Fill ties in ascending vocab-id order (exact smaller-ID tie-break)
    if (tid == 0) {
        int pos = sh_written;
        const int eq_cnt = sh_eq_cnt;
        if (pos < K) {
            if (eq_cnt <= 1024) {
                // Shell sort eq_buf[0..eq_cnt-1] ascending (typically 1-4 entries; fast even at 1024)
                for (int gap = eq_cnt >> 1; gap > 0; gap >>= 1) {
                    for (int i = gap; i < eq_cnt; ++i) {
                        const int32_t v = eq_buf[i];
                        int j = i;
                        while (j >= gap && eq_buf[j - gap] > v) {
                            eq_buf[j] = eq_buf[j - gap];
                            j -= gap;
                        }
                        eq_buf[j] = v;
                    }
                }
                for (int j = 0; j < eq_cnt && pos < K; ++j) {
                    const int32_t id = eq_buf[j];
                    ov[pos] = row[id];
                    oi[pos] = id;
                    ++pos;
                }
            } else {
                // Degenerate fallback (> 1024 identical threshold values)
                for (int i = 0; i < V && pos < K; ++i) {
                    const float val = row[i];
                    if (float_desc_key(val) == thresh) {
                        ov[pos] = val;
                        oi[pos] = i;
                        ++pos;
                    }
                }
            }
        }
    }
}

// ================================================================== Tail walk kernels
__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_bits(src[i]);
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_bits_to_f32(src[i]);
}

__global__ void tail_rms_and_norm_kernel(const uint16_t* __restrict__ h_base, const float* __restrict__ tail_h_norm,
                                         int bs, int B_run, int dim, float eps,
                                         float* __restrict__ rms_base, float* __restrict__ tail_hn) {
    __shared__ float smem[32];
    const int b = blockIdx.y;
    const int s = blockIdx.x;   // 0..B_run-2 -> slot j = s + 1
    if (b >= bs || s >= B_run - 1) return;
    const uint16_t* src = h_base + ((size_t) b * B_run + (s + 1)) * dim;
    float* dst = tail_hn + ((size_t) b * (B_run - 1) + s) * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = bf16_bits_to_f32(src[i]);
        ss += v * v;
    }
    ss = block_sum<256>(ss, smem);
    const float mean_sq = ss / (float) dim;
    if (threadIdx.x == 0) rms_base[(size_t) b * (B_run - 1) + s] = sqrtf(fmaxf(mean_sq, 1e-8f));
    const float inv = rsqrtf(mean_sq + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        dst[i] = round_bf16_f32(bf16_bits_to_f32(src[i]) * inv * tail_h_norm[i]);
}

__global__ void tail_gather_embed_norm_kernel(const uint16_t* __restrict__ embed_dev,
                                              const int32_t* __restrict__ y_prev,
                                              const float* __restrict__ embed_norm,
                                              int bs, int dim, float eps, float* __restrict__ tail_en) {
    __shared__ float smem[32];
    const int b = blockIdx.x;
    if (b >= bs) return;
    const uint16_t* er = embed_dev + (size_t) y_prev[b] * dim;
    float* dst = tail_en + (size_t) b * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = bf16_bits_to_f32(er[i]);
        ss += v * v;
    }
    ss = block_sum<256>(ss, smem);
    const float inv = rsqrtf(ss / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        dst[i] = round_bf16_f32(bf16_bits_to_f32(er[i]) * inv * embed_norm[i]);
}

__global__ void tail_swiglu_step_kernel(const float* __restrict__ gh_all, const float* __restrict__ ge,
                                        const float* __restrict__ uh_all, const float* __restrict__ ue,
                                        int bs, int B_m1, int step_m1, int inter, float* __restrict__ act_out) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= bs || i >= inter) return;
    const size_t h_idx = ((size_t) b * B_m1 + step_m1) * inter + i;
    const size_t e_idx = (size_t) b * inter + i;
    const float g = round_bf16_f32(gh_all[h_idx] + ge[e_idx]);
    const float u = round_bf16_f32(uh_all[h_idx] + ue[e_idx]);
    act_out[e_idx] = round_bf16_f32(silu_f32(g) * u);
}

// Fused FP8 tail gate+up GEMV + residual add with hoisted gh/uh + BF16-rounded SwiGLU.
// 1 warp per output row (8 warps / block); shares FP8 weight reads across up to 8 batch sequences.
__global__ void tail_gate_up_swiglu_fp8_kernel(const float* __restrict__ en,
                                               const float* __restrict__ gh_all,
                                               const float* __restrict__ uh_all,
                                               const uint8_t* __restrict__ ge_fp8,
                                               const float* __restrict__ ge_sc,
                                               const uint8_t* __restrict__ ue_fp8,
                                               const float* __restrict__ ue_sc,
                                               int bs, int B_m1, int step_m1, int inter, int dim,
                                               float* __restrict__ act_out) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wid;
    if (r >= inter) return;
    const uint8_t* wg_row = ge_fp8 + (size_t) r * dim;
    const uint8_t* wu_row = ue_fp8 + (size_t) r * dim;
    const float sg = ge_sc[r];
    const float su = ue_sc[r];
    const int d16 = dim >> 4;
    const uint4* wg16 = reinterpret_cast<const uint4*>(wg_row);
    const uint4* wu16 = reinterpret_cast<const uint4*>(wu_row);

    for (int b0 = 0; b0 < bs; b0 += 8) {
        const int bn = (bs - b0 < 8) ? (bs - b0) : 8;
        float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = lane; i < d16; i += 32) {
            const uint4 g4 = wg16[i];
            const uint4 u4 = wu16[i];
            const uint32_t gw[4] = {g4.x, g4.y, g4.z, g4.w};
            const uint32_t uw[4] = {u4.x, u4.y, u4.z, u4.w};
            for (int b = 0; b < bn; ++b) {
                const float4* x4 = reinterpret_cast<const float4*>(en + (size_t) (b0 + b) * dim) + (i << 2);
                float ag = acc_g[b];
                float au = acc_u[b];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float4 xf = x4[w];
                    const uint32_t gp = gw[w];
                    const uint32_t up = uw[w];
                    ag += xf.x * e4m3_to_f32((uint8_t) (gp & 0xFFu))
                        + xf.y * e4m3_to_f32((uint8_t) ((gp >> 8) & 0xFFu))
                        + xf.z * e4m3_to_f32((uint8_t) ((gp >> 16) & 0xFFu))
                        + xf.w * e4m3_to_f32((uint8_t) ((gp >> 24) & 0xFFu));
                    au += xf.x * e4m3_to_f32((uint8_t) (up & 0xFFu))
                        + xf.y * e4m3_to_f32((uint8_t) ((up >> 8) & 0xFFu))
                        + xf.z * e4m3_to_f32((uint8_t) ((up >> 16) & 0xFFu))
                        + xf.w * e4m3_to_f32((uint8_t) ((up >> 24) & 0xFFu));
                }
                acc_g[b] = ag;
                acc_u[b] = au;
            }
        }
        for (int c = (d16 << 4) + lane; c < dim; c += 32) {
            const float gwf = e4m3_to_f32(wg_row[c]);
            const float uwf = e4m3_to_f32(wu_row[c]);
            for (int b = 0; b < bn; ++b) {
                const float xv = en[(size_t) (b0 + b) * dim + c];
                acc_g[b] += xv * gwf;
                acc_u[b] += xv * uwf;
            }
        }
        for (int b = 0; b < bn; ++b) {
            const float dg = warp_sum(acc_g[b]) * sg;
            const float du = warp_sum(acc_u[b]) * su;
            if (lane == 0) {
                const size_t h_idx = ((size_t) (b0 + b) * B_m1 + step_m1) * inter + r;
                const float g = round_bf16_f32(gh_all[h_idx] + dg);
                const float u = round_bf16_f32(uh_all[h_idx] + du);
                act_out[(size_t) (b0 + b) * inter + r] = round_bf16_f32(silu_f32(g) * u);
            }
        }
    }
}

__global__ void tail_rms_align_kernel(const uint16_t* __restrict__ h_base, const float* __restrict__ down_out,
                                      const float* __restrict__ rms_base, float tail_scale_1,
                                      int bs, int B_run, int step_j, int dim, float* __restrict__ h_corr_out) {
    __shared__ float smem[32];
    const int b = blockIdx.x;
    if (b >= bs) return;
    const uint16_t* hb = h_base + ((size_t) b * B_run + step_j) * dim;
    const float* dn = down_out + (size_t) b * dim;
    float* dst = h_corr_out + (size_t) b * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float m = round_bf16_f32(bf16_bits_to_f32(hb[i]) + tail_scale_1 * dn[i]);
        dst[i] = m;
        ss += m * m;
    }
    ss = block_sum<256>(ss, smem);
    const float rms_corr = sqrtf(fmaxf(ss / (float) dim, 1e-8f));
    const float scale = rms_base[(size_t) b * (B_run - 1) + (step_j - 1)] / rms_corr;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = round_bf16_f32(dst[i] * scale);
}

__global__ void tail_sparse_dot_fp8_kernel(const float* __restrict__ h_corr,
                                           const uint8_t* __restrict__ lm_head_fp8,
                                           const float* __restrict__ lm_head_scale,
                                           const int32_t* __restrict__ p1_ids,
                                           int bs, int B_run, int step_j, int K, int dim,
                                           float* __restrict__ scores_out) {
    const int b = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.x * 8 + wid;
    if (b >= bs || k >= K) return;
    const int32_t vid = p1_ids[((size_t) b * B_run + step_j) * K + k];
    const uint8_t* wrow = lm_head_fp8 + (size_t) vid * dim;
    const float* xr = h_corr + (size_t) b * dim;
    const int d16 = dim >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(wrow);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (int i = lane; i < d16; i += 32) {
        const uint4 pk4 = w16[i];
        const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t pk = words[w];
            const float4 xf = x4[(i << 2) + w];
            acc += xf.x * e4m3_to_f32((uint8_t) (pk & 0xFFu))
                 + xf.y * e4m3_to_f32((uint8_t) ((pk >> 8) & 0xFFu))
                 + xf.z * e4m3_to_f32((uint8_t) ((pk >> 16) & 0xFFu))
                 + xf.w * e4m3_to_f32((uint8_t) ((pk >> 24) & 0xFFu));
        }
    }
    for (int c = (d16 << 4) + lane; c < dim; c += 32) acc += xr[c] * e4m3_to_f32(wrow[c]);
    const float sum = warp_sum(acc);
    if (lane == 0) scores_out[(size_t) b * K + k] = sum * lm_head_scale[vid];
}

__global__ void tail_select_token_kernel(const float* __restrict__ scores, int scores_stride,
                                         const int32_t* __restrict__ cand_ids,
                                         int bs, int B_run, int step_j, int K,
                                         bool use_dice, float dice_alpha, float dice_sigma, bool use_dice_conf,
                                         const float* __restrict__ temp_d,
                                         const uint64_t* __restrict__ seed_d,
                                         const uint64_t* __restrict__ ctr_d,
                                         int32_t* __restrict__ y_prev_out,
                                         int32_t* __restrict__ out_toks,
                                         float* __restrict__ out_conf) {
    constexpr int kMaxW = 8;
    __shared__ float sv[kMaxW];
    __shared__ int32_t si[kMaxW];
    __shared__ float smem[32];
    const int b = blockIdx.x;
    if (b >= bs) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* sc = scores + (size_t) b * (scores_stride > 0 ? scores_stride : K);
    const int32_t* ci = cand_ids + ((size_t) b * B_run + step_j) * K;
    const float temp = (use_dice && temp_d != nullptr) ? temp_d[b] : 0.0f;
    const uint64_t seed = (use_dice && seed_d != nullptr) ? seed_d[b] : 0ull;
    const uint64_t ctr = (use_dice && ctr_d != nullptr) ? (ctr_d[b] + (uint64_t) step_j) : 0ull;
    const bool dice_active = use_dice && temp > 0.0f;

    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    float mx_raw = -INFINITY;
    float mx_sel = -INFINITY;
    for (int k = tid; k < K; k += blockDim.x) {
        const float raw = sc[k];
        const int32_t id = ci[k];
        mx_raw = fmaxf(mx_raw, raw);
        float sel = raw;
        if (dice_active) {
            const float g = (float) maya::spec::dice_gumbel(seed, ctr, id);
            sel = dice_alpha * raw + temp * g;
        }
        mx_sel = fmaxf(mx_sel, sel);
        if (sel > bv || (sel == bv && id < bi)) {
            bv = sel;
            bi = id;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[wid] = bv;
        si[wid] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0x7FFFFFFF;
        for (int w = 0; w < kMaxW; ++w) {
            if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) {
                gv = sv[w];
                gi = si[w];
            }
        }
        sv[0] = gv;
        si[0] = gi;
    }
    __syncthreads();
    const float best_sel = sv[0];
    const int32_t best_id = si[0];

    // Confidence over Top-K candidates: softmax(raw)[pick] or DICE r_hat[pick] when enabled
    float conf_mx = (dice_active && use_dice_conf) ? best_sel : block_max<256>(mx_raw, smem);
    float inv_sig = (dice_active && use_dice_conf) ? (1.0f / dice_sigma) : 1.0f;
    float esum = 0.0f;
    float epick = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        const float raw = sc[k];
        const int32_t id = ci[k];
        float val = raw;
        if (dice_active && use_dice_conf) {
            const float g = (float) maya::spec::dice_gumbel(seed, ctr, id);
            val = dice_alpha * raw + temp * g;
        }
        const float e = expf((val - conf_mx) * inv_sig);
        esum += e;
        if (id == best_id) epick = e;
    }
    esum = block_sum<256>(esum, smem);
    epick = block_sum<256>(epick, smem);
    if (tid == 0) {
        y_prev_out[b] = best_id;
        out_toks[(size_t) b * B_run + step_j] = best_id;
        out_conf[(size_t) b * B_run + step_j] = epick / fmaxf(esum, 1e-20f);
    }
}

__global__ void gather_slot_ptrs_kernel(const uint16_t* const* __restrict__ src_ptrs, int bs, int n_ptrs, int stride,
                                        const uint16_t** __restrict__ dst_ptrs) {
    const int i = threadIdx.x;
    if (i < bs && i < n_ptrs) dst_ptrs[i] = src_ptrs[i * stride];
}

__global__ void copy_sparse_batch_kernel(const int32_t* const* __restrict__ src_ptrs, int bs, int sparse_topk,
                                         int32_t* __restrict__ dst) {
    const int b = blockIdx.x;
    if (b >= bs) return;
    const int32_t* src = src_ptrs[b];
    int32_t* out = dst + (size_t) b * sparse_topk;
    for (int i = threadIdx.x; i < sparse_topk; i += blockDim.x) out[i] = src[i];
}

__global__ void copy_prev_h_batch_kernel(const uint16_t* const* __restrict__ src_ptrs, int bs, int dim,
                                         uint16_t* __restrict__ dst) {
    const int b = blockIdx.x;
    if (b >= bs) return;
    const uint16_t* src = src_ptrs[b];
    uint16_t* out = dst + (size_t) b * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = src[i];
}

}  // namespace

// ================================================================== Host wrappers
void quantize_rows_fp8_host(const float* src, int rows, int dim, uint8_t* dst_q, float* dst_s) {
    for (int r = 0; r < rows; ++r) {
        const float* row = src + (size_t) r * dim;
        float mx = 0.0f;
        for (int i = 0; i < dim; ++i) mx = std::max(mx, std::fabs(row[i]));
        const float sc = std::max(mx, 1e-12f) * (1.0f / 448.0f);
        const float inv = 1.0f / sc;
        dst_s[r] = sc;
        uint8_t* out = dst_q + (size_t) r * dim;
        for (int i = 0; i < dim; ++i) out[i] = f32_to_e4m3_bits(row[i] * inv);
    }
}

void quantize_rows_fp8_gpu(const float* src, int rows, int dim, uint8_t* dst_q, float* dst_s, cudaStream_t s) {
    if (rows <= 0) return;
    quant_rows_fp8_kernel<<<rows, 256, 0, s>>>(src, rows, dim, dst_q, dst_s);
}

void quantize_rows_bf16_to_fp8_gpu(const uint16_t* src, int rows, int dim, uint8_t* dst_q, float* dst_s,
                                   cudaStream_t s) {
    if (rows <= 0) return;
    quant_rows_bf16_to_fp8_kernel<<<rows, 256, 0, s>>>(src, rows, dim, dst_q, dst_s);
}

void gather_rows_fp8_gpu(const uint8_t* src_q, const float* src_s, const int32_t* ids, int n_ids, int dim,
                         uint8_t* dst_q, float* dst_s, cudaStream_t s) {
    if (n_ids <= 0) return;
    gather_rows_fp8_kernel<<<n_ids, 256, 0, s>>>(src_q, src_s, ids, n_ids, dim, dst_q, dst_s);
}

void gather_rows_bf16_gpu(const uint16_t* src, const int32_t* ids, int n_ids, int dim, uint16_t* dst,
                          cudaStream_t s) {
    if (n_ids <= 0) return;
    gather_rows_bf16_kernel<<<n_ids, 256, 0, s>>>(src, ids, n_ids, dim, dst);
}

void launch_aux_fusion_prep(const float* h_l40, const float* aux_taps, const float* const* aux_norms,
                            const float* l40_norm, int n_rows, int n_aux, int dim, float eps, float* aux_cat,
                            float* aux_l40n, cudaStream_t s) {
    if (n_rows <= 0) return;
    aux_fusion_prep_kernel<<<dim3(n_rows, n_aux + 1), 256, 0, s>>>(
        h_l40, aux_taps, aux_norms, l40_norm, n_rows, n_aux, dim, eps, aux_cat, aux_l40n);
}

void launch_aux_fusion_act(const float* aux_lat, const float* aux_g, const float* gate_bias, int n_rows, int rank,
                           float* out_act, cudaStream_t s) {
    const int n = n_rows * rank;
    if (n <= 0) return;
    aux_fusion_act_kernel<<<(n + 255) / 256, 256, 0, s>>>(aux_lat, aux_g, gate_bias, n_rows, rank, out_act);
}

void launch_aux_fusion_finish(const float* h_l40, const float* up_out, int n_rows, int dim, uint16_t* fused_bf16,
                              cudaStream_t s) {
    const int n = n_rows * dim;
    if (n <= 0) return;
    aux_fusion_finish_kernel<<<(n + 255) / 256, 256, 0, s>>>(h_l40, up_out, n, fused_bf16);
}

void launch_swa_prep(const uint16_t* fused_bf16, const float* in_norm, int n_rows, int dim, float eps, float* out_f32,
                     cudaStream_t s) {
    if (n_rows <= 0) return;
    swa_prep_kernel<<<n_rows, 256, 0, s>>>(fused_bf16, in_norm, n_rows, dim, eps, out_f32);
}

void launch_swa_commit_stage(const float* proj_k, const float* kv_norm, const float* swa_gate,
                             const uint8_t* target_win_fp8, int64_t p0, int n_rows, int win, int hd, int rd,
                             float eps, const float* freqs_comp, uint16_t* dst_ring_bf16, cudaStream_t s) {
    if (n_rows <= 0) return;
    swa_commit_stage_kernel<<<n_rows, 256, 0, s>>>(
        proj_k, kv_norm, swa_gate, target_win_fp8, p0, n_rows, win, hd, rd, eps, freqs_comp, dst_ring_bf16);
}

void launch_capture_topk_pad(const int32_t* src_topk, int src_stride, int n_rows, const int* n_valid, int dst_k,
                             int32_t* dst, cudaStream_t s) {
    if (n_rows <= 0) return;
    capture_topk_pad_kernel<<<n_rows, 256, 0, s>>>(src_topk, src_stride, n_rows, n_valid, dst_k, dst);
}

void launch_capture_topk_pad_one(const int32_t* src_topk, int n_valid, int dst_k, int32_t* dst, cudaStream_t s) {
    if (dst_k <= 0) return;
    capture_topk_pad_one_kernel<<<(dst_k + 255) / 256, 256, 0, s>>>(src_topk, n_valid, dst_k, dst);
}

void launch_union_l32_l36(const int32_t* l36, const int32_t* l32, int n_rows, int base_k, int out_k,
                          int32_t* dst, cudaStream_t s) {
    if (n_rows <= 0) return;
    union_l32_l36_kernel<<<n_rows, 256, 0, s>>>(l36, l32, n_rows, base_k, out_k, dst);
}

void launch_dequant_global_kv(const uint8_t* ckv_fp4, const int32_t* sparse_slots, const int64_t* anchor_pos,
                              int bs, int sparse_topk, int hd, uint16_t* dst_bf16, cudaStream_t s) {
    if (bs <= 0 || sparse_topk <= 0) return;
    dequant_global_kv_kernel<<<dim3(sparse_topk, bs), 128, 0, s>>>(
        ckv_fp4, sparse_slots, anchor_pos, bs, sparse_topk, hd, dst_bf16);
}

void launch_slot0_prep(const uint16_t* embed_dev, const int32_t* anchor_ids, const int64_t* anchor_pos,
                       const uint16_t* const* prev_h_ptrs, const uint16_t* prev_h_flat, int bs, int dim,
                       const float* mtp_enorm, const float* mtp_hnorm,
                       const float* ctx_enorm, const float* ctx_hnorm, float eps,
                       uint16_t* slot0_raw_out, float* eh_mtp, float* eh_ctx, cudaStream_t s) {
    if (bs <= 0) return;
    slot0_prep_kernel<<<bs, 256, 0, s>>>(
        embed_dev, anchor_ids, anchor_pos, prev_h_ptrs, prev_h_flat, bs, dim,
        mtp_enorm, mtp_hnorm, ctx_enorm, ctx_hnorm, eps, slot0_raw_out, eh_mtp, eh_ctx);
}

void launch_silu_f32_bf16(float* x, int n, cudaStream_t s) {
    if (n <= 0) return;
    silu_f32_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, n);
}

void launch_slot0_assemble_expand(const uint16_t* slot0_raw, const uint16_t* mask_row_dev,
                                  const float* mtp_delta, const float* mtp_gate,
                                  const uint16_t* slot_embed, const float* ctx_delta,
                                  const int64_t* anchor_pos, int bs, int B_run, int max_ctx_slots, int dim, int hc,
                                  float* out_h, float* out_pre, cudaStream_t s) {
    if (bs <= 0) return;
    slot0_assemble_expand_kernel<<<bs, 256, 0, s>>>(
        slot0_raw, mask_row_dev, mtp_delta, mtp_gate, slot_embed, ctx_delta,
        anchor_pos, bs, B_run, max_ctx_slots, dim, hc, out_h, out_pre);
}

void launch_shared_kv_mqa(const float* q, const uint16_t* const* swa_ring_ptrs,
                          const uint16_t* glob_kv_bf16, const int32_t* sparse_slots,
                          const uint16_t* draft_kv_bf16, int draft_kv_stride,
                          const float* sinks, const int64_t* anchor_pos,
                          int bs, int B_run, int win, int sparse_topk, int heads, int hd,
                          float scale, float* part_o, float* part_m, float* part_l, int split_k,
                          float* out_o, cudaStream_t s) {
    if (bs <= 0 || B_run <= 0 || heads <= 0) return;
    const int n_rows = bs * B_run;
    shared_kv_mqa_split_kernel<<<dim3(n_rows, (heads + 3) / 4, split_k), 128, 0, s>>>(
        q, swa_ring_ptrs, glob_kv_bf16, sparse_slots, draft_kv_bf16, draft_kv_stride, anchor_pos,
        bs, B_run, win, sparse_topk, heads, hd, scale, split_k, part_o, part_m, part_l);
    shared_kv_mqa_reduce_kernel<<<dim3(n_rows, heads), 128, 0, s>>>(
        part_o, part_m, part_l, sinks, n_rows, heads, hd, split_k, out_o);
}

void launch_hc_collapse(const float* h, const float* pre, int n_rows, int hc, int dim, float* out, cudaStream_t s) {
    if (n_rows <= 0) return;
    hc_collapse_kernel<<<n_rows, 256, 0, s>>>(h, pre, n_rows, hc, dim, out);
}

void launch_rmsnorm_f32(const float* x, const float* w, int n_rows, int dim, float eps, float* out, cudaStream_t s) {
    if (n_rows <= 0) return;
    rmsnorm_f32_kernel<<<n_rows, 256, 0, s>>>(x, w, n_rows, dim, eps, out);
}

void launch_rmsnorm_bf16_to_f32(const uint16_t* x, const float* w, int n_rows, int dim, float eps, float* out,
                                 cudaStream_t s) {
    if (n_rows <= 0) return;
    rmsnorm_bf16_to_f32_kernel<<<n_rows, 256, 0, s>>>(x, w, n_rows, dim, eps, out);
}

void launch_swiglu_bf16(const float* gate, const float* down, int n, float* out, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(gate, down, n, out);
}

void launch_residual_scale_bf16(const float* base, const float* add, float scale, int n, float* out, cudaStream_t s) {
    if (n <= 0) return;
    residual_scale_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(base, add, scale, n, out);
}

void launch_select_sender_rows(const float* src, int bs, int B_run, int dim, float* dst, cudaStream_t s) {
    if (bs <= 0 || B_run <= 1) return;
    select_sender_rows_kernel<<<dim3(B_run - 1, bs), 256, 0, s>>>(src, bs, B_run, dim, dst);
}

void launch_fp8_gemv_rows(const float* x, const uint8_t* w_q, const float* w_s, int n_rows, int n_out, int dim,
                          float* out, cudaStream_t s) {
    if (n_rows <= 0 || n_out <= 0) return;
    fp8_gemv_rows_kernel<false><<<(n_out + 7) / 8, 256, 0, s>>>(x, w_q, w_s, n_rows, n_out, dim, out);
}

void launch_fp8_gemv_bf16_rows(const uint16_t* x, const uint8_t* w_q, const float* w_s, int n_rows, int n_out,
                               int dim, float* out, cudaStream_t s) {
    if (n_rows <= 0 || n_out <= 0) return;
    fp8_gemv_rows_kernel<true><<<(n_out + 7) / 8, 256, 0, s>>>(x, w_q, w_s, n_rows, n_out, dim, out);
}

void launch_topk_small(const float* logits, int n_rows, int V, int K, float* out_vals, int32_t* out_ids,
                       cudaStream_t s) {
    if (n_rows <= 0 || K <= 0) return;
    topk_small_kernel<<<n_rows, 256, 0, s>>>(logits, n_rows, V, K, out_vals, out_ids);
}

void launch_spine_soft_embed(const uint16_t* embed_dev, const int32_t* anchor_ids,
                             const float* top_vals, const int32_t* top_idx,
                             const uint16_t* emb_core, float raw_inv_temp,
                             int bs, int B_run, int dim, int top_m, float* e_in_out, cudaStream_t s) {
    if (bs <= 0 || B_run <= 0) return;
    spine_soft_embed_kernel<<<dim3(B_run, bs), 256, 0, s>>>(
        embed_dev, anchor_ids, top_vals, top_idx, emb_core, raw_inv_temp, bs, B_run, dim, top_m, e_in_out);
}

void launch_spine_alibi_recur(const float* q, const float* k, const float* v,
                              const float* alibi_slopes, const float* rec_gate_bias,
                              float* u_state, float* u_tail,
                              int bs, int B_run, int max_B, int spine_dim, int heads, int hop, cudaStream_t s) {
    if (bs <= 0 || B_run <= 0 || heads <= 0) return;
    spine_alibi_recur_kernel<<<dim3(bs, heads), 32, 0, s>>>(
        q, k, v, alibi_slopes, rec_gate_bias, u_state, u_tail, bs, B_run, max_B, spine_dim, heads, hop);
}

void launch_spine_lift_streams(const float* h_pre, const float* w_out, const float* pre,
                               float write_scale, int bs, int B_run, int dim, int hc, bool protect_slot0,
                               float* streams_h, cudaStream_t s) {
    if (bs <= 0 || B_run <= 0) return;
    spine_lift_streams_kernel<<<dim3(B_run, bs), 256, 0, s>>>(
        h_pre, w_out, pre, write_scale, bs, B_run, dim, hc, protect_slot0, streams_h);
}

void launch_f32_to_bf16(const float* src, uint16_t* dst, int n, cudaStream_t s) {
    if (n <= 0) return;
    f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

void launch_bf16_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t s) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

void launch_topk_radix(const float* logits, int n_rows, int V, int K, uint32_t* hist, int32_t* tmp,
                       float* out_vals, int32_t* out_ids, cudaStream_t s) {
    (void) hist;
    (void) tmp;
    if (n_rows <= 0 || K <= 0) return;
    topk_radix_kernel<<<n_rows, 1024, 0, s>>>(logits, n_rows, V, K, out_vals, out_ids);
}

void launch_tail_rms_and_norm(const uint16_t* h_base, const float* tail_h_norm, int bs, int B_run, int dim,
                              float eps, float* rms_base, float* tail_hn, cudaStream_t s) {
    if (bs <= 0 || B_run <= 1) return;
    tail_rms_and_norm_kernel<<<dim3(B_run - 1, bs), 256, 0, s>>>(
        h_base, tail_h_norm, bs, B_run, dim, eps, rms_base, tail_hn);
}

void launch_tail_gather_embed_norm(const uint16_t* embed_dev, const int32_t* y_prev, const float* embed_norm,
                                   int bs, int dim, float eps, float* tail_en, cudaStream_t s) {
    if (bs <= 0) return;
    tail_gather_embed_norm_kernel<<<bs, 256, 0, s>>>(embed_dev, y_prev, embed_norm, bs, dim, eps, tail_en);
}

void launch_tail_swiglu_step(const float* gh_all, const float* ge, const float* uh_all, const float* ue,
                             int bs, int B_m1, int step_m1, int inter, float* act_out, cudaStream_t s) {
    if (bs <= 0 || inter <= 0) return;
    tail_swiglu_step_kernel<<<dim3((inter + 255) / 256, bs), 256, 0, s>>>(
        gh_all, ge, uh_all, ue, bs, B_m1, step_m1, inter, act_out);
}

void launch_tail_gate_up_swiglu_fp8(const float* en, const float* gh_all, const float* uh_all,
                                    const uint8_t* ge_fp8, const float* ge_sc,
                                    const uint8_t* ue_fp8, const float* ue_sc,
                                    int bs, int B_m1, int step_m1, int inter, int dim,
                                    float* act_out, cudaStream_t s) {
    if (bs <= 0 || inter <= 0 || dim <= 0) return;
    tail_gate_up_swiglu_fp8_kernel<<<(inter + 7) / 8, 256, 0, s>>>(
        en, gh_all, uh_all, ge_fp8, ge_sc, ue_fp8, ue_sc, bs, B_m1, step_m1, inter, dim, act_out);
}

void launch_tail_rms_align(const uint16_t* h_base, const float* down_out, const float* rms_base,
                           float tail_scale_1, int bs, int B_run, int step_j, int dim,
                           float* h_corr_out, cudaStream_t s) {
    if (bs <= 0) return;
    tail_rms_align_kernel<<<bs, 256, 0, s>>>(h_base, down_out, rms_base, tail_scale_1, bs, B_run, step_j, dim, h_corr_out);
}

void launch_tail_sparse_dot_fp8(const float* h_corr, const uint8_t* lm_head_fp8, const float* lm_head_scale,
                                const int32_t* p1_ids, int bs, int B_run, int step_j, int K, int dim,
                                float* scores_out, cudaStream_t s) {
    if (bs <= 0 || K <= 0) return;
    tail_sparse_dot_fp8_kernel<<<dim3((K + 7) / 8, bs), 256, 0, s>>>(
        h_corr, lm_head_fp8, lm_head_scale, p1_ids, bs, B_run, step_j, K, dim, scores_out);
}

void launch_tail_select_token(const float* scores, int scores_stride, const int32_t* cand_ids, int bs, int B_run,
                              int step_j, int K,
                              bool use_dice, float dice_alpha, float dice_sigma, bool use_dice_conf,
                              const float* temp_d, const uint64_t* seed_d, const uint64_t* ctr_d,
                              int32_t* y_prev_out, int32_t* out_toks, float* out_conf, cudaStream_t s) {
    if (bs <= 0 || K <= 0) return;
    tail_select_token_kernel<<<bs, 256, 0, s>>>(
        scores, scores_stride, cand_ids, bs, B_run, step_j, K, use_dice, dice_alpha, dice_sigma, use_dice_conf,
        temp_d, seed_d, ctr_d, y_prev_out, out_toks, out_conf);
}

void launch_gather_slot_ptrs(const uint16_t* const* src_ptrs, int bs, int n_ptrs, int stride,
                             const uint16_t** dst_ptrs, cudaStream_t s) {
    if (bs <= 0) return;
    gather_slot_ptrs_kernel<<<1, 32, 0, s>>>(src_ptrs, bs, n_ptrs, stride, dst_ptrs);
}

void launch_copy_sparse_batch(const int32_t* const* src_ptrs, int bs, int sparse_topk, int32_t* dst, cudaStream_t s) {
    if (bs <= 0) return;
    copy_sparse_batch_kernel<<<bs, 256, 0, s>>>(src_ptrs, bs, sparse_topk, dst);
}

void launch_copy_prev_h_batch(const uint16_t* const* src_ptrs, int bs, int dim, uint16_t* dst, cudaStream_t s) {
    if (bs <= 0) return;
    copy_prev_h_batch_kernel<<<bs, 256, 0, s>>>(src_ptrs, bs, dim, dst);
}

}  // namespace maya::ds4::dsp2
