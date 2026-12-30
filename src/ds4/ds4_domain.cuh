// The text core only: Antigravity v6 model card 1.C and 3.A.4. Apply once to
// the complete FFN sum, before HC post, not once per tensor-parallel shard.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
#include "ds4_pdl.cuh"
#include <cuda_fp16.h>
#endif

namespace maya::ds4::domain {

constexpr int first = 20, layers = 20, dim = 5120, heads = 4, rank = 24;
constexpr int total = heads * rank, rows = heads + total;

// tools/ds4/pack_domain.py: contiguous FP32 controls followed by FP16 matrices.
struct Weights {
    float gate_bias[384], bias[heads], tau, scale;
    uint16_t wa[rows][dim];  // router, then the four stacked A matrices
    uint16_t bt[total][dim];
};
static_assert(sizeof(Weights) == 390 * 4 + 196 * 5120 * 2);

template<class Pack, class Geo>
bool load(const Pack& pk, const Geo& g, std::unique_ptr<Weights[]>& host, std::string& err) {
    const char* path = std::getenv("MAYA_DS4_DOMAIN");
    if (!path || !*path) return true;
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
    err = "MAYA_DS4_DOMAIN requires CUDA";
    return false;
#else
    if (pk.str("model_name") != "DeepSeek-V4.1-Flash-1214" || g.nl != first + layers || g.dim != dim ||
        g.n_exp != 384 || g.k_exp != 6 || g.ff != 2304 || g.hc != 4) {
        err = "MAYA_DS4_DOMAIN requires a DeepSeek-V4.1-Flash-1214 pack";
        return false;
    }
    for (int i = first; i < first + layers; ++i) {
        for (int j = 1; j <= 3; ++j) {
            const auto* t = pk.get("layers." + std::to_string(i) + ".ffn.shared_experts.w" + std::to_string(j) + ".weight");
            if (!t || t->dtype != "BF16") {
                err = "MAYA_DS4_DOMAIN requires BF16 shared experts";
                return false;
            }
        }
    }
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    host.reset(new Weights[layers]);
    if (!f.read(magic, sizeof(magic)) || std::memcmp(magic, "DS4DOM01", sizeof(magic)) ||
        !f.read(reinterpret_cast<char*>(host.get()), layers * sizeof(Weights)) || f.peek() != EOF) {
        err = std::string("MAYA_DS4_DOMAIN: cannot read v1 text pack: ") + path;
        return false;
    }
    for (int i = 0; i < layers; ++i) {
        if (!(host[i].tau > 0) || !std::isfinite(host[i].tau) || !std::isfinite(host[i].scale)) {
            err = "MAYA_DS4_DOMAIN: invalid temperature or scale";
            return false;
        }
    }
    std::fprintf(stderr, "ds4: domain: L20-39 text router biases and 4x24 SiLU adapters from %s\n", path);
    return true;
#endif
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
constexpr int threads = 256;

// One CTA per (token, projection row). The base router's logits are dead by
// this point; use the first 100 floats per token of its allocation for z.
static __global__ void project(const Weights* w, const float* x, float* z) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const auto* a = w->wa[blockIdx.x % rows];
    x += (size_t) (blockIdx.x / rows) * dim;
    float v = 0;
    for (int i = tid; i < dim; i += threads) v += x[i] * __half2float(__ushort_as_half(a[i]));
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    __shared__ float partial[threads / 32];
    if (!lane) partial[warp] = v;
    __syncthreads();
    if (!warp) {
        v = lane < threads / 32 ? partial[lane] : 0.0f;
        for (int d = threads / 64; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (!lane) z[blockIdx.x] = v;
    }
}

static __global__ void add(const Weights* w, const float* z, float* y) {
    const int tid = threadIdx.x;
    const size_t out = (size_t) blockIdx.x * threads + tid;
    z += (out / dim) * rows;
    __shared__ float gate[heads], h[total];
    if (!tid) {
        float top = -INFINITY;
        for (int i = 0; i < heads; ++i) {
            gate[i] = (z[i] + w->bias[i]) / w->tau;
            top = fmaxf(top, gate[i]);
        }
        float sum = 0;
        for (int i = 0; i < heads; ++i) sum += (gate[i] = expf(gate[i] - top));
        for (int i = 0; i < heads; ++i) gate[i] *= w->scale / sum;
    }
    __syncthreads();
    if (tid < total) {
        const float v = z[heads + tid];
        h[tid] = gate[tid / rank] * v / (1.0f + expf(-v));
    }
    __syncthreads();
    float delta = 0;
    for (int i = 0; i < total; ++i) delta += h[i] * __half2float(__ushort_as_half(w->bt[i][out % dim]));
    y[out] += delta;
}
#endif

inline void apply(const Weights* w, const float* x, float* z, float* y, int tokens, cudaStream_t stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    static_assert(dim % threads == 0);
    raw_launch(project, tokens * rows, threads, 0, stream, w, x, z);
    raw_launch(add, tokens * (dim / threads), threads, 0, stream, w, z, y);
#else
    std::abort();  // load() rejects this option on other backends.
#endif
}

}  // namespace maya::ds4::domain
