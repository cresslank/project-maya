// Recompute FP32 attention from the live post-RoPE Q and cache. In the first 128
// positions every source token has a direct window key. Compressed keys and the
// sink participate in normalization but are not credited to individual tokens.
#pragma once

#include "ds4_kernels.cuh"
#include "ds4_numerics.cuh"
#include "ds4_spotlight.hpp"

#include <algorithm>
#include <cmath>

namespace maya::ds4::spotlight {

struct Selection {
    int count[128];
};

__global__ void readout(const float* q, const uint16_t* keys, const uint8_t* packed, const int* sel, int stride,
                        Selection rows, const float* sink, int pos, int code, float* out) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x % 32;
    const int dense = pos + t + 1, n = dense + rows.count[t];
    __shared__ float scores[256];
    __shared__ float peak, denom;
    for (int j = threadIdx.x / 32; j < n; j += 8) {
        const uint8_t* row = j < dense ? nullptr : packed + (size_t) sel[t * stride + j - dense] * kv_row_bytes(kKvFp4, 512);
        float dot = 0;
        for (int i = lane; i < 512; i += 32) {
            float k;
            if (row) {
                const unsigned nibble = (row[i / 2] >> (4 * (i % 2))) & 15u;
                // E2M1 times 2^-14 has the same exponent and mantissa fields in FP16.
                const unsigned short bits = ((nibble & 8u) << 12) | ((nibble & 7u) << 9);
                k = __half2float(__ushort_as_half(bits)) * (16384.0f * e4m3_value(row[256 + i / 16]));
            } else {
                k = __uint_as_float((unsigned) keys[j * 512 + i] << 16);
            }
            dot += q[(t * 64 + h) * 512 + i] * k;
        }
        for (int step = 16; step; step /= 2) dot += __shfl_down_sync(0xffffffffu, dot, step);
        if (!lane) scores[j] = dot * (1.0f / sqrtf(512.0f));
    }
    __syncthreads();
    if (!threadIdx.x) {
        float m = sink[h];
        for (int j = 0; j < n; ++j) m = fmaxf(m, scores[j]);
        float z = expf(sink[h] - m);
        for (int j = 0; j < n; ++j) z += expf(scores[j] - m);
        peak = m;
        denom = z;
    }
    __syncthreads();
    const int i = threadIdx.x;
    if (i < code) out[(t * 64 + h) * code + i] = expf(scores[1 + i] - peak) / denom;
}

inline bool capture(int layer, int heads, int dim, int win, long long pos, int count, const AttnRows& ar,
                    const float* q, const uint16_t* ext, const void* packed, const int* sel, int stride,
                    const float* sink, cudaStream_t stream, std::string& err) {
    Probe& p = *active;
    if (layer < 0 || layer >= 40 || heads != 64 || dim != 512 || win != 128 || ar.tree || ar.lo ||
        pos != p.next[layer] || count <= 0 || count > p.total - pos || (!ar.gen && count > kWin)) {
        err = "Spotlight: need a contiguous, unsharded 40x64 prefill within the 128-token window";
        return false;
    }
    p.next[layer] += count;
    const int skip = std::max(0, p.query - (int) pos);
    if (skip >= count) return true;
    const int start = ar.gen ? win - (int) ar.p0 : ar.win0[skip];
    Selection rows{};
    for (int t = skip; t < count; ++t) {
        const int dense = (int) pos + t + 1;
        const int n = !ar.gen ? ar.nsel[t] : ar.R > 0 ? std::min(ar.kcap, dense / ar.R) : 0;
        if ((!ar.gen && (ar.win0[t] != start || ar.nwin[t] != dense)) || n < 0 || n > dense || n > stride ||
            (n && !packed)) {
            err = "Spotlight: unsupported attention selection";
            return false;
        }
        rows.count[t - skip] = n;
    }
    const int queries = count - skip;
    std::vector<float> host((size_t) queries * heads * p.code);
    const size_t bytes = host.size() * sizeof(float);
    float* device = nullptr;
    cudaError_t status = cudaMalloc((void**) &device, bytes);
    if (status == cudaSuccess) {
        readout<<<dim3(heads, queries), 256, 0, stream>>>(q + skip * heads * dim, ext + start * dim,
            (const uint8_t*) packed, sel + skip * stride, stride, rows, sink, (int) pos + skip, p.code, device);
        status = cudaGetLastError();
        if (status == cudaSuccess) status = cudaMemcpyAsync(host.data(), device, bytes, cudaMemcpyDeviceToHost, stream);
        if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
        const cudaError_t released = cudaFree(device);
        if (status == cudaSuccess) status = released;
    }
    if (status != cudaSuccess) {
        err = std::string("Spotlight: ") + cudaGetErrorString(status);
        return false;
    }
    std::ofstream file(p.dir / (std::to_string(layer) + ".f32"), std::ios::binary | std::ios::app);
    file.write((const char*) host.data(), bytes);
    file.close();
    if (!file) err = "Spotlight: failed writing attention trace";
    return !!file;
}

}  // namespace maya::ds4::spotlight
