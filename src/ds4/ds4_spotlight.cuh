// Recompute FP32 attention from the live post-RoPE Q and cache. The sink and
// all causal keys participate in normalization; source attribution is offline.
#pragma once

#include "ds4_kernels.cuh"
#include "ds4_numerics.cuh"
#include "ds4_spotlight.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace maya::ds4::spotlight {

constexpr int window = 128, selected = 512, slots = window + selected;
struct Record {
    int32_t start[slots];  // absolute token positions: window, then compressed group starts
    float probability[64][slots];
};
static_assert(sizeof(Record) == 65 * slots * 4);

// Map once per query, before any head reads packed KV. A bad selection is
// never a cache address: mark it separately from padding so capture fails.
__global__ void locate(const int* sel, int stride, int pos, int ratio, Record* out) {
    const int t = blockIdx.x, end = pos + t + 1;
    const int first = max(0, end - window), groups = ratio ? end / ratio : 0;
    for (int j = threadIdx.x; j < slots; j += blockDim.x) {
        int start = -1;
        if (j < window) {
            if (first + j < end) start = first + j;
        } else if (j - window < groups) {
            const int* row = sel + (size_t) t * stride;
            const int k = j - window, id = row[k];
            start = id >= 0 && id < groups ? id * ratio : -2;
            for (int i = 0; i < k; ++i)
                if (row[i] == id) start = -2;
        }
        out[t].start[j] = start;
    }
}

__global__ void readout(const float* q, const uint16_t* ext, int ext_origin, const uint8_t* packed,
                        int ratio, const float* sink, Record* out) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x % 32;
    __shared__ float scores[slots];
    __shared__ float peak, denom;
    for (int j = threadIdx.x / 32; j < slots; j += blockDim.x / 32) {
        const int start = out[t].start[j];
        if (start < 0) continue;
        const uint8_t* row = j < window ? nullptr : packed + (size_t) (start / ratio) * kv_row_bytes(kKvFp4, 512);
        float dot = 0;
        for (int i = lane; i < 512; i += 32) {
            float k;
            if (row) {
                const unsigned nibble = (row[i / 2] >> (4 * (i % 2))) & 15u;
                // E2M1 times 2^-14 has the same exponent and mantissa fields in FP16.
                const unsigned short bits = ((nibble & 8u) << 12) | ((nibble & 7u) << 9);
                k = __half2float(__ushort_as_half(bits)) * (16384.0f * e4m3_value(row[256 + i / 16]));
            } else {
                k = __uint_as_float((unsigned) ext[(ext_origin + start) * 512 + i] << 16);
            }
            dot += q[(t * 64 + h) * 512 + i] * k;
        }
        for (int step = 16; step; step /= 2) dot += __shfl_down_sync(0xffffffffu, dot, step);
        if (!lane) scores[j] = dot * (1.0f / sqrtf(512.0f));
    }
    __syncthreads();
    if (!threadIdx.x) {
        float m = sink[h];
        for (int j = 0; j < slots; ++j)
            if (out[t].start[j] >= 0) m = fmaxf(m, scores[j]);
        float z = expf(sink[h] - m);
        for (int j = 0; j < slots; ++j)
            if (out[t].start[j] >= 0) z += expf(scores[j] - m);
        peak = m;
        denom = z;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < slots; j += blockDim.x)
        out[t].probability[h][j] = out[t].start[j] < 0 ? 0.0f : expf(scores[j] - peak) / denom;
}

inline bool capture(int layer, int ratio, int heads, int dim, int win, long long pos, int count, const AttnRows& ar,
                    const float* q, const uint16_t* ext, const void* packed, const int* sel, int stride,
                    const float* sink, cudaStream_t stream, std::string& err) {
    Probe& p = *active;
    if (layer < 0 || layer >= 40 || heads != 64 || dim != 512 || win != window || ar.tree || ar.lo ||
        ratio != (layer < 2 ? 0 : layer < 20 ? 2 : 1) || pos != p.next[layer] || count <= 0 || count > p.total - pos ||
        (ar.gen ? ar.gen != 1 || ar.win != win || ar.R != ratio || ar.kcap != selected || ar.p0 < 0 ||
                  ar.p0 > pos || ar.t0 != pos - ar.p0 : count > kWin)) {
        err = "Spotlight: need a contiguous, unsharded 1214 prefill without skips";
        return false;
    }
    const int skip = std::max(0, p.query - (int) pos);
    if (skip >= count) {
        p.next[layer] += count;
        return true;
    }
    // ext starts one ring before the chunk, not before the current slab. In
    // token mode each call owns its own ring prefix and explicit row mask.
    const int ext_origin = win - (int) (ar.gen ? ar.p0 : pos);
    const int queries = count - skip;
    const int max_sel = ratio ? std::min(selected, ((int) pos + count) / ratio) : 0;
    if (!q || !ext || !sink || (max_sel && (!sel || !packed || stride < max_sel))) {
        err = "Spotlight: missing or truncated attention inputs";
        return false;
    }
    if (!ar.gen) {
        for (int t = skip; t < count; ++t) {
            const int end = (int) pos + t + 1;
            if (ar.win0[t] != ext_origin + std::max(0, end - win) || ar.nwin[t] != std::min(win, end) ||
                ar.nsel[t] != (ratio ? std::min(selected, end / ratio) : 0)) {
                err = "Spotlight: unsupported attention mask";
                return false;
            }
        }
    }
    std::unique_ptr<Record[]> host(new Record[queries]);
    const size_t bytes = queries * sizeof(Record);
    Record* device = nullptr;
    cudaError_t status = cudaMalloc((void**) &device, bytes);
    if (status == cudaSuccess) {
        locate<<<queries, 256, 0, stream>>>(max_sel ? sel + (size_t) skip * stride : nullptr, stride,
                                           (int) pos + skip, ratio, device);
        status = cudaGetLastError();
        if (status == cudaSuccess) {
            readout<<<dim3(heads, queries), 256, 0, stream>>>(q + (size_t) skip * heads * dim, ext, ext_origin,
                                                            (const uint8_t*) packed, ratio, sink, device);
            status = cudaGetLastError();
        }
        if (status == cudaSuccess) status = cudaMemcpyAsync(host.get(), device, bytes, cudaMemcpyDeviceToHost, stream);
        if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
        const cudaError_t released = cudaFree(device);
        if (status == cudaSuccess) status = released;
    }
    if (status != cudaSuccess) {
        err = std::string("Spotlight: ") + cudaGetErrorString(status);
        return false;
    }
    for (int t = 0; t < queries; ++t) {
        for (int start : host[t].start) {
            if (start < -1) {
                err = "Spotlight: invalid or duplicate compressed selection";
                return false;
            }
        }
    }
    std::ofstream file(p.dir / (std::to_string(layer) + ".sparse"), std::ios::binary | std::ios::app);
    file.write((const char*) host.get(), bytes);
    file.close();
    if (!file) {
        err = "Spotlight: failed writing attention trace";
        return false;
    }
    p.next[layer] += count;
    return true;
}

}  // namespace maya::ds4::spotlight
