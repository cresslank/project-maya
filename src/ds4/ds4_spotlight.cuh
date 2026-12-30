// Recompute FP32 attention from the live post-RoPE Q and cache. The sink and
// all causal keys participate in normalization, including non-source tokens.
#pragma once

#include "ds4_kernels.cuh"
#include "ds4_numerics.cuh"
#include "ds4_spotlight.hpp"

#include <algorithm>
#include <cmath>
#include <map>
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

struct HeadWeights {
    float w[64];
};

// Each thread owns one slot. Adjacent threads read adjacent probabilities;
// after the dot product head zero's storage is free for the weighted result.
__global__ void pool_heads(Record* rows, HeadWeights weights) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    Record& row = rows[blockIdx.y];
    if (j >= slots || row.start[j] < 0) return;
    double sum = 0;
    for (int h = 0; h < 64; ++h) sum += (double) weights.w[h] * row.probability[h][j];
    row.probability[0][j] = (float) sum;
}

// One block scatters the small sparse tile in query order. Window slots
// never collide with one another; validated compressed groups are disjoint
// too, but can overlap the window. Separate the two passes with a barrier
// instead of nondeterministic atomic adds. The last cell is an error flag.
__global__ void pool_queries(const Record* rows, int count, int ratio, int prefix, double* mass) {
    const int i = threadIdx.x;
    for (int t = 0; t < count; ++t) {
        const Record& row = rows[t];
        const int start = row.start[window + i];
        const float value = row.probability[0][window + i];
        bool bad = start == -2 || !isfinite(value);
        if (i < window) {
            const int pos = row.start[i];
            const float direct = row.probability[0][i];
            if (pos >= 0 && pos < prefix) mass[pos] += direct;
            bad |= !isfinite(direct);
        }
        if (__syncthreads_or(bad)) {
            if (!i) mass[prefix] = 1;
            return;
        }
        if (start >= 0 && start < prefix) {
            // Split before clipping: a pair straddling the separator awards
            // just half to the prefix, even for prompts inside the window.
            const double share = ratio == 2 ? 0.5 * value : value;
            mass[start] += share;
            if (ratio == 2 && start + 1 < prefix) mass[start + 1] += share;
        }
        __syncthreads();
    }
}

// Bounded per-device workspace, reused by every layer and slab in a query.
// Device workers may enter capture concurrently; end runs after they join.
constexpr int tile = 16;
struct Workspace {
    Record* rows = nullptr;
    double* mass = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t handoff = nullptr;
    bool used = false;
};
static std::map<int, Workspace> devices;
static HeadWeights linear_weights[40];

bool begin_linear(int prefix, int skip, int query, const float* weights, std::string& err,
                  const std::vector<int>& gpus) {
    if (active) {
        err = "Spotlight: another capture is active";
        return false;
    }
    constexpr int limit = 1 << 20;
    if (!weights || prefix < 1 || prefix > limit || query < 1 || query > 128 ||
        skip < 0 || skip > limit - prefix - query) {
        err = "Spotlight: invalid prefix, query range or head weights";
        return false;
    }
    for (auto& layer : linear_weights) {
        for (float& w : layer.w) {
            w = *weights++;
            if (!std::isfinite(w)) {
                err = "Spotlight: non-finite head weight";
                return false;
            }
        }
    }
    // Allocate before the layer threads start: cudaMalloc can drain a device
    // whose stream is already waiting on a different GPU's layer handoff.
    int previous = 0, count = 0;
    cudaError_t status = cudaGetDevice(&previous);
    if (status == cudaSuccess) status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        err = cudaGetErrorString(status);
        return false;
    }
    const int capacity = std::min(tile, query);
    for (int device = 0; device < count; ++device) {
        if (!gpus.empty() && std::find(gpus.begin(), gpus.end(), device) == gpus.end()) continue;
        Workspace& ws = devices[device];
        status = cudaSetDevice(device);
        if (status != cudaSuccess) break;
        status = cudaMalloc((void**) &ws.rows, capacity * sizeof(Record) + (prefix + 1) * sizeof(double));
        if (status != cudaSuccess) break;
        ws.mass = reinterpret_cast<double*>(ws.rows + capacity);
        status = cudaEventCreateWithFlags(&ws.handoff, cudaEventDisableTiming);
        if (status != cudaSuccess) break;
    }
    const auto restored = cudaSetDevice(previous);
    if (status == cudaSuccess) status = restored;
    if (status != cudaSuccess) {
        err = cudaGetErrorString(status);
        for (const auto& [device, ws] : devices) {
            if (cudaSetDevice(device) != cudaSuccess) continue;
            if (ws.handoff) cudaEventDestroy(ws.handoff);
            if (ws.rows) cudaFree(ws.rows);
        }
        devices.clear();
        cudaSetDevice(previous);
        return false;
    }
    static Probe p;
    p.prefix = prefix;
    p.query = prefix + skip;
    p.total = p.query + query;
    for (int& n : p.next) n = prefix;
    active = &p;
    return true;
}

static cudaError_t linear_capture(int layer, int ratio, int pos, int count, const float* q, const uint16_t* ext,
                                  int origin, const uint8_t* packed, const int* sel, int stride, const float* sink,
                                  cudaStream_t stream) {
    int device;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    // The map is immutable during dispatch. Each device has one submitting thread.
    auto it = devices.find(device);
    if (it == devices.end()) return cudaErrorInvalidValue;
    Workspace& ws = it->second;
    const int prefix = active->prefix;
    const int capacity = std::min(tile, active->total - active->query);
    if (!ws.used) {
        ws.stream = stream;
        ws.used = true;
        status = cudaMemsetAsync(ws.mass, 0, (prefix + 1) * sizeof(double), stream);
    } else if (ws.stream != stream) {
        status = cudaEventRecord(ws.handoff, ws.stream);
        if (status != cudaSuccess) return status;
        status = cudaStreamWaitEvent(stream, ws.handoff, 0);
        if (status != cudaSuccess) return status;
        ws.stream = stream;
    }
    for (int t = 0; t < count && status == cudaSuccess; t += capacity) {
        const int n = std::min(capacity, count - t);
        locate<<<n, 256, 0, stream>>>(sel ? sel + (size_t) t * stride : nullptr, stride, pos + t, ratio, ws.rows);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        readout<<<dim3(64, n), 256, 0, stream>>>(q + (size_t) t * 64 * 512, ext, origin, packed, ratio, sink, ws.rows);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        pool_heads<<<dim3((slots + 127) / 128, n), 128, 0, stream>>>(ws.rows, linear_weights[layer]);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        pool_queries<<<1, selected, 0, stream>>>(ws.rows, n, ratio, prefix, ws.mass);
        status = cudaGetLastError();
    }
    return status;
}

bool end_linear(std::vector<float>& output, std::string& err) {
    output.clear();
    if (!active || !active->prefix) {
        err = "Spotlight: no linear capture is active";
        return false;
    }
    const Probe& p = *active;
    active = nullptr;
    bool ok = true;
    for (int n : p.next) {
        if (n != p.total) {
            err = "Spotlight: incomplete linear capture";
            ok = false;
            break;
        }
    }
    auto check = [&](cudaError_t status) {
        if (status == cudaSuccess) return true;
        if (ok) err = std::string("Spotlight: ") + cudaGetErrorString(status);
        ok = false;
        return false;
    };
    int previous;
    const bool restore = check(cudaGetDevice(&previous));
    std::vector<double> sums, part;
    if (ok) sums.resize(p.prefix + 1);
    bool first = true;
    for (auto& [device, ws] : devices) {
        if (!ws.rows || !check(cudaSetDevice(device))) continue;
        check(cudaEventDestroy(ws.handoff));
        if (ws.used && ok && check(cudaStreamSynchronize(ws.stream))) {
            // Merge devices in ordinal order, without copying any head rows.
            if (!first) part.resize(sums.size());
            double* dst = first ? sums.data() : part.data();
            first = false;
            if (check(cudaMemcpy(dst, ws.mass, sums.size() * sizeof(double), cudaMemcpyDeviceToHost))) {
                if (dst[p.prefix]) {
                    err = "Spotlight: invalid selection or non-finite attention";
                    ok = false;
                } else if (!part.empty()) {
                    for (int i = 0; i < p.prefix; ++i) sums[i] += part[i];
                }
            }
        }
        check(cudaFree(ws.rows));
    }
    devices.clear();
    if (restore) check(cudaSetDevice(previous));
    if (!ok) return false;
    output.resize(p.prefix);
    for (int i = 0; i < p.prefix; ++i) {
        output[i] = (float) (sums[i] / (p.total - p.query));
        if (!std::isfinite(output[i])) {
            output.clear();
            err = "Spotlight: non-finite token mass";
            return false;
        }
    }
    return true;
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
    if (p.prefix) {
        const auto status = linear_capture(layer, ratio, (int) pos + skip, queries, q + (size_t) skip * heads * dim,
                                           ext, ext_origin, (const uint8_t*) packed,
                                           max_sel ? sel + (size_t) skip * stride : nullptr, stride, sink, stream);
        if (status != cudaSuccess) {
            err = std::string("Spotlight: ") + cudaGetErrorString(status);
            return false;
        }
        p.next[layer] += count;
        return true;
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
