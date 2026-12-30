#pragma once

#include "ds4_authority.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <utility>
#include <vector>

#if !defined(MAYA_USE_HIP)
#include <cuda_fp16.h>
#endif
#include <cuda_runtime.h>

namespace maya::ds4::authority {

enum Projection { Wqa, Wkv, Wob, Gate, Up, Down, Count };
constexpr int rank = 16, layers = 40;
struct Shape { int in, out; };
constexpr Shape shapes[Count] = {{5120, 1280}, {5120, 512}, {8192, 5120},
                                 {5120, 2304}, {5120, 2304}, {2304, 5120}};
constexpr int offset(int proj) {
    int words = 0;
    for (int i = 0; i < proj; ++i) words += (shapes[i].in + shapes[i].out) * rank;
    return words;
}

// The CLI finishes all prefill workers before complete(). Each layer has a single owner.
struct Prompt {
    int tokens = 0;
    int covered[layers][Count] = {};
    std::vector<std::pair<int, int>> spans;
    std::unique_ptr<uint16_t[]> weights;
};
static Prompt prompt;
static bool active() { return prompt.tokens != 0; }

static bool parse_spans(Prompt& p, const char* text) {
    if (std::strcmp(text, "none") == 0) return true;
    const char* end = text + std::strlen(text);
    int last = 0;
    while (text < end) {
        int a, b;
        auto start = std::from_chars(text, end, a);
        if (start.ec != std::errc{} || start.ptr == end || *start.ptr != ':' || a < last) return false;
        auto stop = std::from_chars(start.ptr + 1, end, b);
        if (stop.ec != std::errc{} || b <= a || b > p.tokens) return false;
        p.spans.emplace_back(a, b);
        if (stop.ptr == end) return true;
        if (*stop.ptr != ',') return false;
        last = b;
        text = stop.ptr + 1;
    }
    return false;
}

bool init(int prompt_tokens, std::string& err) {
#if defined(MAYA_USE_HIP)
    err = "Authority requires CUDA";
    return false;
#else
    const char* file = std::getenv("MAYA_DS4_AUTHORITY");
    const char* spans = std::getenv("MAYA_DS4_AUTHORITY_SPANS");
    Prompt p;
    p.tokens = prompt_tokens;
    if (active() || !file || !*file || !spans || prompt_tokens <= 0 || !parse_spans(p, spans)) {
        err = "Authority requires a fresh prompt, a pack and sorted non-overlapping start:end spans or none";
        return false;
    }
    constexpr size_t words = layers * offset(Count);
    std::ifstream in(file, std::ios::binary);
    char header[16];
    if (!in.read(header, sizeof(header)) || std::memcmp(header, "MAYA-AUTHORITY1\n", sizeof(header))) {
        err = "cannot open Authority pack or invalid header";
        return false;
    }
    p.weights.reset(new uint16_t[words]);
    if (!in.read(reinterpret_cast<char*>(p.weights.get()), words * sizeof(uint16_t)) || in.peek() != EOF) {
        err = "wrong Authority pack length";
        return false;
    }
    // Corruption / layout check for pack_authority.py's exact BF16 export, not authentication.
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < words; ++i) hash = (hash ^ p.weights[i]) * 1099511628211ULL;
    if (hash != 0x65f6231db35e8486ULL) {
        err = "wrong Authority pack fingerprint";
        return false;
    }
    prompt = std::move(p);
    return true;
#endif
}

bool complete(std::string& err) {
    bool ok = active();
    for (auto& layer : prompt.covered)
        for (int n : layer) ok = ok && n == prompt.tokens;
    prompt = Prompt{};
    if (!ok) err = "Authority requires full chunked prefill of every prompt token and layer";
    return ok;
}

static bool check_chunk(int layer, int64_t pos, int rows, bool supported, size_t scratch, std::string& err) {
    if (!supported || layer < 0 || layer >= layers || pos < 0 || rows <= 0 || pos > prompt.tokens - rows ||
        scratch < (shapes[Wob].in + shapes[Wob].out) * rank) {
        err = "Authority requires a single 1214 sequence, unsplit projections and full prompt chunks";
        return false;
    }
    return true;
}

#if !defined(MAYA_USE_HIP)
// One block per selected row. Maya's GEMM input is FP16; both factors are BF16,
// row-major [in,16] and [16,out]. Accumulate y += (x A) B in FP32 (alpha/r = 1).
static __global__ void add_rows(const __half* x, float* y, const uint16_t* a, int in, int out) {
    __shared__ float partial[256];
    const int t = threadIdx.x;
    x += (size_t) blockIdx.x * in;
    y += (size_t) blockIdx.x * out;
    float sum = 0.0f;
    for (int i = t / rank; i < in; i += 256 / rank)
        sum += __half2float(x[i]) * __uint_as_float(unsigned(a[i * rank + t % rank]) << 16);
    partial[t] = sum;
    __syncthreads();
    for (int step = 128; step >= rank; step /= 2) {
        if (t < step) partial[t] += partial[t + step];
        __syncthreads();
    }
    const uint16_t* b = a + in * rank;
    for (int j = t; j < out; j += 256) {
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) delta += partial[r] * __uint_as_float(unsigned(b[r * out + j]) << 16);
        y[j] += delta;
    }
}
#endif

static bool apply(int layer, Projection proj, int64_t pos, int rows, const uint16_t* x, float* y,
                  uint16_t* scratch, cudaStream_t stream, std::string& err) {
#if defined(MAYA_USE_HIP)
    err = "Authority requires CUDA";
    return false;
#else
    int& covered = prompt.covered[layer][proj];
    if (pos != covered || rows > prompt.tokens - covered) {
        err = "Authority received non-contiguous projection rows";
        return false;
    }
    covered += rows;
    const Shape shape = shapes[proj];
    bool staged = false;
    for (const auto& span : prompt.spans) {
        if (span.first >= covered) break;
        if (span.second <= pos) continue;
        if (!staged) {
            // Same stream as the base GEMM; its reconstruction scratch is now free.
            const auto* weights = prompt.weights.get() + layer * offset(Count) + offset(proj);
            const size_t bytes = (shape.in + shape.out) * rank * sizeof(uint16_t);
            auto status = cudaMemcpyAsync(scratch, weights, bytes, cudaMemcpyHostToDevice, stream);
            if (status != cudaSuccess) {
                err = std::string("Authority transfer: ") + cudaGetErrorString(status);
                return false;
            }
            staged = true;
        }
        const int first = std::max(span.first, (int) pos);
        const int count = std::min(span.second, covered) - first;
        const size_t row = first - pos;
        add_rows<<<count, 256, 0, stream>>>(reinterpret_cast<const __half*>(x) + row * shape.in,
                                           y + row * shape.out, scratch, shape.in, shape.out);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) {
            err = std::string("Authority projection: ") + cudaGetErrorString(status);
            return false;
        }
    }
    return true;
#endif
}

}  // namespace maya::ds4::authority
