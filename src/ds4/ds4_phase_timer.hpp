// src/ds4/ds4_phase_timer.hpp - Graph-safe %globaltimer per-phase profiler (opt-in: DS4_PHASE_TIMER=1).
// When DS4_PHASE_TIMER=0 (default), a cached static bool skips every stamp and allocation (zero overhead).
#pragma once

#include "ds4_pdl.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace maya::ds4 {

enum PhaseStampId : int {
    kPhLayerStart = 0,
    kPhAttnEnd    = 1,
    kPhRouteEnd   = 2,
    kPhSharedEnd  = 3,
    kPhGpuMoeEnd  = 4,
    kPhCombineEnd = 5,
    kPhCount      = 6,
};

enum ExtraPhaseId : int {
    kExLmHead = 0,
    kExDraft  = 1,
    kExCount  = 2,
};

static inline __global__ void ds4_phase_stamp_kernel(unsigned long long* out) {
#if defined(__CUDA_ARCH__)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *(volatile unsigned long long*) out = t;
#else
    (void) out;
#endif
}

struct PhaseTimer {
    static constexpr int kMaxLayers = 64;
    static constexpr int kSlots = kMaxLayers * kPhCount + kExCount * 2;
    static constexpr int kBuckets = 3;   // 0: T==1, 1: 2<=T<=6 (solo verify), 2: T>6 (N=4 verify)

    bool on = false;
    int print_every = 200;
    unsigned long long* h_ts = nullptr;
    unsigned long long* d_ts = nullptr;
    int cur_T = 0;
    int cur_layers = 0;
    int steps_recorded = 0;
    bool layer_seen[kMaxLayers] = {};

    // Per bucket [b][phase]: samples in ms
    // 0=attn, 1=route, 2=shared, 3=gpu_moe, 4=wait_combine, 5=layer_total, 6=lm_head, 7=draft
    static constexpr int kMetrics = 8;
    std::array<std::array<std::vector<double>, kMetrics>, kBuckets> samples;
    std::array<int, kBuckets> bucket_steps = {};

    static bool env_on() {
        static const bool v = [] {
            const char* e = std::getenv("DS4_PHASE_TIMER");
            return e != nullptr && std::atoi(e) != 0;
        }();
        return v;
    }

    static int bucket_of(int T) { return T <= 1 ? 0 : (T <= 6 ? 1 : 2); }

    bool init(int dev_id) {
        if (!env_on()) return false;
        if (h_ts != nullptr) return true;
        cudaSetDevice(dev_id);
        void* p = nullptr;
        if (cudaHostAlloc(&p, (size_t) kSlots * sizeof(unsigned long long),
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            std::fprintf(stderr, "ds4: DS4_PHASE_TIMER cudaHostAlloc failed; disabling\n");
            return false;
        }
        unsigned long long* dp = nullptr;
        if (cudaHostGetDevicePointer((void**) &dp, p, 0) != cudaSuccess) {
            cudaFreeHost(p);
            std::fprintf(stderr, "ds4: DS4_PHASE_TIMER cudaHostGetDevicePointer failed; disabling\n");
            return false;
        }
        h_ts = static_cast<unsigned long long*>(p);
        d_ts = dp;
        std::fill_n(h_ts, kSlots, 0ull);
        if (const char* pe = std::getenv("DS4_PHASE_TIMER_EVERY")) print_every = std::max(10, std::atoi(pe));
        on = true;
        std::fprintf(stderr, "ds4: %s phase timer active (DS4_PHASE_TIMER=1, every=%d steps)\n", "%globaltimer", print_every);
        return true;
    }

    void release() {
        if (h_ts != nullptr) {
            if (steps_recorded > 0) print_summary("final");
            cudaFreeHost(h_ts);
            h_ts = nullptr;
            d_ts = nullptr;
        }
        on = false;
    }

    void begin_step(int T) {
        if (!on) return;
        cur_T = T;
        cur_layers = 0;
        std::fill_n(layer_seen, kMaxLayers, false);
    }

    void stamp_layer(int il, PhaseStampId ph, cudaStream_t s) {
        if (!on || il < 0 || il >= kMaxLayers) return;
        layer_seen[il] = true;
        cur_layers = std::max(cur_layers, il + 1);
        if (graphs::t_mode == graphs::Mode::kFill) return;
        ds4_phase_stamp_kernel<<<1, 1, 0, s>>>(d_ts + il * kPhCount + (int) ph);
    }

    void stamp_extra(ExtraPhaseId ex, bool end, cudaStream_t s) {
        if (!on) return;
        if (graphs::t_mode == graphs::Mode::kFill) return;
        const int idx = kMaxLayers * kPhCount + (int) ex * 2 + (end ? 1 : 0);
        ds4_phase_stamp_kernel<<<1, 1, 0, s>>>(d_ts + idx);
    }

    void finish_step(cudaStream_t s) {
        if (!on || cur_layers <= 0) return;
        if (cudaStreamSynchronize(s) != cudaSuccess) return;
        const int b = bucket_of(cur_T);
        double sum[kPhCount] = {};
        bool have_any = false;
        for (int il = 0; il < cur_layers; ++il) {
            if (!layer_seen[il]) continue;
            const unsigned long long* t = h_ts + il * kPhCount;
            if (t[kPhLayerStart] == 0 || t[kPhCombineEnd] <= t[kPhLayerStart]) continue;
            have_any = true;
            auto dt_ms = [](unsigned long long a, unsigned long long z) -> double {
                return (z > a && a > 0) ? (double) (z - a) * 1e-6 : 0.0;
            };
            sum[0] += dt_ms(t[kPhLayerStart], t[kPhAttnEnd]);
            sum[1] += dt_ms(t[kPhAttnEnd], t[kPhRouteEnd]);
            sum[2] += dt_ms(t[kPhRouteEnd], t[kPhSharedEnd]);
            sum[3] += dt_ms(t[kPhSharedEnd], t[kPhGpuMoeEnd]);
            sum[4] += dt_ms(t[kPhGpuMoeEnd], t[kPhCombineEnd]);
            sum[5] += dt_ms(t[kPhLayerStart], t[kPhCombineEnd]);
        }
        if (!have_any) return;
        for (int m = 0; m < 6; ++m) samples[b][m].push_back(sum[m]);
        const unsigned long long* hx = h_ts + kMaxLayers * kPhCount;
        if (hx[1] > hx[0] && hx[0] > 0) samples[b][6].push_back((double) (hx[1] - hx[0]) * 1e-6);
        if (hx[3] > hx[2] && hx[2] > 0) samples[b][7].push_back((double) (hx[3] - hx[2]) * 1e-6);
        ++bucket_steps[b];
        ++steps_recorded;
        if (steps_recorded % print_every == 0) print_summary("periodic");
    }

    static std::pair<double, double> mean_p50(std::vector<double> v) {
        if (v.empty()) return {0.0, 0.0};
        double s = 0.0;
        for (double x : v) s += x;
        std::sort(v.begin(), v.end());
        return {s / (double) v.size(), v[v.size() / 2]};
    }

    void print_summary(const char* tag) const {
        static const char* const kBName[kBuckets] = {"T=1", "T=2..6", "T>6"};
        static const char* const kMName[kMetrics] = {
            "attn_idx", "route", "shared", "gpu_moe", "wait_comb", "layers_tot", "lm_head", "draft"
        };
        std::fprintf(stderr, "ds4: PHASE_TIMER[%s] steps=%d\n", tag, steps_recorded);
        for (int b = 0; b < kBuckets; ++b) {
            if (bucket_steps[b] == 0) continue;
            std::fprintf(stderr, "  [%s n=%d]", kBName[b], bucket_steps[b]);
            for (int m = 0; m < kMetrics; ++m) {
                const auto [mn, p50] = mean_p50(samples[b][m]);
                if (mn > 0.0) std::fprintf(stderr, " %s=%.3f(p50 %.3f)", kMName[m], mn, p50);
            }
            std::fprintf(stderr, " ms\n");
        }
    }
};

}  // namespace maya::ds4
