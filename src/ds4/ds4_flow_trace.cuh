#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace maya::ds4 {

// One trace per device. Record into the existing streams; never synchronize a
// producer to observe a wait. Reuse events only after the run's workers drain.
class FlowTrace {
    struct Wait {
        cudaEvent_t before, copied, after;
    };
    struct Stage {
        int64_t pos;
        int rows;
        cudaEvent_t ready, end;
        size_t waits;
        int early;
    };
    std::vector<cudaEvent_t> pool, fill;
    std::vector<Wait> waits;
    std::vector<Stage> stages;
    size_t used = 0;
    cudaEvent_t start = nullptr, ready = nullptr;
    int early = 0;

    cudaError_t stamp(cudaEvent_t& event, cudaStream_t stream) {
        if (used == pool.size()) {
            cudaEvent_t e;
            const auto status = cudaEventCreate(&e);
            if (status != cudaSuccess) return status;
            pool.push_back(e);
        }
        event = pool[used++];
        return cudaEventRecord(event, stream);
    }

public:
    ~FlowTrace() {
        for (auto event : pool) cudaEventDestroy(event);
    }
    cudaError_t begin(cudaStream_t stream, size_t slots) {
        used = 0;
        early = 0;
        ready = nullptr;
        stages.clear();
        waits.clear();
        fill.assign(slots, nullptr);
        return stamp(start, stream);
    }
    cudaError_t copied(cudaStream_t stream, size_t slot) { return stamp(fill[slot], stream); }
    cudaError_t before_wait(cudaStream_t stream, size_t slot) {
        // Capture this generation of the ring slot, not its final use in the run.
        waits.push_back({nullptr, fill[slot], nullptr});
        return stamp(waits.back().before, stream);
    }
    cudaError_t after_wait(cudaStream_t stream) { return stamp(waits.back().after, stream); }
    void resident_first() { ++early; }
    cudaError_t input_ready(cudaStream_t stream) { return stamp(ready, stream); }
    cudaError_t finish(cudaStream_t stream, int64_t pos, int rows) {
        stages.push_back({pos, rows, ready, nullptr, waits.size(), early});
        ready = nullptr;
        early = 0;
        return stamp(stages.back().end, stream);
    }
    cudaError_t report(int dev) {
        if (stages.empty()) return cudaSuccess;
        auto status = cudaEventSynchronize(stages.back().end);
        if (status != cudaSuccess) return status;
        auto prev = start;
        size_t first = 0;
        for (const auto& stage : stages) {
            float input = 0, work = 0;
            // A KV-only chunk may have no local trunk layers on the worker.
            const auto boundary = stage.ready ? stage.ready : stage.end;
            status = cudaEventElapsedTime(&input, prev, boundary);
            if (status != cudaSuccess) return status;
            status = cudaEventElapsedTime(&work, boundary, stage.end);
            if (status != cudaSuccess) return status;
            double ring = 0, late = 0;
            size_t count = 0;
            for (size_t j = first; j < stage.waits; ++j) {
                const Wait& w = waits[j];
                float span, lag;
                status = cudaEventElapsedTime(&span, w.before, w.after);
                if (status != cudaSuccess) return status;
                status = cudaEventElapsedTime(&lag, w.before, w.copied);
                if (status != cudaSuccess) return status;
                ring += span;
                if (lag > 0) {
                    late += std::min(lag, span);
                    ++count;
                }
            }
            std::fprintf(stderr, "ds4 flow: dev=%d p0=%lld rows=%d input_ms=%.3f stage_ms=%.3f ring_ms=%.3f "
                                 "late_ms=%.3f waits=%zu late=%zu early=%d\n",
                         dev, (long long) stage.pos, stage.rows, input, work, ring, late, stage.waits - first, count, stage.early);
            first = stage.waits;
            prev = stage.end;
        }
        stages.clear();
        return cudaSuccess;
    }
};

}  // namespace maya::ds4
