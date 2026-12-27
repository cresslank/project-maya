// src/ds4/ds4_graph_policy.hpp - Pure-host CUDA graph eligibility, bucket keying, and deterministic
// invalidation state machine for MAYA_DS4_GRAPHS=1 (single-GPU, 2-GPU+ serial pipeline, and TP).
// Shared by src/ds4/ds4_model.cu and tests/ds4_graph_policy_test.cpp (no GPU required).
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::ds4 {

struct GraphGateInput {
    bool env_on = false;
    int n_devs = 1;
    bool par = false;
    bool host_xfer_on = false;
    size_t worker_count = 0;
    int helper_n = 0;
    bool part_link = false;
    bool pool_prof = false;
    bool prof_on = false;
    bool has_dump = false;
    bool hip_exl3 = false;
    bool legacy_exl3 = false;
    bool lane_par = false;
    bool ln_win = false;
    bool ln_zc_nowait = false;
    bool x_early = false;
    bool topk_or_index_check = false;
    bool ablate = false;
    bool sync_decode = false;
};

// Returns nullptr when MAYA_DS4_GRAPHS=1 is eligible for the run; otherwise a concise diagnostic reason.
// Multi-GPU serial pipelines (n_devs > 1 && !par) are eligible whenever device-side mapped-memory flag spins
// (xfer_put / xfer_get via run_dev) are available (i.e. !host_xfer_on and per-device worker threads exist).
inline const char* graph_gate_reject_reason(const GraphGateInput& in) {
    if (!in.env_on) return "disabled";
    if (in.n_devs <= 0) return "no devices";
    if (in.n_devs > 1 && in.host_xfer_on) return "host-side hand-offs (no device flag spins)";
    if (in.n_devs > 1 && in.worker_count != (size_t) in.n_devs) return "no per-device worker threads";
    if (in.helper_n > 0) return "a helper engine";
    if (in.pool_prof) return "DS4_POOL_PROF";
    if (in.prof_on) return "DS4_PROF";
    if (in.has_dump) return "a dump";
    if (in.hip_exl3) return "an EXL3 pack on HIP";
    if (in.legacy_exl3) return "legacy EXL3 decode";
    if (in.lane_par) return "the CPU lane's picks";
    if (in.ln_win) return "the PCIe lane's window streaming (DS4_STREAM_WIN=0 turns it off)";
    if (in.ln_zc_nowait) return "DS4_STREAM_ZC_NOWAIT";
    if (in.x_early) return "DS4_X_EARLY";
    if (in.topk_or_index_check) return "the top-k / indexer checks";
    if (in.ablate) return "ablation";
    if (in.sync_decode) return "DS4_SYNC";
    return nullptr;
}

// Multi-GPU graphed decode windows always capture one independent CUDA graph per device stream via run_dev()
// using device-side mapped-memory flag spins (xfer_put / xfer_get), for both TP (par) and serial pipelines (!par).
inline bool graph_use_dev_threads(int n_devs, bool par) { return par || n_devs > 1; }

inline uint64_t graph_hash_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

inline uint64_t graph_hash_ptr(uint64_t h, const void* p) {
    return graph_hash_mix(h, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
}

inline constexpr uint64_t kGraphHashBasis = 1469598103934665603ull;

// Deterministic invalidation epochs for mutable device state outside a single decode window:
// - kv_vmm_epoch: advances whenever Elastic KV VMM (DS4_KV_ELASTIC=1) grows/shrinks/remaps pages or prefill/vision
//   tail borrowing unmaps/restores slots. Always invalidates cached graphs without counting against kGraphReCap.
// - vram_tab_epoch: advances whenever vram_tab / slot mappings mutate under DS4_GLOBAL_POOL=1 or per-layer caches
//   (dynamic steals, fills, migrations, static swaps, direct tab updates). When invalidate_on_vram_tab is true
//   (default, MAYA_DS4_GRAPHS_VRAM_EPOCH=1), deterministically invalidates cached graphs without disarming.
struct GraphEpochTracker {
    uint64_t kv_vmm_epoch = 0;
    uint64_t vram_tab_epoch = 0;
    uint64_t invalidations_kv = 0;
    uint64_t invalidations_borrow = 0;
    uint64_t invalidations_vram = 0;
    bool invalidate_on_vram_tab = true;

    bool note_kv_vmm_change() {
        ++kv_vmm_epoch;
        ++invalidations_kv;
        return true;
    }

    bool note_borrow_change() {
        ++kv_vmm_epoch;
        ++invalidations_borrow;
        return true;
    }

    bool note_vram_tab_change() {
        ++vram_tab_epoch;
        if (!invalidate_on_vram_tab) return false;
        ++invalidations_vram;
        return true;
    }

    uint64_t effective_vram_epoch() const { return invalidate_on_vram_tab ? vram_tab_epoch : 0ull; }
};

// Complete bucket identity for a captured decode-window CUDA graph.
// Any change to sequence slot, window/batch size, logits row count, draft/verify mode, head-fast mode,
// compressor phase, per-layer host_free mask, Elastic KV VMM epoch, vram_tab epoch, or bound device/host pointers
// produces a distinct bucket key (never replaying a stale graph).
struct GraphBucketKey {
    unsigned seq = 0;
    unsigned T = 0;
    unsigned n_logits = 0;
    bool spec = false;
    bool head_fast = false;
    uint64_t comp_phase = 0;
    uint64_t host_free_hash = 0;
    uint64_t kv_vmm_epoch = 0;
    uint64_t vram_tab_epoch = 0;
    uint64_t ptr_hash = 0;

    bool operator==(const GraphBucketKey& o) const {
        return seq == o.seq && T == o.T && n_logits == o.n_logits && spec == o.spec && head_fast == o.head_fast &&
               comp_phase == o.comp_phase && host_free_hash == o.host_free_hash && kv_vmm_epoch == o.kv_vmm_epoch &&
               vram_tab_epoch == o.vram_tab_epoch && ptr_hash == o.ptr_hash;
    }
    bool operator!=(const GraphBucketKey& o) const { return !(*this == o); }
};

}  // namespace maya::ds4
