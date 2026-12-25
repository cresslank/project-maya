// src/ds4/ds4_rc_state.hpp - pure host state-machine helpers for the DeepSeek engine's recent-slot
// fill lifecycle (strictly bounded active dispatch to eliminate dead queued slots behind
// DS4_RECENT_INFLIGHT=1 without D2D commit overhead or static-swap contention, clean failure
// recovery without slot retirement, global candidate prioritization, and concurrency-aware
// admission scaling) - shared by ds4_model.cu and tests/ds4_rc_state_test.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

enum class RcFillDone {
    kPending = 0,
    kOk = 1,
    kFailed = 2,
};

// Decode the atomic completion word published by rc_loop for a fill of generation `gen` (> 0):
// +gen -> H2D succeeded and target slot holds the full expert; -gen -> H2D failed (published only
// after all recorded member completion events signaled); anything else -> still pending.
inline RcFillDone rc_fill_status(int64_t done_val, unsigned gen) {
    if (gen == 0u) return RcFillDone::kPending;
    if (done_val == (int64_t) gen) return RcFillDone::kOk;
    if (done_val == -(int64_t) gen) return RcFillDone::kFailed;
    return RcFillDone::kPending;
}

// First truly empty, unowned recent slot (zero eviction cost).
inline int rc_pick_empty_slot(const std::vector<int>& rc_exp, const std::vector<int>& rc_fill,
                              const std::vector<int>& rc_land) {
    const int n = (int) rc_exp.size();
    for (int i = 0; i < n; ++i)
        if (rc_fill[(size_t) i] < 0 && rc_land[(size_t) i] < 0 && rc_exp[(size_t) i] < 0) return i;
    return -1;
}

// Choose a recent slot for an actively-dispatched fill: empty slot first; else (when `allow_evict`
// is true) the LRU slot not owned by another fill, a GGUF landing, or a pending static swap source.
// Non-dispatched candidates never call this, keeping their victims mapped and live.
inline int rc_select_slot(const std::vector<int>& rc_exp, const std::vector<int>& rc_fill,
                          const std::vector<int>& rc_land, const std::vector<unsigned>& rc_stamp,
                          bool swap_pending, int sw_in, bool allow_evict) {
    const int empty = rc_pick_empty_slot(rc_exp, rc_fill, rc_land);
    if (empty >= 0 || !allow_evict) return empty;
    int v = -1;
    const int n = (int) rc_exp.size();
    for (int i = 0; i < n; ++i) {
        if (rc_fill[(size_t) i] >= 0 || rc_land[(size_t) i] >= 0) continue;
        if (swap_pending && rc_exp[(size_t) i] == sw_in) continue;
        if (v < 0 || rc_stamp[(size_t) i] < rc_stamp[(size_t) v]) v = i;
    }
    return v;
}

// Bounded adaptive active-dispatch cap per device so rc_tick only unmaps and dispatches as many
// fills as rc_loop actually drains within one forward window behind DS4_RECENT_INFLIGHT=1.
// Prevents multi-tick dead-slot backlogs and host DDR5 DMA contention while preserving full async
// overlap. Quiet ticks (low demand) do not collapse the budget.
inline void rc_update_dev_qmax(int& qmax, int prev_sent, int leftover, int max_cap) {
    if (max_cap <= 0) {
        qmax = 0;
        return;
    }
    const int cap = std::min(32, max_cap);
    const int min_cap = std::min(4, cap);
    if (qmax <= 0) qmax = std::min(16, cap);
    if (leftover > 0) {
        const int drained = std::max(0, prev_sent - leftover);
        qmax = std::clamp(drained, min_cap, cap);
    } else if (prev_sent >= qmax && qmax < cap) {
        qmax = std::min(cap, qmax + 2);
    }
    qmax = std::clamp(qmax, min_cap, cap);
}

// Concurrency-aware admission threshold: under N>1 multi-sequence batching, recent_win ticks span
// 3-4x more tokens than solo N=1 (~24 tokens). When `scale_bump > 0` and `hist_toks > 2 * tok_target`,
// raise the effective need by `scale_bump` so solo N=1 keeps sensitive admission while N=4 avoids
// noise thrashing and host DDR5 DMA contention.
inline int rc_eff_need(int recent_need, int hist_toks, int tok_target, int scale_bump) {
    if (scale_bump <= 0 || tok_target <= 0 || hist_toks <= 2 * tok_target) return recent_need;
    return recent_need + scale_bump;
}

struct RcDispatchCand {
    int layer = 0;
    int expert = 0;
    int uses = 0;
    float heat = 0.0f;
    bool empty_slot = false;
    bool evict_ok = false;
};

// Prioritize candidates globally across layers (preventing early layers from starving late layers
// under a bounded per-device active window): empty-slot fills first, then highest multi-tick miss
// count `uses`, then profile/runtime `heat`, with deterministic (layer, expert) tie-break.
inline void rc_sort_candidates(std::vector<RcDispatchCand>& cands) {
    std::sort(cands.begin(), cands.end(), [](const RcDispatchCand& a, const RcDispatchCand& b) {
        if (a.empty_slot != b.empty_slot) return a.empty_slot > b.empty_slot;
        if (a.uses != b.uses) return a.uses > b.uses;
        if (a.heat != b.heat) return a.heat > b.heat;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
}

}  // namespace maya::ds4
