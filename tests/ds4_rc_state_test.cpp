// tests/ds4_rc_state_test.cpp - state-machine invariant tests for src/ds4/ds4_rc_state.hpp:
// bounded active dispatch preventing dead queued slots, clean failure recovery without slot
// retirement or stale publication, protected slot invariants (rc_fill/rc_land/sw_in), adaptive
// per-device active cap convergence, concurrency-aware need scaling, and global priority ordering.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ds4_rc_state.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace maya::ds4;

static void test_bounded_dispatch_and_zero_dead_queue() {
    // Simulate a burst of 80 candidates across 40 layers when active cap is 8:
    // only the top 8 candidates are dispatched (unmapping <= 8 slots across 40 layers), while the
    // other 72 candidates leave ALL their victim slots 100% mapped and live.
    constexpr int kLayers = 40, kRcN = 4, kCap = 8;
    std::vector<std::vector<int>> rc_exp(kLayers, {0, 1, 2, 3});
    std::vector<std::vector<int>> rc_fill(kLayers, std::vector<int>(kRcN, -1));
    std::vector<std::vector<int>> rc_land(kLayers, std::vector<int>(kRcN, -1));
    std::vector<std::vector<unsigned>> rc_stamp(kLayers, {10u, 20u, 30u, 40u});

    std::vector<RcDispatchCand> cands;
    for (int l = 0; l < kLayers; ++l) {
        cands.push_back({l, 100, 2 + (l % 4), (float) l, false, true});
        cands.push_back({l, 101, 2 + ((l + 1) % 4), (float) l * 0.5f, false, true});
    }
    rc_sort_candidates(cands);
    int inflight = 0, dead_slots = 0;
    for (const RcDispatchCand& cd : cands) {
        if (inflight >= kCap) break;
        const int v = rc_select_slot(rc_exp[(size_t) cd.layer], rc_fill[(size_t) cd.layer],
                                     rc_land[(size_t) cd.layer], rc_stamp[(size_t) cd.layer],
                                     false, -1, cd.evict_ok);
        assert(v >= 0);
        if (rc_exp[(size_t) cd.layer][(size_t) v] >= 0) {
            rc_exp[(size_t) cd.layer][(size_t) v] = -1;
            ++dead_slots;
        }
        rc_fill[(size_t) cd.layer][(size_t) v] = cd.expert;
        ++inflight;
    }
    assert(inflight == kCap);
    assert(dead_slots == kCap);
    // Verify the remaining 152 of 160 recent slots stayed 100% live and mapped (never queued dead).
    int live = 0;
    for (int l = 0; l < kLayers; ++l)
        for (int i = 0; i < kRcN; ++i)
            if (rc_exp[(size_t) l][(size_t) i] >= 0) ++live;
    assert(live == kLayers * kRcN - kCap);
    // Highest priority (uses==5) layers were served first rather than only layers 0..3.
    assert(cands[0].uses == 5 && cands[0].layer == 39);
}

static void test_failure_recovery_and_protected_slots() {
    std::vector<int> rc_exp = {2, 4, 5};
    std::vector<int> rc_fill = {-1, -1, -1};
    std::vector<int> rc_land = {-1, -1, -1};
    std::vector<unsigned> rc_stamp = {5u, 6u, 7u};

    // Pending, succeeded (+gen), and failed (-gen) completion decoding.
    assert(rc_fill_status(0, 42u) == RcFillDone::kPending);
    assert(rc_fill_status(41, 42u) == RcFillDone::kPending);
    assert(rc_fill_status(42, 42u) == RcFillDone::kOk);
    assert(rc_fill_status(-42, 42u) == RcFillDone::kFailed);
    assert(rc_fill_status(0, 0u) == RcFillDone::kPending);

    // Failed fill clears rc_fill without publishing stale expert and makes the empty slot reusable.
    rc_exp[0] = -1;
    rc_fill[0] = 9;
    assert(rc_fill_status(-80, 80u) == RcFillDone::kFailed);
    rc_fill[0] = -1;
    assert(rc_pick_empty_slot(rc_exp, rc_fill, rc_land) == 0);

    // Protected slots: rc_fill, rc_land, and swap source must never be evicted.
    rc_exp = {2, 4, 5};
    rc_fill = {10, -1, -1};
    rc_land = {-1, 11, -1};
    assert(rc_select_slot(rc_exp, rc_fill, rc_land, rc_stamp, true, /*sw_in=*/5, true) == -1);
    assert(rc_select_slot(rc_exp, rc_fill, rc_land, rc_stamp, false, -1, true) == 2);
    // When allow_evict is false and no empty slot exists, refuse eviction.
    assert(rc_select_slot(rc_exp, rc_fill, rc_land, rc_stamp, false, -1, false) == -1);
}

static void test_adaptive_qmax_and_need_scale() {
    int qmax = 0;
    // Initial cap starts at min(16, 40) = 16; saturated tick (sent 16, 6 left -> drained 10) tightens to 10!
    rc_update_dev_qmax(qmax, 16, 6, 40);
    assert(qmax == 10);
    // Quiet tick (sent 3, 0 leftover) MUST NOT shrink qmax!
    rc_update_dev_qmax(qmax, 3, 0, 40);
    assert(qmax == 10);
    // Saturated clean drain (sent 10, 0 leftover) gently probes up by +2 to 12.
    rc_update_dev_qmax(qmax, 10, 0, 40);
    assert(qmax == 12);
    // Heavy stall clamps at floor min(4, cap).
    rc_update_dev_qmax(qmax, 12, 12, 40);
    assert(qmax == 4);
    // Hard ceiling at 32 even on 40-layer device.
    qmax = 31;
    rc_update_dev_qmax(qmax, 31, 0, 40);
    assert(qmax == 32);

    // Concurrency-aware need scaling.
    assert(rc_eff_need(2, 24, 24, 1) == 2);
    assert(rc_eff_need(2, 48, 24, 1) == 2);
    assert(rc_eff_need(2, 49, 24, 1) == 3);
    assert(rc_eff_need(2, 96, 24, 0) == 2);
    assert(rc_eff_need(3, 96, 24, 0) == 3);
    assert(rc_eff_need(3, 96, 24, 1) == 4);

    // Empty-slot priority ahead of evicting fills.
    std::vector<RcDispatchCand> cands = {
        {0, 10, 5, 9.0f, false, true},
        {35, 1, 1, 0.1f, true, false},
        {10, 8, 5, 9.0f, false, true},
    };
    rc_sort_candidates(cands);
    assert(cands[0].layer == 35 && cands[0].empty_slot);
    assert(cands[1].layer == 0 && cands[2].layer == 10);
}

int main() {
    test_bounded_dispatch_and_zero_dead_queue();
    test_failure_recovery_and_protected_slots();
    test_adaptive_qmax_and_need_scale();
    std::puts("ds4_rc_state_test: ok");
    return 0;
}
