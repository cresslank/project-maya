// tests/ds4_global_pool_test.cpp - unit tests for src/ds4/ds4_global_pool.hpp:
// geometry-class planning & zero-waste byte conservation (K=3.0 + K=2.5), shared-spare
// reclamation, slot-domain encoding, global dynamic-pool cross-layer eviction (LRU & SLRU),
// failure recovery without stale publication, cross-layer static swap ownership/locking/rollback,
// smoothed adaptive dispatch floor, and EXL3 prefill lend/return range invariants.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ds4_global_pool.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace maya::ds4;

static void test_slot_domain_encoding() {
    assert(!gp_is_static_slot(-1));
    assert(gp_is_static_slot(0) && gp_is_static_slot(5000));
    assert(!gp_is_static_slot(kGpElBase) && !gp_is_static_slot(kGpDynBase));
    assert(gp_is_elastic_slot(kGpElBase) && gp_is_elastic_slot(kGpElBase + 50));
    assert(!gp_is_elastic_slot(0) && !gp_is_elastic_slot(kGpDynBase));
    assert(gp_is_dyn_slot(kGpDynBase) && gp_is_dyn_slot(kGpDynBase + 1200));
    assert(!gp_is_dyn_slot(kGpElBase));

    // Host copy requirements: static slots have NO RAM copy; CPU/elastic/dyn slots DO.
    assert(gp_needs_host_copy(0, -1, 100));
    assert(!gp_needs_host_copy(0, 0, 100));
    assert(!gp_needs_host_copy(0, 4000, 100));
    assert(gp_needs_host_copy(0, kGpElBase + 3, 100));
    assert(gp_needs_host_copy(0, kGpDynBase + 42, 100));
    // Legacy (gp_cls < 0) unchanged.
    assert(gp_needs_host_copy(-1, -1, 100));
    assert(!gp_needs_host_copy(-1, 99, 100));
    assert(gp_needs_host_copy(-1, 100, 100));
}

static void test_geometry_class_planner_ds41() {
    // Realistic DS4.1 pack: 32 layers at K=3.0 (13,315,584 B) and 8 layers (L18..L25) at K=2.5 (11,103,744 B).
    constexpr size_t kU30 = 13315584ull;
    constexpr size_t kU25 = 11103744ull;
    constexpr int kNL = 40, kNE = 384;
    std::vector<GpLayerSpec> specs;
    for (int il = 0; il < kNL; ++il) {
        const bool is25 = (il >= 18 && il <= 25);
        std::vector<uint32_t> p((size_t) kNE);
        for (int e = 0; e < kNE; ++e) p[(size_t) e] = (uint32_t) (10000000 / (e + 4));
        specs.push_back({il, kNE, is25 ? kU25 : kU30, is25 ? kU25 : kU30, place::shares(p.data(), kNE)});
    }
    const size_t budget = 90400000000ull;   // ~90.4 GB trunk VRAM budget (bailey)
    GpPlanConfig cfg;
    cfg.recent_n = 32;
    cfg.k25_share = 0.50;
    cfg.cost_exp = 1.0;
    cfg.global_swap = true;
    cfg.max_inflight_swaps = 4;
    cfg.lend_need = 2200000000ull;   // ~2.2 GB C=8192 prefill borrow

    const GpPlanResult r = gp_plan_classes(specs, budget, cfg);
    assert(r.ok);
    assert(r.classes.size() == 2);
    assert(r.classes[0].unit == kU30 && r.classes[0].layers.size() == 32);
    assert(r.classes[1].unit == kU25 && r.classes[1].layers.size() == 8);
    // Shared spares: 4 for K=3.0 + 2 for K=2.5 = 6 total (reclaiming 34 slots vs 40 per-layer spares!).
    assert(r.classes[0].spare_n == 4 && r.classes[1].spare_n == 2);
    // K=2.5 dynamic pool kept 50% (128 slots), donating saved ~1.42 GB to K=3.0 (~1130 slots).
    assert(r.classes[1].dyn_n == 128);
    assert(r.classes[0].dyn_n >= 1120 && r.classes[0].dyn_n <= 1140);
    // Lend class backs Dev::tail and holds lend_need comfortably.
    assert(r.lend_cls == 0);
    assert((size_t) r.classes[0].dyn_n * r.classes[0].unit >= cfg.lend_need);
    // Strict budget conservation and >= 1 static slot per layer.
    assert(r.total_bytes <= budget);
    assert(budget - r.total_bytes < kU30);
    int tot_stat = 0;
    for (int il = 0; il < kNL; ++il) {
        assert(r.layer_statics[(size_t) il] >= 1 && r.layer_statics[(size_t) il] < kNE);
        tot_stat += r.layer_statics[(size_t) il];
    }
    // Identical profiles with cost_exp=1.0 give equal static counts across K=3.0 and K=2.5 (no K=2.5 bias).
    assert(r.layer_statics[0] >= r.layer_statics[18] - 1 && r.layer_statics[0] <= r.layer_statics[18] + 1);
    assert(tot_stat + r.classes[0].dyn_n + r.classes[1].dyn_n >= 6950);

    // Budget too small must cleanly return ok=false rather than overflowing.
    const GpPlanResult fail = gp_plan_classes(specs, 1000000000ull, cfg);
    assert(!fail.ok);
}

static void test_dyn_cross_layer_eviction_and_recovery() {
    GpDynState dyn;
    dyn.init(4);
    assert(dyn.count_empty() == 4);

    // Fill slots 0..3 across different layers (L00, L05, L25, L37).
    for (int i = 0; i < 4; ++i) {
        const int s = dyn.select_slot(false, GpEvictPolicy::kSlru, [](int, int) { return false; });
        assert(s == i);
        auto ev = dyn.begin_fill(s, i * 10, 100 + i, (unsigned) (10 + i));
        assert(ev.first == -1 && ev.second == -1);
        int oil = -1, oe = -1;
        assert(dyn.finish_fill(s, RcFillDone::kOk, (unsigned) (20 + i), false, oil, oe));
        assert(oil == i * 10 && oe == 100 + i);
    }
    assert(dyn.count_empty() == 0);
    assert(dyn.select_slot(false, GpEvictPolicy::kSlru, [](int, int) { return false; }) == -1);

    // Touch slot 0 (L00) a second time so uses==2 (SLRU protected: effective score 20+12=32 > slot 1's 21!).
    dyn.uses[0] = 2u;
    // Pure LRU picks slot 0 (stamp 20), whereas SLRU protects slot 0 and picks slot 1 (stamp 21, uses 1).
    assert(dyn.select_slot(true, GpEvictPolicy::kLru, [](int, int) { return false; }) == 0);
    assert(dyn.select_slot(true, GpEvictPolicy::kSlru, [](int, int) { return false; }) == 1);
    std::vector<int> batch;
    dyn.select_victims_batch(3, true, GpEvictPolicy::kLru, [](int, int) { return false; }, batch);
    assert(batch.size() == 3 && batch[0] == 0 && batch[1] == 1 && batch[2] == 2);
    dyn.select_victims_batch(3, true, GpEvictPolicy::kSlru, [](int, int) { return false; }, batch);
    assert(batch.size() == 3 && batch[0] == 1 && batch[1] == 2 && batch[2] == 3);
    assert(dyn.filling_slots.empty());

    // Protected callback (e.g., pending static swap source) skips slot 1 and picks slot 2.
    assert(dyn.select_slot(true, GpEvictPolicy::kSlru, [](int il, int e) { return il == 10 && e == 101; }) == 2);

    // Cross-layer eviction of slot 1 (L10:e101) for hot L00:e200, then simulate H2D failure -> slot 1 recovers empty!
    auto ev = dyn.begin_fill(1, 0, 200, 50u);
    assert(ev.first == 10 && ev.second == 101);
    assert(dyn.is_filling(0, 200));
    assert(dyn.filling_slots.size() == 1 && dyn.filling_slots[0] == 1);
    assert(dyn.exp_layer[1] == -1 && dyn.exp_id[1] == -1);
    // While filling, slot 1 must NEVER be selected again.
    assert(dyn.select_slot(true, GpEvictPolicy::kSlru, [](int, int) { return false; }) == 2);
    // Failed fill must NOT publish stale bytes and makes slot 1 immediately reusable as empty!
    int oil = -1, oe = -1;
    assert(!dyn.finish_fill(1, RcFillDone::kFailed, 55u, false, oil, oe));
    assert(oil == 0 && oe == 200);
    assert(!dyn.is_filling(0, 200));
    assert(dyn.filling_slots.empty());
    assert(dyn.pick_empty() == 1);

    // Already-mapped race guard (promoted by static swap while in flight) drops dynamic publication cleanly.
    dyn.begin_fill(1, 0, 201, 60u);
    assert(!dyn.finish_fill(1, RcFillDone::kOk, 61u, /*already_mapped=*/true, oil, oe));
    assert(dyn.pick_empty() == 1);

    // Lend/return range invariants: borrow last 2 slots (b0 = 2 * stride).
    dyn.pv_n = dyn.compute_lend_pv_n(2000, 1000);
    assert(dyn.pv_n == 2);
    auto lent = dyn.collect_lent_occupied();
    assert(lent.size() == 2);
    assert(lent[0].slot == 2 && lent[0].layer == 20 && lent[0].expert == 102);
    assert(lent[1].slot == 3 && lent[1].layer == 30 && lent[1].expert == 103);
}

static void test_global_static_swap_state() {
    GpStaticState st;
    st.init(6, 40);
    // Layer 0 owns slots 0,1; Layer 25 owns slots 2,3; slots 4,5 are shared spares.
    st.assign_initial(0, 0, 10);
    st.assign_initial(1, 0, 11);
    st.assign_initial(2, 25, 20);
    st.assign_initial(3, 25, 21);
    st.add_spare(4);
    st.add_spare(5);

    auto heat_of = [](int il, int e) -> float {
        if (il == 0 && e == 10) return 50.0f;
        if (il == 0 && e == 11) return 40.0f;
        if (il == 25 && e == 20) return 5.0f;
        if (il == 25 && e == 21) return 2.0f;
        return 0.0f;
    };

    // Globally coldest victim is L25:e21 (heat 2.0) at slot 3 when min_static=1.
    int oil = -1, oe = -1;
    float oh = 0.0f;
    const int vs = st.select_coldest_victim(1, heat_of, oil, oe, oh);
    assert(vs == 3 && oil == 25 && oe == 21 && oh == 2.0f);

    // Reserve cross-layer swap: L00:e99 steals slot from L25:e21 using spare slot 5.
    const int sp = st.reserve_swap(0, 99, 25, 21);
    assert(sp == 5);
    assert(st.is_active_in(0, 99) && st.is_active_out(25, 21));
    // Now L25 has 2 - 1(active_out) == 1 == min_static, so L25:e20 CANNOT be picked as a 2nd victim!
    // Next coldest eligible victim must come from L00 (e11, heat 40.0) at slot 1.
    const int vs2 = st.select_coldest_victim(1, heat_of, oil, oe, oh);
    assert(vs2 == 1 && oil == 0 && oe == 11);

    // Failed swap rolls back cleanly without losing spare slot or altering layer counts.
    st.complete_swap(false, 0, 99, 25, 21, sp, 3);
    assert(!st.is_active_in(0, 99) && !st.is_active_out(25, 21));
    assert(st.layer_count[0] == 2 && st.layer_count[25] == 2);
    assert(st.free_vram.size() == 2);

    // Successful swap transfers slot ownership from L25 -> L00 and recycles old slot 3 as spare.
    const int sp2 = st.reserve_swap(0, 99, 25, 21);
    st.complete_swap(true, 0, 99, 25, 21, sp2, 3);
    assert(st.layer_count[0] == 3 && st.layer_count[25] == 1);
    assert(st.owner_layer[(size_t) sp2] == 0 && st.owner_exp[(size_t) sp2] == 99);
    assert(st.owner_layer[3] == -1 && st.owner_exp[3] == -1);
    assert(st.free_vram.size() == 2 && st.free_vram.back() == 3);
}

static void test_smoothed_qmax_and_eff_need() {
    int q = 0;
    // Initializes at 24 (clamped [6, 48]), smooths down gently on short N=4 rounds instead of collapsing to 4.
    gp_update_dev_qmax(q, 24, 16, 40, 6, 48);
    assert(q == 16);   // (24 + 8) / 2 = 16
    gp_update_dev_qmax(q, 16, 10, 40, 6, 48);
    assert(q == 11);   // (16 + 6) / 2 = 11
    gp_update_dev_qmax(q, 11, 7, 40, 6, 48);
    assert(q == 7);    // (11 + 4) / 2 = 7
    gp_update_dev_qmax(q, 7, 5, 40, 6, 48);
    assert(q == 6);    // floor 6
    // Quiet tick preserves qmax.
    gp_update_dev_qmax(q, 2, 0, 40, 6, 48);
    assert(q == 6);
    // Saturated clean drain grows by +4 up to cap=40.
    gp_update_dev_qmax(q, 6, 0, 40, 6, 48);
    assert(q == 10);

    // Instant N=4 concurrency scaling: bumps on Tick 1 when T >= 8 even if hist_toks is still small.
    assert(gp_eff_need(2, 24, 24, 1, 3) == 2);    // N=1 stays sensitive
    assert(gp_eff_need(2, 24, 24, 1, 12) == 3);   // N=4 bumps immediately on Tick 1
    assert(gp_eff_need(2, 60, 24, 1, 3) == 3);    // sustained multi-seq history still bumps
    assert(gp_eff_need(2, 60, 24, 0, 12) == 2);   // scale_bump=0 leaves threshold unchanged
}

static void test_gp_clamp_swap_mode() {
    assert(gp_clamp_swap_mode(-5) == 1);
    assert(gp_clamp_swap_mode(0) == 1);
    assert(gp_clamp_swap_mode(1) == 1);
    assert(gp_clamp_swap_mode(2) == 2);
    assert(gp_clamp_swap_mode(9) == 2);
}

static void test_v2_dyn_frac_one_and_two_class_invariants() {
    constexpr size_t kU30 = 13315584ull;
    constexpr size_t kU25 = 11103744ull;
    constexpr int kNL = 40, kNE = 384;
    const size_t budget = 90400000000ull;

    // 2-class pack (2.9bpw / 2.70) with dyn_frac=0.35, k25_share=1.0, elastic reserve, and lend_need.
    std::vector<GpLayerSpec> specs2;
    for (int il = 0; il < kNL; ++il) {
        const bool is25 = (il >= 18 && il <= 25);
        std::vector<uint32_t> p((size_t) kNE);
        for (int e = 0; e < kNE; ++e) p[(size_t) e] = (uint32_t) (10000000 / (e + 4));
        specs2.push_back({il, kNE, is25 ? kU25 : kU30, is25 ? kU25 : kU30, place::shares(p.data(), kNE)});
    }
    GpPlanConfig cfg2;
    cfg2.recent_n = 32;
    cfg2.k25_share = 1.0;
    cfg2.dyn_frac = 0.35;
    cfg2.elastic_reserve_bytes = 3800000000ull;
    cfg2.min_static_per_layer = 16;
    cfg2.max_inflight_swaps = 8;
    cfg2.lend_need = 2200000000ull;

    const GpPlanResult r2 = gp_plan_classes(specs2, budget, cfg2);
    assert(r2.ok);
    assert(r2.classes.size() == 2);
    assert(r2.total_bytes <= budget);
    assert(r2.lend_cls == 0);
    assert((size_t) r2.classes[0].dyn_n * r2.classes[0].unit >= cfg2.lend_need);
    const size_t dyn_b2 = (size_t) r2.classes[0].dyn_n * kU30 + (size_t) r2.classes[1].dyn_n * kU25;
    // Dynamic share lands cleanly near 35% of budget, and both classes expand proportionally.
    assert((double) dyn_b2 / (double) budget > 0.33 && (double) dyn_b2 / (double) budget < 0.37);
    assert(r2.classes[1].dyn_n > 256);   // expanded above legacy 32*8=256 cap
    for (int il = 0; il < kNL; ++il) assert(r2.layer_statics[(size_t) il] >= 16 && r2.layer_statics[(size_t) il] < kNE);

    // 1-class pack (2.67_asym / 2.50) with dyn_frac=0.45 and lend_need.
    std::vector<GpLayerSpec> specs1;
    for (int il = 0; il < kNL; ++il) {
        std::vector<uint32_t> p((size_t) kNE);
        for (int e = 0; e < kNE; ++e) p[(size_t) e] = (uint32_t) (10000000 / (e + 4));
        specs1.push_back({il, kNE, kU25, kU25, place::shares(p.data(), kNE)});
    }
    GpPlanConfig cfg1 = cfg2;
    cfg1.dyn_frac = 0.45;
    const GpPlanResult r1 = gp_plan_classes(specs1, budget, cfg1);
    assert(r1.ok);
    assert(r1.classes.size() == 1);
    assert(r1.total_bytes <= budget);
    assert(r1.lend_cls == 0);
    assert((size_t) r1.classes[0].dyn_n * kU25 >= cfg1.lend_need);
    const size_t dyn_b1 = (size_t) r1.classes[0].dyn_n * kU25;
    assert((double) dyn_b1 / (double) budget > 0.43 && (double) dyn_b1 / (double) budget < 0.47);
    for (int il = 0; il < kNL; ++il) assert(r1.layer_statics[(size_t) il] >= 16 && r1.layer_statics[(size_t) il] < kNE);

    // Extreme dyn_frac=0.60 still respects min_static_per_layer + elastic_reserve_bytes without failing.
    GpPlanConfig cfg_hi = cfg1;
    cfg_hi.dyn_frac = 0.60;
    const GpPlanResult r_hi = gp_plan_classes(specs1, budget, cfg_hi);
    assert(r_hi.ok && r_hi.total_bytes <= budget);
    for (int il = 0; il < kNL; ++il) assert(r_hi.layer_statics[(size_t) il] >= 16);

    // Tight elastic reserve with lend_need=0 must clamp safe_max_dyn=0 and return ok=false rather than starving reserve.
    GpPlanConfig cfg_tight = cfg1;
    cfg_tight.lend_need = 0;
    cfg_tight.elastic_reserve_bytes = budget;
    assert(!gp_plan_classes(specs1, budget, cfg_tight).ok);

    // Legacy v1 backward compatibility: dyn_frac=0.0 matches exact v1 k25_share=1.0 split (256 + 1024 = 1280).
    GpPlanConfig cfg_v1;
    cfg_v1.recent_n = 32;
    cfg_v1.k25_share = 1.0;
    cfg_v1.dyn_frac = 0.0;
    cfg_v1.lend_need = 2200000000ull;
    const GpPlanResult rv1 = gp_plan_classes(specs2, budget, cfg_v1);
    assert(rv1.ok);
    assert(rv1.classes[1].dyn_n == 256);
    assert(rv1.classes[0].dyn_n == 1024);
}

static void test_v2_adapt_need_and_warm_qmax() {
    GpAdaptState ad;
    // Starts cold (0.10) -> N=1 stays aggressive (2), N=4 drops to 2 on severe spike (>= 0.068 + 0.018 = 0.086).
    assert(ad.eff_need(0, 2, 24, 24, 1, 3, 0.068f) == 2);    // adapt=0 -> exact v1
    assert(ad.eff_need(0, 2, 24, 24, 1, 12, 0.068f) == 3);   // adapt=0 -> exact v1
    assert(ad.eff_need(1, 2, 24, 24, 1, 3, 0.068f) == 2);    // cold N=1 stays 2
    assert(ad.eff_need(1, 2, 24, 24, 1, 12, 0.068f) == 2);   // severe cold N=4 spike drops to 2
    assert(ad.eff_qmax(1, 24, 10, 3, 0.068f) == 24);         // cold N=1 keeps full qmax

    // Warm up with low miss rate (5.0%): N=1 shifts to conservative NEED=3 and warm_qmax=10; N=4 shifts to NEED=3.
    for (int i = 0; i < 20; ++i) ad.update(36, 720);   // 5.0%
    assert(ad.miss_ema < 0.060f);
    assert(ad.eff_need(1, 2, 24, 24, 1, 3, 0.068f) == 3);    // warm N=1 conservative
    assert(ad.eff_need(1, 2, 24, 24, 1, 12, 0.068f) == 3);   // warm N=4 stays 3
    assert(ad.eff_qmax(1, 24, 10, 3, 0.068f) == 10);         // warm N=1 throttles qmax
    assert(ad.eff_qmax(1, 24, 10, 12, 0.068f) == 24);        // N=4 keeps full qmax
    assert(ad.eff_qmax(0, 24, 10, 3, 0.068f) == 24);         // adapt=0 keeps full qmax

    // Topic-shift miss spike (12.0%) immediately pulls N=1 back to aggressive NEED=2.
    for (int i = 0; i < 5; ++i) ad.update(86, 720);   // ~12%
    assert(ad.miss_ema >= 0.068f);
    assert(ad.eff_need(1, 2, 24, 24, 1, 3, 0.068f) == 2);
}

static void test_v2_hazard_eviction_and_tinylfu_admit() {
    constexpr int kNL = 4, kNE = 16;
    std::vector<uint32_t> prof((size_t) kNL * kNE, 10u);
    // Make L0:e1 globally popular in profile, L1:e2 unpopular.
    prof[0 * kNE + 1] = 5000u;
    prof[1 * kNE + 2] = 10u;

    GpFreqState fq;
    fq.init(kNL, kNE, prof.data(), prof.size());
    assert(fq.active());

    // Simulate 10 ticks: L0:e1 hit every tick (active hot), L2:e3 hit heavily early then quiet (stale burst).
    for (int t = 0; t < 10; ++t) {
        prof[0 * kNE + 1] += 2u;
        if (t < 2) prof[2 * kNE + 3] += 10u;
        fq.tick_from_profile(prof.data(), prof.size());
    }
    // Wait 30 quiet ticks for L2:e3 while L0:e1 keeps ticking occasionally.
    for (int t = 0; t < 30; ++t) {
        if (t % 3 == 0) prof[0 * kNE + 1] += 1u;
        fq.tick_from_profile(prof.data(), prof.size());
    }

    // Active popular L0:e1 must outscore stale burst L2:e3 and cold L1:e2.
    const float sc_hot = fq.hazard_score(0, 1, 20.0f, 100u, 105u);
    const float sc_stale = fq.hazard_score(2, 3, 5.0f, 70u, 105u);
    const float sc_cold = fq.hazard_score(1, 2, 1.0f, 102u, 105u);
    assert(sc_hot > sc_stale);
    assert(sc_hot > sc_cold);

    // Scored batch victim selection picks lowest hazard scores first, skipping protected/filling slots.
    GpDynState dyn;
    dyn.init(4);
    for (int i = 0; i < 4; ++i) {
        dyn.begin_fill(i, i, i + 1, 1u);
        int oil = -1, oe = -1;
        dyn.finish_fill(i, RcFillDone::kOk, (unsigned) (90 + i * 3), false, oil, oe);
    }
    // Slot 0 = (L0, e1) hot, Slot 1 = (L1, e2) cold, Slot 2 = (L2, e3) stale, Slot 3 = (L3, e4) cold-preseed (stamp=0)
    dyn.stamp[3] = 0u;
    std::vector<int> vics;
    dyn.select_victims_batch_scored(
        2, true, [](int, int) { return false; },
        [&](int oil, int oe, unsigned st, uint8_t) {
            const float h = (oil == 0 && oe == 1) ? 20.0f : 1.0f;
            return fq.hazard_score(oil, oe, h, st, 105u);
        },
        vics);
    assert(vics.size() == 2);
    assert(vics[0] == 3);        // unhit preseed (age=500) evicted first
    assert(vics[1] != 0);        // hot L0:e1 protected!

    // TinyLFU admission filter:
    // - Cold L1:e2 trying to evict recently-hit hot L0:e1 (age=5 <= 24) is REJECTED.
    assert(!fq.should_admit(1, 2, 1.0f, 0, 1, 20.0f, 100u, 105u, 24, 1.0f));
    // - Hot L0:e1 trying to evict cold L1:e2 (age=3 <= 24) is ADMITTED.
    assert(fq.should_admit(0, 1, 20.0f, 1, 2, 1.0f, 102u, 105u, 24, 1.0f));
    // - Even cold L1:e2 trying to evict a STALE victim (age=40 > 24) or unhit preseed (stamp=0) is ADMITTED!
    assert(fq.should_admit(1, 2, 1.0f, 0, 1, 20.0f, 65u, 105u, 24, 1.0f));
    assert(fq.should_admit(1, 2, 1.0f, 0, 1, 20.0f, 0u, 105u, 24, 1.0f));
    // - Guard off (admit_age=0) always admits (v1 backward compat).
    assert(fq.should_admit(1, 2, 1.0f, 0, 1, 20.0f, 100u, 105u, 0, 1.0f));
}

static void test_2gpu_mxfp4_per_device_plan_and_isolation() {
    // 2-GPU kdesk DS4.1 Flash MXFP4 geometry: CUDA0 owns L00-L19 (20 layers), CUDA1 owns L20-L39 (20 layers),
    // 384 experts/layer, uniform 18,800,640 B (aligned 256) MXFP4/MXFP4/MXFP4, independent per-GPU elastic KV
    // reserves (~4.1 GB GPU0, ~2.8 GB GPU1), dyn_frac=0.35, kHazard + admit_age=24, cross-layer static swap=2.
    constexpr int kNL_GPU = 20, kNL_TOT = 40, kNE = 384;
    constexpr size_t kMxUnit = 18800640ull;
    constexpr size_t kMxKey = (size_t(39) << 16) | (size_t(39) << 8) | size_t(39);   // MXFP4/MXFP4/MXFP4 type key
    constexpr size_t kBudget0 = 78000000000ull;   // ~78 GB expert budget on GPU 0
    constexpr size_t kBudget1 = 80000000000ull;   // ~80 GB expert budget on GPU 1
    constexpr size_t kElRes0 = 4150000000ull;     // ~4.15 GB unmapped KV + slack + cold pad on GPU 0
    constexpr size_t kElRes1 = 2850000000ull;     // ~2.85 GB unmapped KV + slack + cold pad on GPU 1

    std::vector<GpLayerSpec> specs0, specs1;
    std::vector<uint32_t> prof((size_t) kNL_TOT * kNE, 0u);
    for (int il = 0; il < kNL_TOT; ++il) {
        std::vector<uint32_t> p((size_t) kNE);
        for (int e = 0; e < kNE; ++e) {
            const uint32_t v = (uint32_t) (10000000 / (e + 3 + (il % 5)));
            p[(size_t) e] = v;
            prof[(size_t) il * kNE + (size_t) e] = v;
        }
        GpLayerSpec sp{il, kNE, kMxUnit, kMxKey, place::shares(p.data(), kNE)};
        if (il < kNL_GPU) specs0.push_back(std::move(sp));
        else specs1.push_back(std::move(sp));
    }

    GpPlanConfig cfg0;
    cfg0.recent_n = 32;
    cfg0.dyn_frac = 0.35;
    cfg0.global_swap = true;
    cfg0.max_inflight_swaps = 8;
    cfg0.min_static_per_layer = 16;
    cfg0.elastic_reserve_bytes = kElRes0;

    GpPlanConfig cfg1 = cfg0;
    cfg1.elastic_reserve_bytes = kElRes1;

    const GpPlanResult r0 = gp_plan_classes(specs0, kBudget0, cfg0);
    const GpPlanResult r1 = gp_plan_classes(specs1, kBudget1, cfg1);
    assert(r0.ok && r1.ok);
    assert(r0.classes.size() == 1 && r1.classes.size() == 1);   // uniform MXFP4: 1 zero-padding class per GPU
    assert(r0.total_bytes <= kBudget0 && r1.total_bytes <= kBudget1);
    assert(r0.classes[0].spare_n == 8 && r1.classes[0].spare_n == 8);

    // Dynamic share lands cleanly near 35% of each GPU's independent budget, and static sum leaves full elastic reserve.
    const size_t dyn_b0 = (size_t) r0.classes[0].dyn_n * kMxUnit;
    const size_t dyn_b1 = (size_t) r1.classes[0].dyn_n * kMxUnit;
    assert((double) dyn_b0 / (double) kBudget0 > 0.33 && (double) dyn_b0 / (double) kBudget0 < 0.37);
    assert((double) dyn_b1 / (double) kBudget1 > 0.33 && (double) dyn_b1 / (double) kBudget1 < 0.37);
    size_t st_b0 = 0, st_b1 = 0;
    for (int i = 0; i < kNL_GPU; ++i) {
        assert(r0.layer_statics[(size_t) i] >= 16 && r0.layer_statics[(size_t) i] < kNE);
        assert(r1.layer_statics[(size_t) i] >= 16 && r1.layer_statics[(size_t) i] < kNE);
        st_b0 += (size_t) r0.layer_statics[(size_t) i] * kMxUnit;
        st_b1 += (size_t) r1.layer_statics[(size_t) i] * kMxUnit;
    }
    assert(st_b0 >= (size_t) kNL_GPU * 16 * kMxUnit + kElRes0);
    assert(st_b1 >= (size_t) kNL_GPU * 16 * kMxUnit + kElRes1);

    // Mixed per-role ggml type key separates incompatible MXFP4/IQ layers into distinct classes on the same GPU.
    std::vector<GpLayerSpec> mixed = specs0;
    mixed[0].hl_bytes = (size_t(39) << 16) | (size_t(39) << 8) | size_t(12);   // Q4_K down
    const GpPlanResult rm = gp_plan_classes(mixed, kBudget0, cfg0);
    assert(rm.ok && rm.classes.size() == 2);
    assert(rm.layer_cls[0] != rm.layer_cls[1]);

    // Independent per-GPU static swap pools (class 0 -> L00-L19 on GPU0, class 1 -> L20-L39 on GPU1):
    // cross-layer static swap within a class NEVER selects a victim from the other GPU's layers.
    GpStaticState st0, st1;
    st0.init(8, kNL_TOT);
    st1.init(8, kNL_TOT);
    for (int i = 0; i < 6; ++i) {
        st0.assign_initial(i, i / 3, i);          // L00 (3 slots), L01 (3 slots) on GPU 0
        st1.assign_initial(i, 20 + i / 3, i);     // L20 (3 slots), L21 (3 slots) on GPU 1
    }
    st0.add_spare(6);
    st0.add_spare(7);
    st1.add_spare(6);
    st1.add_spare(7);

    // Give GPU 1's L20:e0 the coldest heat globally (0.1), while GPU 0's coldest is L01:e5 (1.5).
    auto heat = [](int il, int e) -> float {
        if (il == 20 && e == 0) return 0.1f;
        if (il == 1 && e == 5) return 1.5f;
        return 10.0f + (float) e;
    };
    int oil0 = -1, oe0 = -1, oil1 = -1, oe1 = -1;
    float oh0 = 0.0f, oh1 = 0.0f;
    const int vs0 = st0.select_coldest_victim(2, heat, oil0, oe0, oh0);
    const int vs1 = st1.select_coldest_victim(2, heat, oil1, oe1, oh1);
    assert(vs0 == 5 && oil0 == 1 && oe0 == 5 && oil0 < kNL_GPU);
    assert(vs1 == 0 && oil1 == 20 && oe1 == 0 && oil1 >= kNL_GPU);

    // Cross-layer swap on GPU 0 (L00:e99 -> L01:e5) and failure rollback on GPU 1 keep per-GPU invariants intact.
    const int sp0 = st0.reserve_swap(0, 99, oil0, oe0);
    assert(sp0 >= 6);
    assert(st0.is_active_in(0, 99) && st0.is_active_out(1, 5));
    assert(!st1.is_active_in(0, 99));
    st0.complete_swap(true, 0, 99, oil0, oe0, sp0, vs0);
    assert(st0.layer_count[0] == 4 && st0.layer_count[1] == 2);
    assert(st0.free_vram.size() == 2);
    const int sp1 = st1.reserve_swap(21, 88, oil1, oe1);
    assert(sp1 >= 6);
    st1.complete_swap(false, 21, 88, oil1, oe1, sp1, -1);
    assert(st1.layer_count[20] == 3 && st1.layer_count[21] == 3);
    assert(st1.free_vram.size() == 2);

    // 2-GPU kHazard + admit_age=24 over full 40-layer profile + gp_needs_host_copy across static/elastic/dyn/CPU slots.
    GpFreqState fq;
    fq.init(kNL_TOT, kNE, prof.data(), prof.size());
    assert(fq.active());
    for (int t = 0; t < 8; ++t) {
        prof[25 * kNE + 40] += 3u;   // hot expert on GPU 1 (L25)
        fq.tick_from_profile(prof.data(), prof.size());
    }
    assert(fq.hazard_score(25, 40, 15.0f, 50u, 55u) > fq.hazard_score(25, 300, 1.0f, 50u, 55u));
    assert(!fq.should_admit(25, 300, 1.0f, 25, 40, 15.0f, 50u, 55u, 24, 1.0f));   // recent hot GPU1 victim protected
    assert(fq.should_admit(25, 300, 1.0f, 25, 40, 15.0f, 20u, 55u, 24, 1.0f));    // stale GPU1 victim (>24 ticks) admitted

    // gp_needs_host_copy invariants for MXFP4 copy_mode + Track F elastic tail composition:
    // - Static GP slots (< kGpElBase): NO RAM copy needed.
    // - Elastic GP tail slots [kGpElBase, kGpDynBase): MUST get permanent HugeTLB RAM copy!
    // - Dynamic GP slots (>= kGpDynBase) and off-card (-1): MUST get permanent HugeTLB RAM copy!
    // - Legacy non-GP static (< n_slots): NO RAM copy; legacy elastic (>= n_slots) and off-card (-1): MUST get RAM copy!
    assert(!gp_needs_host_copy(0, 0, 100));
    assert(!gp_needs_host_copy(1, 2999, 100));
    assert(gp_needs_host_copy(0, kGpElBase, 100));
    assert(gp_needs_host_copy(1, kGpElBase + 15, 100));
    assert(gp_needs_host_copy(0, kGpDynBase, 100));
    assert(gp_needs_host_copy(1, -1, 100));
    assert(!gp_needs_host_copy(-1, 99, 100));
    assert(gp_needs_host_copy(-1, 100, 100));
    assert(gp_needs_host_copy(-1, -1, 100));
}

int main() {
    test_slot_domain_encoding();
    test_geometry_class_planner_ds41();
    test_dyn_cross_layer_eviction_and_recovery();
    test_global_static_swap_state();
    test_smoothed_qmax_and_eff_need();
    test_gp_clamp_swap_mode();
    test_v2_dyn_frac_one_and_two_class_invariants();
    test_v2_adapt_need_and_warm_qmax();
    test_v2_hazard_eviction_and_tinylfu_admit();
    test_2gpu_mxfp4_per_device_plan_and_isolation();
    std::puts("ds4_global_pool_test: ok");
    return 0;
}
