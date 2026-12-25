// src/ds4/ds4_global_pool.hpp - pure host planner and state machines for DS4_GLOBAL_POOL=1
// (opt-in global layer-unpinned VRAM expert pool per geometry class, zero-padding cross-layer
// dynamic cache with LRU/SLRU eviction, cross-layer static swap with shared per-class spares,
// smoothed adaptive dispatch, and EXL3 prefill lend/return invariants) - shared by ds4_model.cu
// and tests/ds4_global_pool_test.cpp.
#pragma once

#include "ds4_place.hpp"
#include "ds4_rc_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace maya::ds4 {

// Non-overlapping slot-index domains for global-pool-managed trunk layers (l.gp_cls >= 0):
//   slot < 0                        : CPU lane only
//   0 <= slot < kGpElBase           : global static arena slot `slot` in class c.st_base (no RAM copy)
//   kGpElBase <= slot < kGpDynBase  : elastic VMM tail slot `slot - kGpElBase` in l.el_base (has RAM copy)
//   slot >= kGpDynBase              : global dynamic pool slot `slot - kGpDynBase` in class c.gp_base (has RAM copy)
inline constexpr int kGpElBase = 1 << 19;
inline constexpr int kGpDynBase = 1 << 20;

inline bool gp_is_static_slot(int sl) { return sl >= 0 && sl < kGpElBase; }
inline bool gp_is_elastic_slot(int sl) { return sl >= kGpElBase && sl < kGpDynBase; }
inline bool gp_is_dyn_slot(int sl) { return sl >= kGpDynBase; }

inline bool gp_needs_host_copy(int gp_cls, int sl, int n_slots) {
    if (sl < 0) return true;
    return gp_cls >= 0 ? sl >= kGpElBase : sl >= n_slots;
}

enum class GpEvictPolicy : int {
    kLru = 0,
    kSlru = 1,
};

// DS4_GLOBAL_POOL=1 only supports shared-spare swap modes: 1 (shared-local) and 2 (shared-cross).
// Legacy per-layer mode (0) is unsupported under global pool (Layers 1..39 hold global static slots
// >= l.n_slots and cache_queue legacy scan omits gp.dyn.is_filling).
inline int gp_clamp_swap_mode(int raw) { return std::clamp(raw, 1, 2); }

struct GpLayerSpec {
    int il = 0;
    int n_exp = 0;
    size_t unit = 0;        // 256-aligned VRAM slot bytes
    size_t hl_bytes = 0;    // CPU-lane host part bytes (NH==1)
    std::vector<double> share;   // place::shares(), largest first
};

struct GpPlanConfig {
    int recent_n = 32;
    double k25_share = 0.50;    // fraction of nominal dynamic slots kept by smaller-unit classes
    int extra_carve = 0;        // optional extra static slots shifted into dynamic pool
    double cost_exp = 1.0;      // CPU-miss-cost exponent (1.0 equalizes ms/byte across K=2.5/K=3.0)
    bool global_swap = true;    // shared per-class spares + cross-layer static swap
    int max_inflight_swaps = 4; // cap on shared spares per class
    size_t lend_need = 0;       // bytes needed by MAYA_DS4_EXL3_LEND (0 if lend off)
};

struct GpClassPlan {
    size_t unit = 0;
    size_t hl_bytes = 0;
    std::vector<int> layers;   // indices into GpLayerSpec (not layer ids)
    int dyn_n = 0;             // dynamic global pool slots
    int spare_n = 0;           // shared static swap spare slots
    int static_sum = 0;        // sum of static slots across layers in this class
};

struct GpPlanResult {
    bool ok = false;
    std::vector<GpClassPlan> classes;
    std::vector<int> layer_cls;      // spec idx -> class idx
    std::vector<int> layer_statics;  // spec idx -> static VRAM slots
    int lend_cls = -1;               // class whose dynamic arena backs Dev::tail (-1 if none)
    size_t total_bytes = 0;
};

// Plan geometry-class static + shared-spare + global-dynamic budgets within `budget_bytes`.
// Zero byte padding inside every class; preserves >= 1 static slot per layer and guarantees
// `lend_cls` dynamic bytes >= `cfg.lend_need` when `cfg.lend_need > 0`.
inline GpPlanResult gp_plan_classes(const std::vector<GpLayerSpec>& specs, size_t budget_bytes,
                                    const GpPlanConfig& cfg) {
    GpPlanResult res;
    if (specs.empty() || cfg.recent_n <= 0 || budget_bytes == 0) return res;
    res.layer_cls.assign(specs.size(), -1);
    res.layer_statics.assign(specs.size(), 0);

    // Group layers by exact (unit, hl_bytes); order largest unit first so class 0 is K=3.0.
    std::vector<std::pair<size_t, size_t>> keys;
    for (const GpLayerSpec& sp : specs) {
        if (sp.unit == 0 || sp.n_exp < 2) return res;
        const std::pair<size_t, size_t> k{sp.unit, sp.hl_bytes};
        if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second;
    });

    res.classes.resize(keys.size());
    for (size_t c = 0; c < keys.size(); ++c) {
        res.classes[c].unit = keys[c].first;
        res.classes[c].hl_bytes = keys[c].second;
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        const std::pair<size_t, size_t> k{specs[i].unit, specs[i].hl_bytes};
        const size_t c = (size_t) (std::find(keys.begin(), keys.end(), k) - keys.begin());
        res.layer_cls[i] = (int) c;
        res.classes[c].layers.push_back((int) i);
    }

    // Total nominal dynamic bytes = sum_l recent_n * unit(l) + optional extra_carve * max_unit.
    size_t nominal_dyn_bytes = 0;
    for (const GpLayerSpec& sp : specs) nominal_dyn_bytes += (size_t) cfg.recent_n * sp.unit;
    if (cfg.extra_carve > 0) nominal_dyn_bytes += (size_t) cfg.extra_carve * res.classes[0].unit;

    // Split dynamic bytes across classes: smaller-unit classes keep k25_share of their nominal slots
    // (floor 32 slots, or 4 * n_layers if smaller), donating the saved bytes to class 0 (max unit).
    const double k25_sh = std::clamp(cfg.k25_share, 0.1, 1.0);
    size_t non_primary_dyn_bytes = 0;
    for (size_t c = 1; c < res.classes.size(); ++c) {
        const int nl_c = (int) res.classes[c].layers.size();
        const int nom = nl_c * cfg.recent_n;
        const int floor_c = std::min(nom, std::max(32, nl_c * 4));
        const int want = std::max(floor_c, (int) std::llround((double) nom * k25_sh));
        res.classes[c].dyn_n = std::clamp(want, floor_c, nom);
        non_primary_dyn_bytes += (size_t) res.classes[c].dyn_n * res.classes[c].unit;
    }
    const size_t primary_dyn_bytes =
        nominal_dyn_bytes > non_primary_dyn_bytes ? nominal_dyn_bytes - non_primary_dyn_bytes : 0;
    res.classes[0].dyn_n = std::max(1, (int) (primary_dyn_bytes / res.classes[0].unit));

    // Shared spares per class: cap at max_inflight_swaps (2 for smaller classes, 4 for primary) when
    // global_swap is enabled, otherwise 1 per layer.
    size_t spare_bytes = 0;
    for (size_t c = 0; c < res.classes.size(); ++c) {
        const int nl_c = (int) res.classes[c].layers.size();
        if (cfg.global_swap) {
            const int cap_c = c == 0 ? std::max(2, cfg.max_inflight_swaps) : std::max(1, std::min(2, cfg.max_inflight_swaps));
            res.classes[c].spare_n = std::min(nl_c, cap_c);
        } else {
            res.classes[c].spare_n = nl_c;
        }
        spare_bytes += (size_t) res.classes[c].spare_n * res.classes[c].unit;
    }

    // Ensure EXL3 lend fits inside the largest-byte dynamic pool (class 0).
    if (cfg.lend_need > 0) {
        int best_c = 0;
        for (size_t c = 1; c < res.classes.size(); ++c)
            if ((size_t) res.classes[c].dyn_n * res.classes[c].unit >
                (size_t) res.classes[(size_t) best_c].dyn_n * res.classes[(size_t) best_c].unit)
                best_c = (int) c;
        const int min_lend_slots = (int) ((cfg.lend_need + res.classes[(size_t) best_c].unit - 1) /
                                          res.classes[(size_t) best_c].unit);
        if (res.classes[(size_t) best_c].dyn_n < min_lend_slots) res.classes[(size_t) best_c].dyn_n = min_lend_slots;
        res.lend_cls = best_c;
    }

    size_t dyn_bytes = 0;
    for (const GpClassPlan& cp : res.classes) dyn_bytes += (size_t) cp.dyn_n * cp.unit;
    size_t min_static_bytes = 0;
    for (const GpLayerSpec& sp : specs) min_static_bytes += sp.unit;
    if (dyn_bytes + spare_bytes + min_static_bytes > budget_bytes) return res;

    // Allocate remaining bytes across layers' static slots using place::queue (fit=0 with 1-static floor
    // and optional cost_exp so CPU-miss ms/byte is equalized across K=2.5 and K=3.0).
    // Notice: every layer keeps at most (n_exp - 1) static slots so every layer stays cache-eligible.
    const size_t st_budget = budget_bytes - dyn_bytes - spare_bytes;
    std::vector<int> s(specs.size(), 1);
    size_t used_st = min_static_bytes;
    const double inv_exp = std::clamp(1.0 - cfg.cost_exp, 0.0, 2.0);
    auto price = [&](size_t i, int k) -> double {
        const double sh = specs[i].share.empty() ? (1.0 / specs[i].n_exp)
                                                 : specs[i].share[(size_t) std::clamp(k, 0, specs[i].n_exp - 1)];
        if (cfg.cost_exp == 0.0) return sh / (double) specs[i].unit;
        if (inv_exp == 0.0) return sh;
        return sh / std::pow((double) specs[i].unit, inv_exp);
    };
    using Top = std::pair<double, int>;
    std::priority_queue<Top> pq;
    for (size_t i = 0; i < specs.size(); ++i)
        if (s[i] < specs[i].n_exp - 1) pq.push({price(i, s[i]), (int) i});
    while (!pq.empty()) {
        const size_t i = (size_t) pq.top().second;
        pq.pop();
        if (used_st + specs[i].unit > st_budget) continue;
        used_st += specs[i].unit;
        if (++s[i] < specs[i].n_exp - 1) pq.push({price(i, s[i]), (int) i});
    }

    res.layer_statics = std::move(s);
    for (size_t i = 0; i < specs.size(); ++i)
        res.classes[(size_t) res.layer_cls[i]].static_sum += res.layer_statics[i];
    res.total_bytes = dyn_bytes + spare_bytes + used_st;
    res.ok = true;
    return res;
}

// Dynamic global-pool slot table for one geometry class.
struct GpDynState {
    int n = 0;
    int pv_n = 0;
    std::vector<int> exp_layer;     // current mapped owner layer (-1: empty/filling)
    std::vector<int> exp_id;        // current mapped owner expert (-1: empty/filling)
    std::vector<int> fill_layer;    // in-flight H2D target layer (-1: idle)
    std::vector<int> fill_id;       // in-flight H2D target expert (-1: idle)
    std::vector<int> filling_slots; // dense list of active in-flight slot indices (size <= qhard)
    std::vector<unsigned> gen;
    std::vector<unsigned> stamp;
    std::vector<uint8_t> uses;

    void init(int cap) {
        n = std::max(0, cap);
        pv_n = n;
        exp_layer.assign((size_t) n, -1);
        exp_id.assign((size_t) n, -1);
        fill_layer.assign((size_t) n, -1);
        fill_id.assign((size_t) n, -1);
        filling_slots.clear();
        filling_slots.reserve(64);
        gen.assign((size_t) n, 0u);
        stamp.assign((size_t) n, 0u);
        uses.assign((size_t) n, 0u);
    }

    bool is_filling(int il, int e) const {
        for (int s : filling_slots)
            if (fill_layer[(size_t) s] == il && fill_id[(size_t) s] == e) return true;
        return false;
    }

    int count_empty() const {
        int c = 0;
        for (int i = 0; i < n; ++i)
            if (fill_layer[(size_t) i] < 0 && exp_layer[(size_t) i] < 0) ++c;
        return c;
    }

    int pick_empty() const {
        for (int i = 0; i < n; ++i)
            if (fill_layer[(size_t) i] < 0 && exp_layer[(size_t) i] < 0) return i;
        return -1;
    }

    // Select up to `max_k` slots in a single linear pass: empty slots first, then globally coldest
    // un-filling, un-protected slots across all layers in this geometry class (exact tie-break order).
    template <class ProtectedFn>
    void select_victims_batch(int max_k, bool allow_evict, GpEvictPolicy pol, ProtectedFn&& is_protected,
                              std::vector<int>& out) const {
        out.clear();
        if (max_k <= 0 || n <= 0) return;
        out.reserve((size_t) max_k);
        // Empty slots first (fast exit when empty slots satisfy full batch)
        for (int i = 0; i < n && (int) out.size() < max_k; ++i) {
            if (fill_layer[(size_t) i] < 0 && exp_layer[(size_t) i] < 0) out.push_back(i);
        }
        if ((int) out.size() >= max_k || !allow_evict) return;
        const int need_ev = max_k - (int) out.size();
        struct Cand {
            uint64_t score;
            unsigned st;
            int idx;
        };
        std::vector<Cand> best;
        best.reserve((size_t) need_ev + 1);
        auto better = [](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score < b.score;
            if (a.st != b.st) return a.st < b.st;
            return a.idx < b.idx;
        };
        for (int i = 0; i < n; ++i) {
            if (fill_layer[(size_t) i] >= 0) continue;
            const int oil = exp_layer[(size_t) i];
            const int oe = exp_id[(size_t) i];
            if (oil < 0) continue;   // empty slots already collected above
            if (is_protected(oil, oe)) continue;
            const unsigned st = stamp[(size_t) i];
            const uint64_t sc = (pol == GpEvictPolicy::kSlru && uses[(size_t) i] >= 2u)
                                    ? (uint64_t) st + 12ull
                                    : (uint64_t) st;
            const Cand c{sc, st, i};
            if ((int) best.size() < need_ev) {
                best.push_back(c);
                size_t k = best.size() - 1;
                while (k > 0 && better(best[k], best[k - 1])) {
                    std::swap(best[k], best[k - 1]);
                    --k;
                }
            } else if (better(c, best.back())) {
                best.back() = c;
                size_t k = best.size() - 1;
                while (k > 0 && better(best[k], best[k - 1])) {
                    std::swap(best[k], best[k - 1]);
                    --k;
                }
            }
        }
        for (const Cand& c : best) out.push_back(c.idx);
    }

    // Select a slot for an actively-dispatched fill: empty slot first; else globally coldest
    // un-filling, un-protected slot across all layers in this geometry class.
    template <class ProtectedFn>
    int select_slot(bool allow_evict, GpEvictPolicy pol, ProtectedFn&& is_protected) const {
        std::vector<int> one;
        select_victims_batch(1, allow_evict, pol, std::forward<ProtectedFn>(is_protected), one);
        return one.empty() ? -1 : one[0];
    }

    // Unmap old owner (if any) and mark slot filling for (il, e) at generation `now_gen`.
    std::pair<int, int> begin_fill(int s, int il, int e, unsigned now_gen) {
        std::pair<int, int> evicted{exp_layer[(size_t) s], exp_id[(size_t) s]};
        exp_layer[(size_t) s] = -1;
        exp_id[(size_t) s] = -1;
        uses[(size_t) s] = 0u;
        if (fill_layer[(size_t) s] < 0) filling_slots.push_back(s);
        fill_layer[(size_t) s] = il;
        fill_id[(size_t) s] = e;
        gen[(size_t) s] = now_gen;
        return evicted;
    }

    // Reap completed fill. Returns true iff (il, e) should be published into VRAM table at slot `s`.
    bool finish_fill(int s, RcFillDone status, unsigned now_clk, bool already_mapped, int& out_il, int& out_e) {
        out_il = fill_layer[(size_t) s];
        out_e = fill_id[(size_t) s];
        if (status == RcFillDone::kPending) return false;
        fill_layer[(size_t) s] = -1;
        fill_id[(size_t) s] = -1;
        for (size_t k = 0; k < filling_slots.size(); ++k) {
            if (filling_slots[k] == s) {
                filling_slots[k] = filling_slots.back();
                filling_slots.pop_back();
                break;
            }
        }
        if (status == RcFillDone::kFailed || already_mapped || out_il < 0 || out_e < 0) return false;
        exp_layer[(size_t) s] = out_il;
        exp_id[(size_t) s] = out_e;
        stamp[(size_t) s] = now_clk;
        uses[(size_t) s] = 1u;
        return true;
    }

    // Compute unlent prefix `pv_n` for prefill lend starting at byte offset `b0` in this arena.
    int compute_lend_pv_n(size_t b0, size_t stride) const {
        if (stride == 0) return 0;
        return std::clamp((int) (b0 / stride), 0, n);
    }

    struct LentEntry {
        int slot = 0;
        int layer = 0;
        int expert = 0;
    };

    std::vector<LentEntry> collect_lent_occupied() const {
        std::vector<LentEntry> out;
        for (int s = pv_n; s < n; ++s)
            if (exp_layer[(size_t) s] >= 0 && exp_id[(size_t) s] >= 0)
                out.push_back({s, exp_layer[(size_t) s], exp_id[(size_t) s]});
        return out;
    }
};

// Cross-layer static arena ownership & spare pool for one geometry class.
struct GpStaticState {
    int n = 0;   // total static slots (resident + spares)
    std::vector<int> owner_layer;
    std::vector<int> owner_exp;
    std::vector<int> free_vram;
    std::vector<int> layer_count;   // indexed by layer id
    std::vector<std::pair<int, int>> active_in;
    std::vector<std::pair<int, int>> active_out;

    void init(int total_slots, int n_layers) {
        n = std::max(0, total_slots);
        owner_layer.assign((size_t) n, -1);
        owner_exp.assign((size_t) n, -1);
        free_vram.clear();
        layer_count.assign((size_t) std::max(0, n_layers), 0);
        active_in.clear();
        active_out.clear();
    }

    void assign_initial(int slot, int il, int e) {
        owner_layer[(size_t) slot] = il;
        owner_exp[(size_t) slot] = e;
        ++layer_count[(size_t) il];
    }

    void add_spare(int slot) { free_vram.push_back(slot); }

    bool is_active_in(int il, int e) const {
        for (const auto& p : active_in)
            if (p.first == il && p.second == e) return true;
        return false;
    }

    bool is_active_out(int il, int e) const {
        for (const auto& p : active_out)
            if (p.first == il && p.second == e) return true;
        return false;
    }

    int active_out_count_for_layer(int il) const {
        int c = 0;
        for (const auto& p : active_out)
            if (p.first == il) ++c;
        return c;
    }

    // Find globally coldest static slot across all layers in this class, respecting min_static floor.
    template <class HeatFn>
    int select_coldest_victim(int min_static, HeatFn&& heat_of, int& out_il, int& out_e, float& out_heat) const {
        int best_s = -1;
        out_il = -1;
        out_e = -1;
        out_heat = 0.0f;
        for (int s = 0; s < n; ++s) {
            const int oil = owner_layer[(size_t) s];
            const int oe = owner_exp[(size_t) s];
            if (oil < 0 || oe < 0) continue;
            if (layer_count[(size_t) oil] - active_out_count_for_layer(oil) <= min_static) continue;
            if (is_active_out(oil, oe)) continue;
            const float h = heat_of(oil, oe);
            if (best_s < 0 || h < out_heat) {
                best_s = s;
                out_il = oil;
                out_e = oe;
                out_heat = h;
            }
        }
        return best_s;
    }

    int reserve_swap(int in_il, int in_e, int out_il, int out_e) {
        if (free_vram.empty()) return -1;
        const int sp = free_vram.back();
        free_vram.pop_back();
        active_in.push_back({in_il, in_e});
        active_out.push_back({out_il, out_e});
        return sp;
    }

    void release_active(int in_il, int in_e, int out_il, int out_e) {
        for (size_t i = 0; i < active_in.size(); ++i)
            if (active_in[i].first == in_il && active_in[i].second == in_e) {
                active_in[i] = active_in.back();
                active_in.pop_back();
                break;
            }
        for (size_t i = 0; i < active_out.size(); ++i)
            if (active_out[i].first == out_il && active_out[i].second == out_e) {
                active_out[i] = active_out.back();
                active_out.pop_back();
                break;
            }
    }

    void complete_swap(bool ok, int in_il, int in_e, int out_il, int out_e, int sp_slot, int old_slot) {
        release_active(in_il, in_e, out_il, out_e);
        if (!ok) {
            free_vram.push_back(sp_slot);
            return;
        }
        owner_layer[(size_t) sp_slot] = in_il;
        owner_exp[(size_t) sp_slot] = in_e;
        ++layer_count[(size_t) in_il];
        owner_layer[(size_t) old_slot] = -1;
        owner_exp[(size_t) old_slot] = -1;
        --layer_count[(size_t) out_il];
        free_vram.push_back(old_slot);
    }
};

// Smoothed adaptive dispatch cap for global pool: preserves full async overlap on N=1 (24 ms rounds)
// while tracking rc_loop's actual drain rate on short N=4 rounds (~6 ms) without accumulating dead
// unmapped slots or collapsing to 4 slots on a single short draft window.
inline void gp_update_dev_qmax(int& qmax, int prev_sent, int leftover, int max_cap, int qmin = 6, int qhard = 48) {
    if (max_cap <= 0) {
        qmax = 0;
        return;
    }
    const int cap = std::min(qhard, max_cap);
    const int lo = std::min(std::max(1, qmin), cap);
    if (qmax <= 0) qmax = std::clamp(24, lo, cap);
    if (leftover > 0) {
        const int drained = std::max(0, prev_sent - leftover);
        qmax = std::clamp((qmax + drained) / 2, lo, cap);
    } else if (prev_sent >= qmax && qmax < cap) {
        qmax = std::min(cap, qmax + 4);
    }
    qmax = std::clamp(qmax, lo, cap);
}

// Instant-concurrency-aware global-pool admission threshold: bumps immediately on multi-sequence
// rounds (tick_t >= 8, e.g. N=4 batch entry) instead of waiting several ticks for hist_toks to grow.
inline int gp_eff_need(int recent_need, int hist_toks, int tok_target, int scale_bump, int tick_t) {
    if (scale_bump > 0 && tick_t >= 8) return recent_need + scale_bump;
    return rc_eff_need(recent_need, hist_toks, tok_target, scale_bump);
}

}  // namespace maya::ds4
