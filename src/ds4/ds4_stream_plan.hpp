#pragma once

#include "ds4_global_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

// Plan one layer before a chunk. Global pool slots can be sparse across layers;
// record their addresses in the same dense order as the resident virtual slots.
template <class Layer, class RecordResident>
void plan_stream_layer(Layer& l, int dyn_live, bool hp_on, bool kv_elastic, bool heat_ord, bool expert_cache,
                       int stride, const std::vector<uint32_t>& prof, const std::vector<uint32_t>& prof_load,
                       RecordResident record_resident) {
    const bool global = l.gp_cls >= 0;
    const bool use_hp = hp_on && l.hp_n > 0 && l.hp_base != nullptr && l.hp_vs_dev != nullptr && l.nm == 1 && l.n_cls == 1;
    const bool use_el = kv_elastic && l.n_el_live > 0 && l.el_base != nullptr && !use_hp;
    const int el_base = global ? kGpElBase : l.n_slots;
    int nv = 0;
    l.host_list.clear();
    for (int e = 0; e < l.n_exp; ++e) {
        const int sl = l.slot[(size_t) e];
        if (global && (gp_is_static_slot(sl) || (gp_is_dyn_slot(sl) && sl - kGpDynBase < dyn_live))) {
            record_resident(nv, sl);
            l.vs_pin[e] = nv++;
        } else if (!global && sl >= 0 && sl < l.pv_n) {
            l.vs_pin[e] = sl;
        } else if (!(use_hp && l.hp_slot[(size_t) e] >= 0) && !(use_el && sl >= el_base && sl < el_base + l.n_el_live)) {
            l.host_list.push_back(e);
        }
    }
    if (global) l.pv_n = nv;

    // Outputs are summed in virtual-slot order. Without adaptive caching, keep
    // that order independent of the hits accumulated since the model loaded.
    const auto& heat = expert_cache ? prof : prof_load;
    if (heat_ord && l.il >= 0 && (size_t) (l.il + 1) * (size_t) stride <= heat.size()) {
        const uint32_t* pr = heat.data() + (size_t) l.il * (size_t) stride;
        std::stable_sort(l.host_list.begin(), l.host_list.end(), [&](int a, int b) { return pr[a] > pr[b]; });
    }
    for (size_t j = 0; j < l.host_list.size(); ++j) l.vs_pin[l.host_list[j]] = l.pv_n + (int) j;
    if (use_hp || use_el) {
        const int hp_v0 = l.pv_n + (int) l.host_list.size();
        for (int e = 0; e < l.n_exp; ++e) {
            const int sl = l.slot[(size_t) e];
            if (!global && sl >= 0 && sl < l.pv_n) continue;
            if (use_hp && l.hp_slot[(size_t) e] >= 0) l.vs_pin[e] = hp_v0 + l.hp_slot[(size_t) e];
            else if (use_el && sl >= el_base && sl < el_base + l.n_el_live) l.vs_pin[e] = hp_v0 + (sl - el_base);
        }
    }
}

}  // namespace maya::ds4
