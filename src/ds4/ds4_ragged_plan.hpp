// src/ds4/ds4_ragged_plan.hpp - Pure C++ batch packing policy for ragged multi-sequence prefill
// (MAYA_DS4_RAGGED_PREFILL=1). Zero CUDA dependencies.
#pragma once

#include <cstddef>
#include <unordered_set>
#include <vector>

namespace maya::ds4 {

struct RaggedCand {
    int idx = 0;        // index in caller's read_line
    int seq = 0;
    size_t seg = 0;     // contiguous token count up to next restore cut (or prompt end)
    bool has_pics = false;
    bool stopped = false;
    bool done = false;
};

struct RaggedBatchPlan {
    std::vector<int> picked;   // indices (RaggedCand::idx) in read_line order
    size_t total_tokens = 0;
};

// First-fit greedy whole-segment packing in read_line order.
// Requires at least 2 distinct sequences and total_tokens >= min_total.
inline RaggedBatchPlan plan_ragged_batch(const std::vector<RaggedCand>& cands, size_t budget,
                                         size_t min_total, int max_seqs) {
    RaggedBatchPlan out;
    if (budget == 0 || max_seqs < 2 || cands.size() < 2) return out;
    std::unordered_set<int> seen_seqs;
    seen_seqs.reserve(cands.size());
    size_t used = 0;
    for (const RaggedCand& c : cands) {
        if (out.picked.size() >= (size_t) max_seqs || used == budget) break;
        if (c.done || c.stopped || c.has_pics || c.seg == 0 || c.seg > budget) continue;
        if (used + c.seg > budget) continue;
        if (!seen_seqs.insert(c.seq).second) continue;
        out.picked.push_back(c.idx);
        used += c.seg;
    }
    if (out.picked.size() < 2 || used < min_total) {
        out.picked.clear();
        out.total_tokens = 0;
        return out;
    }
    out.total_tokens = used;
    return out;
}

}  // namespace maya::ds4
