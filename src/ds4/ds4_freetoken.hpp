// src/ds4/ds4_freetoken.hpp - FreeToken (arXiv:2608.16157) semantic prefix checkpoint anchors (DS4_FREETOKEN_MARKS=1).
//
// In hybrid/recurrent-state models, agentic workflows edit or truncate histories at semantic special-token boundaries
// (system prompt end, user/assistant turns, tool calls/results, <think>/</think> reasoning blocks).  Placing exact
// lossless KV/recurrent-state checkpoint marks at those semantic boundaries and prioritizing them over arbitrary
// mid-turn stride/tail marks under mark/memory pressure keeps multi-turn 32K-128K follow-ups hitting a near-exact
// prefix anchor instead of re-prefilling long tails.  Pure host logic, no GPU dependency
// (tests/ds4_freetoken_test.cpp).
#pragma once

#include "ds4_marks.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace maya::ds4 {

// Semantic anchor priority classes (higher = retained longer under mark/memory pressure).
enum AnchorKind : uint8_t {
    kAnchorTail = 0,     // arbitrary mid-turn stride or tail offset (lowest priority)
    kAnchorThink = 1,    // <think> / </think> reasoning block boundary
    kAnchorTool = 2,     // tool-call / tool-response boundary
    kAnchorTurn = 3,     // user / assistant / mid-conversation system turn boundary
    kAnchorShared = 4,   // end of shared system prompt + tools prefix (highest priority)
};

struct FreeTokenConfig {
    bool enabled = false;                   // DS4_FREETOKEN_MARKS=1
    int64_t min_pos = 1024;                 // DS4_FREETOKEN_MIN_POS (no anchor before this position)
    int64_t min_gap = 256;                  // DS4_FREETOKEN_MIN_GAP (spacing between anchors; higher prio wins)
    std::vector<int32_t> user_ids;          // DS4_FREETOKEN_USER_IDS (first >= min_pos is Shared, later are Turn)
    std::vector<int32_t> assistant_ids;     // DS4_FREETOKEN_ASSISTANT_IDS (Turn)
    std::vector<int32_t> system_ids;        // DS4_FREETOKEN_SYSTEM_IDS (Turn)
    std::vector<int32_t> tool_ids;          // DS4_FREETOKEN_TOOL_IDS (Tool)
    std::vector<int32_t> think_ids;         // DS4_FREETOKEN_THINK_IDS (Think)
    std::vector<int32_t> delim_ids;         // DS4_FREETOKEN_DELIM_IDS (extra custom Turn delimiters)

    bool has_delimiters() const {
        return !user_ids.empty() || !assistant_ids.empty() || !system_ids.empty() || !tool_ids.empty() ||
               !think_ids.empty() || !delim_ids.empty();
    }

    static const char* default_getenv(const char* k) { return std::getenv(k); }

    static const char* ft_getenv(const char* (*getenv_fn)(const char*), const char* k, const char* maya_k) {
        const char* v = getenv_fn(k);
        if (v == nullptr || v[0] == '\0') v = getenv_fn(maya_k);
        return v;
    }

    static bool env_enabled(const char* (*getenv_fn)(const char*) = default_getenv) {
        const char* v = ft_getenv(getenv_fn, "DS4_FREETOKEN_MARKS", "MAYA_DS4_FREETOKEN_MARKS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }

    static std::vector<int32_t> parse_id_list(const char* s) {
        std::vector<int32_t> out;
        if (s == nullptr || s[0] == '\0') return out;
        const char* p = s;
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t' || *p == ',') ++p;
            if (*p == '\0') break;
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) {
                while (*p != '\0' && *p != ',') ++p;
                continue;
            }
            if (v >= 0) out.push_back((int32_t) v);
            p = end;
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    static FreeTokenConfig from_env(const char* (*getenv_fn)(const char*) = default_getenv) {
        FreeTokenConfig c;
        c.enabled = env_enabled(getenv_fn);
        if (const char* v = ft_getenv(getenv_fn, "DS4_FREETOKEN_MIN_POS", "MAYA_DS4_FREETOKEN_MIN_POS");
            v != nullptr && v[0] != '\0')
            c.min_pos = std::max<int64_t>(0, std::atoll(v));
        if (const char* v = ft_getenv(getenv_fn, "DS4_FREETOKEN_MIN_GAP", "MAYA_DS4_FREETOKEN_MIN_GAP");
            v != nullptr && v[0] != '\0')
            c.min_gap = std::max<int64_t>(1, std::atoll(v));
        c.user_ids = parse_id_list(ft_getenv(getenv_fn, "DS4_FREETOKEN_USER_IDS", "MAYA_DS4_FREETOKEN_USER_IDS"));
        c.assistant_ids =
            parse_id_list(ft_getenv(getenv_fn, "DS4_FREETOKEN_ASSISTANT_IDS", "MAYA_DS4_FREETOKEN_ASSISTANT_IDS"));
        c.system_ids = parse_id_list(ft_getenv(getenv_fn, "DS4_FREETOKEN_SYSTEM_IDS", "MAYA_DS4_FREETOKEN_SYSTEM_IDS"));
        c.tool_ids = parse_id_list(ft_getenv(getenv_fn, "DS4_FREETOKEN_TOOL_IDS", "MAYA_DS4_FREETOKEN_TOOL_IDS"));
        c.think_ids = parse_id_list(ft_getenv(getenv_fn, "DS4_FREETOKEN_THINK_IDS", "MAYA_DS4_FREETOKEN_THINK_IDS"));
        c.delim_ids = parse_id_list(ft_getenv(getenv_fn, "DS4_FREETOKEN_DELIM_IDS", "MAYA_DS4_FREETOKEN_DELIM_IDS"));
        return c;
    }
};

inline bool ft_contains_id(const std::vector<int32_t>& ids, int32_t tok) {
    return !ids.empty() && std::find(ids.begin(), ids.end(), tok) != ids.end();
}

// Moves a candidate position inside an image span to the span's start (spans are read whole).
inline int64_t ft_snap_span(int64_t p, const std::vector<std::pair<int64_t, int64_t>>& spans) {
    for (const auto& s : spans)
        if (p > s.first && p < s.first + s.second) return s.first;
    return p;
}

// Scans prompt token IDs once and returns semantic boundary anchors inside [from, total - 1).
// First user token encountered (at index >= cfg.min_pos) is tagged `shared = true` (kAnchorShared).
inline std::vector<MarkAt> detect_semantic_anchors(const std::vector<int32_t>& ids, const FreeTokenConfig& cfg,
                                                   int64_t from = 0, int64_t total = -1,
                                                   const std::vector<std::pair<int64_t, int64_t>>& spans = {}) {
    std::vector<MarkAt> out;
    if (!cfg.enabled || !cfg.has_delimiters()) return out;
    const int64_t n = total < 0 ? (int64_t) ids.size() : std::min<int64_t>(total, (int64_t) ids.size());
    if (n < 2 || from < 0) return out;
    const int64_t stop = n - 1;
    bool seen_user = false;
    for (int64_t i = 0; i < stop; ++i) {
        const int32_t t = ids[(size_t) i];
        bool match = false;
        bool shared = false;
        uint8_t prio = kAnchorTail;
        if (ft_contains_id(cfg.user_ids, t)) {
            match = true;
            if (!seen_user) {
                seen_user = true;
                shared = i >= cfg.min_pos;
                prio = shared ? kAnchorShared : kAnchorTurn;
            } else {
                prio = kAnchorTurn;
            }
        } else if (ft_contains_id(cfg.assistant_ids, t) || ft_contains_id(cfg.system_ids, t) ||
                   ft_contains_id(cfg.delim_ids, t)) {
            if (!seen_user) continue;
            match = true;
            prio = kAnchorTurn;
        } else if (ft_contains_id(cfg.tool_ids, t)) {
            if (!seen_user) continue;
            match = true;
            prio = kAnchorTool;
        } else if (ft_contains_id(cfg.think_ids, t)) {
            if (!seen_user) continue;
            match = true;
            prio = kAnchorThink;
        }
        if (!match) continue;
        const int64_t p = ft_snap_span(i, spans);
        if (p < from || p >= stop) continue;
        if (!shared && p < cfg.min_pos) continue;
        out.push_back({p, shared, prio});
    }
    return out;
}

// Plans up to `cap` exact lossless checkpoint marks in [from, total - 1), combining:
//  - request-supplied `asked` (with optional aligned `asked_prios`; default kAnchorTurn for unlabeled marks,
//    kAnchorTail for `tail_pos`)
//  - request-supplied `shared` (-1: none)
//  - engine-detected semantic boundary anchors from `ids` (when cfg has delimiter IDs configured)
// When two anchors fall closer than `gap`, the higher-priority anchor wins (OR-ing `shared`, preferring earlier pos
// on equal priority).  When over `cap`, `shared` anchors stay first, then highest `prio` (most recent on tie).
inline std::vector<MarkAt> freetoken_mark_plan(const std::vector<int64_t>& asked,
                                               const std::vector<uint8_t>& asked_prios, int64_t shared,
                                               int64_t tail_pos, const std::vector<int32_t>& ids, int64_t from,
                                               int64_t total, int cap, int64_t gap, const FreeTokenConfig& cfg,
                                               const std::vector<std::pair<int64_t, int64_t>>& spans = {}) {
    if (!cfg.enabled) return mark_plan(asked, shared, from, total, cap, gap, spans);
    std::vector<MarkAt> cand;
    if (cap <= 0 || from < 0 || total - from < 2) return cand;
    const int64_t eff_gap = std::max<int64_t>(1, gap);

    const auto push_one = [&](int64_t p, bool sh, uint8_t prio) {
        p = ft_snap_span(p, spans);
        if (p < from || p >= total - 1) return;
        if (p - from < eff_gap) p = from;
        cand.push_back({p, sh, sh ? std::max<uint8_t>(prio, kAnchorShared) : prio});
    };

    const bool have_prios = asked_prios.size() == asked.size();
    for (size_t i = 0; i < asked.size(); ++i) {
        const uint8_t pr = have_prios ? asked_prios[i]
                                      : (tail_pos >= 0 && asked[i] == tail_pos ? (uint8_t) kAnchorTail
                                                                               : (uint8_t) kAnchorTurn);
        push_one(asked[i], false, pr);
    }
    if (shared >= 0) push_one(shared, true, kAnchorShared);
    if (!(have_prios && !asked.empty())) {
        for (const MarkAt& a : detect_semantic_anchors(ids, cfg, from, total, spans)) push_one(a.pos, a.shared, a.prio);
    }

    if (cand.empty()) return cand;
    std::stable_sort(cand.begin(), cand.end(), [](const MarkAt& a, const MarkAt& b) {
        return a.pos < b.pos;
    });

    // Cluster nearby marks (< eff_gap apart) and retain the highest-priority anchor in each cluster.
    std::vector<MarkAt> merged;
    for (const MarkAt& m : cand) {
        if (!merged.empty() && m.pos - merged.back().pos < eff_gap) {
            MarkAt& prev = merged.back();
            const bool sh = prev.shared || m.shared;
            if (m.prio > prev.prio) {
                prev.pos = m.pos;
                prev.prio = m.prio;
            }
            prev.shared = sh;
            if (sh) prev.prio = std::max<uint8_t>(prev.prio, kAnchorShared);
            continue;
        }
        merged.push_back(m);
    }

    // Enforce cap: keep shared first, then highest semantic priority, breaking ties by latest position.
    while ((int) merged.size() > cap) {
        size_t victim = 0;
        bool init = false;
        for (size_t i = 0; i < merged.size(); ++i) {
            if (!init) {
                victim = i;
                init = true;
                continue;
            }
            const MarkAt& cur = merged[i];
            const MarkAt& best = merged[victim];
            if (cur.shared != best.shared) {
                if (!cur.shared) victim = i;
            } else if (cur.prio != best.prio) {
                if (cur.prio < best.prio) victim = i;
            } else if (cur.pos < best.pos) {
                victim = i;
            }
        }
        merged.erase(merged.begin() + (long) victim);
    }
    return merged;
}

// Semantic-priority-aware eviction victim selection:
//  1) non-shared marks before shared marks
//  2) lowest semantic priority (Tail < Think < Tool < Turn < Shared)
//  3) least recently used (smallest `used`) within the same (shared, prio) tier
// Returns -1 when `v` is empty.
inline int freetoken_mark_victim(const std::vector<MarkUse>& v) {
    if (v.empty()) return -1;
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        const MarkUse& cur = v[i];
        const MarkUse& b = v[(size_t) best];
        if (cur.shared != b.shared) {
            if (!cur.shared) best = (int) i;
        } else if (cur.prio != b.prio) {
            if (cur.prio < b.prio) best = (int) i;
        } else if (cur.used < b.used) {
            best = (int) i;
        }
    }
    return best;
}

// Exact lossless prefix lookup over held marks: returns the index of the latest mark at or before min(limit, state_pos).
inline int freetoken_best_prefix(const std::vector<MarkUse>& v, int64_t limit, int64_t state_pos) {
    std::vector<int64_t> at;
    at.reserve(v.size());
    for (const MarkUse& m : v) at.push_back(m.pos);
    return latest_point(at, limit, state_pos);
}

}  // namespace maya::ds4
