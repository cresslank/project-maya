// src/ds4/ds4_cpu_ccd0.hpp - Asymmetric L3 (3D V-Cache CCD0 vs standard CCD1) warm-cold boundary tier pinning
// for single-node CPU-lane EXL3 and MXFP4 experts (opt-in behind DS4_CPU_CCD0_WARM=1..5).
//
// Physics (e.g. Ryzen 9 7950X3D on bailey, Ryzen 9 9950X3D on kdesk: 8c/16t CCD0 with 96 MiB L3, 8c/16t CCD1 with
// 32 MiB L3):
//   - A 3.0 bpw EXL3 expert is ~12-13 MiB (~6-7 fit in 96 MiB L3); an MXFP4 expert is ~18.8 MiB (~4 fit in 96 MiB L3).
//   - Today's single shared pool ticket lets one-off cold experts stream through CCD0 cores and evict warm experts,
//     and bounces shared tickets / flow counters across CCDs.
//   - This module dynamically detects asymmetric L3 topology via sysfs (/sys/devices/system/cpu/cpu*/cache/index3/size),
//     tracks per-(layer, expert) decaying CPU-lane frequency/recency with a global top-K resident set (default K=6),
//     and dispatches warm boundary experts exclusively onto CCD0 threads (tier 0) while streaming cold experts onto
//     CCD1 threads (tier 1) concurrently via Pool::run_tiered (plus LPT per-CCD whole-entry sharding in modes 4/5).
//   - Safe no-op on symmetric L3 CPUs, L3 < 64 MiB, or malformed sysfs data.
//   - Every entry keeps its original slot0 and executes identical arithmetic in identical order: 100% bit-exact parity
//     with exl3_experts and cpu_experts_mx (both steps and flow, with or without DS4_CPU_SPLIT_COLS / band_q / ord).
#pragma once

#include "ds4_cpu_exl3.hpp"
#include "ds4_gguf_cpu.hpp"
#include "ds4_lane_wave.hpp"
#include "ds4_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

constexpr uint64_t kCcd0MinLargeL3Bytes = 64ull << 20;   // 64 MiB threshold for 3D V-Cache CCD detection

/// Detected L3 cache asymmetry across logical CPUs.
struct L3Topology {
    std::vector<int> ccd0_cpus;   // logical CPUs with largest L3 cache (>= 64 MiB when asymmetric)
    std::vector<int> ccd1_cpus;   // logical CPUs with smaller L3 cache
    uint64_t ccd0_l3_bytes = 0;
    uint64_t ccd1_l3_bytes = 0;
    bool asymmetric = false;

    /// Returns 0 for CCD0 (large L3), 1 for CCD1 (smaller L3), or -1 if unknown / symmetric.
    int tier_of(int cpu) const {
        if (!asymmetric) return -1;
        if (std::find(ccd0_cpus.begin(), ccd0_cpus.end(), cpu) != ccd0_cpus.end()) return 0;
        if (std::find(ccd1_cpus.begin(), ccd1_cpus.end(), cpu) != ccd1_cpus.end()) return 1;
        return -1;
    }
};

/// Parses a Linux sysfs cache size string such as "98304K", "32768K", "96M", "1G", or raw bytes.
/// Accepts optional trailing whitespace; rejects empty, zero, negative, overflow, and unknown suffixes.
inline bool parse_cache_size_bytes(const std::string& raw, uint64_t& out) {
    out = 0;
    size_t i = 0;
    while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
    if (i == raw.size() || !std::isdigit(static_cast<unsigned char>(raw[i]))) return false;
    uint64_t val = 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    while (i < raw.size() && std::isdigit(static_cast<unsigned char>(raw[i]))) {
        const uint64_t d = (uint64_t) (raw[i] - '0');
        if (val > (kMax - d) / 10) return false;
        val = val * 10 + d;
        ++i;
    }
    uint64_t mult = 1;
    if (i < raw.size() && !std::isspace(static_cast<unsigned char>(raw[i]))) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(raw[i])));
        if (u == 'K') mult = 1024ull;
        else if (u == 'M') mult = 1024ull * 1024ull;
        else if (u == 'G') mult = 1024ull * 1024ull * 1024ull;
        else if (u == 'B') mult = 1ull;
        else return false;
        ++i;
    }
    while (i < raw.size()) {
        if (!std::isspace(static_cast<unsigned char>(raw[i]))) return false;
        ++i;
    }
    if (val == 0 || val > kMax / mult) return false;
    out = val * mult;
    return true;
}

/// Groups `allowed_cpus` by L3 cache size using the injectable `read_l3_size(cpu)` callback.
/// Empty strings skip an offline/absent CPU; any non-empty unparseable value marks the topology unsafe (non-asymmetric).
inline L3Topology detect_l3_topology(const std::vector<int>& allowed_cpus,
                                     const std::function<std::string(int)>& read_l3_size) {
    L3Topology topo;
    if (allowed_cpus.empty() || !read_l3_size) return topo;

    std::vector<std::pair<int, uint64_t>> seen;
    seen.reserve(allowed_cpus.size());
    uint64_t max_b = 0;
    uint64_t min_b = std::numeric_limits<uint64_t>::max();

    for (int cpu : allowed_cpus) {
        if (cpu < 0) continue;
        bool dup = false;
        for (const auto& kv : seen)
            if (kv.first == cpu) {
                dup = true;
                break;
            }
        if (dup) continue;
        const std::string raw = read_l3_size(cpu);
        if (raw.empty()) continue;
        uint64_t bytes = 0;
        if (!parse_cache_size_bytes(raw, bytes)) return L3Topology{};   // malformed sysfs: safe no-op
        seen.emplace_back(cpu, bytes);
        max_b = std::max(max_b, bytes);
        min_b = std::min(min_b, bytes);
    }

    if (seen.size() < 2 || max_b <= min_b || max_b < kCcd0MinLargeL3Bytes) return L3Topology{};

    topo.ccd0_l3_bytes = max_b;
    topo.ccd1_l3_bytes = min_b;
    for (const auto& kv : seen) {
        if (kv.second == max_b) topo.ccd0_cpus.push_back(kv.first);
        else topo.ccd1_cpus.push_back(kv.first);
    }
    if (topo.ccd0_cpus.empty() || topo.ccd1_cpus.empty()) return L3Topology{};
    std::sort(topo.ccd0_cpus.begin(), topo.ccd0_cpus.end());
    std::sort(topo.ccd1_cpus.begin(), topo.ccd1_cpus.end());
    topo.asymmetric = true;
    return topo;
}

/// Reads L3 topology from Linux sysfs (`<sysfs_root>/cpu<N>/cache/index3/size`).
/// If `allowed_cpus` is empty, enumerates cpu<N> directories under `sysfs_root`.
inline L3Topology detect_host_l3_topology(const std::vector<int>& allowed_cpus = {},
                                          const std::string& sysfs_root = "/sys/devices/system/cpu") {
#if defined(_WIN32)
    (void) allowed_cpus, (void) sysfs_root;
    return L3Topology{};
#else
    std::vector<int> cpus = allowed_cpus;
    if (cpus.empty()) {
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(sysfs_root, ec)) {
            if (ec) break;
            const std::string name = ent.path().filename().string();
            if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0) continue;
            bool all_digits = true;
            for (size_t i = 3; i < name.size(); ++i)
                if (!std::isdigit(static_cast<unsigned char>(name[i]))) {
                    all_digits = false;
                    break;
                }
            if (!all_digits) continue;
            cpus.push_back(std::atoi(name.c_str() + 3));
        }
        std::sort(cpus.begin(), cpus.end());
    }
    auto reader = [&](int cpu) -> std::string {
        const std::string p = sysfs_root + "/cpu" + std::to_string(cpu) + "/cache/index3/size";
        std::ifstream f(p);
        if (!f) return {};
        std::string s;
        std::getline(f, s);
        return s;
    };
    return detect_l3_topology(cpus, reader);
#endif
}

/// Mode selector for `DS4_CPU_CCD0_WARM`:
///   0 (Off)           : baseline behavior, zero overhead
///   1 (Split)         : warm boundary experts pinned to CCD0, cold experts streamed on CCD1 via Pool::run_tiered
///   2 (Ccd0Cores)     : monopolize CCD0 physical cores only (e.g. 8c/8t on 7950X3D), leaving CCD1 untouched
///   3 (Ccd0Smt)       : monopolize CCD0 physical cores + SMT siblings (e.g. 8c/16t on 7950X3D), leaving CCD1 untouched
///   4 (CcdShard)      : LPT-shard whole experts independently across CCD0 and CCD1 (no cross-CCD per-expert sharing)
///   5 (WarmPlusShard) : Split when warm entries exist; LPT-shard all-cold batches (>=2 entries) across CCD0 and CCD1
enum class Ccd0Mode : int {
    Off = 0,
    Split = 1,
    Ccd0Cores = 2,
    Ccd0Smt = 3,
    CcdShard = 4,
    WarmPlusShard = 5,
};

inline bool ccd0_mode_tiered(Ccd0Mode m) {
    return m == Ccd0Mode::Split || m == Ccd0Mode::CcdShard || m == Ccd0Mode::WarmPlusShard;
}

inline const char* ccd0_mode_name(Ccd0Mode m) {
    switch (m) {
        case Ccd0Mode::Split: return "split";
        case Ccd0Mode::Ccd0Cores: return "ccd0_cores";
        case Ccd0Mode::Ccd0Smt: return "ccd0_smt";
        case Ccd0Mode::CcdShard: return "ccd_shard";
        case Ccd0Mode::WarmPlusShard: return "warm_plus_shard";
        default: return "off";
    }
}

/// Selects allowed CPUs on CCD0 (tier 0) from a NUMA node's physical cores:
/// primary thread of each CCD0 core first, then SMT siblings when `include_smt` is true.
inline std::vector<int> select_ccd0_cpus(const std::vector<os::Core>& cores, const L3Topology& topo,
                                         bool include_smt) {
    std::vector<int> out;
    if (!topo.asymmetric) return out;
    size_t max_k = 1;
    if (include_smt)
        for (const os::Core& co : cores) max_k = std::max(max_k, co.cpus.size());
    for (size_t k = 0; k < max_k; ++k)
        for (const os::Core& co : cores)
            if (k < co.cpus.size() && topo.tier_of(co.cpus[k]) == 0) out.push_back(co.cpus[k]);
    return out;
}

/// Configuration knobs for CCD0 warm-cold boundary tier pinning.
struct Ccd0Config {
    bool enabled = false;        // true when mode != Ccd0Mode::Off
    Ccd0Mode mode = Ccd0Mode::Off;
    int slots = 6;               // DS4_CPU_CCD0_SLOTS (default 6; ~6-7 3.0bpw experts fit cleanly in 96 MiB L3)
    int cold_spill = 0;          // DS4_CPU_CCD0_COLD_SPILL (0 = strict isolation; >0 = spill all-cold batch >= N to CCD0)
    int decay_every = 128;       // DS4_CPU_CCD0_DECAY (halve decaying scores every N recorded expert accesses)
    float admit_min = 2.0f;      // DS4_CPU_CCD0_ADMIT (min score before entering CCD0 warm set; >1 rejects 1-hit scans)
    float promote_margin = 1.0f; // DS4_CPU_CCD0_MARGIN (hysteresis margin above weakest resident warm entry)
    bool stats = false;          // DS4_CPU_CCD0_STATS=1
    bool seed_profile = false;   // DS4_CPU_CCD0_SEED_PROFILE=1 (seed top non-VRAM profile boundary experts)
};

inline Ccd0Config ccd0_config_from_env(
    const std::function<const char*(const char*)>& read_env = nullptr) {
    auto get = [&](const char* name) -> const char* {
        if (read_env) return read_env(name);
        if (const char* v = std::getenv(name); v != nullptr) return v;
        const std::string m = std::string("MAYA_") + name;
        return std::getenv(m.c_str());
    };
    Ccd0Config c;
    if (const char* v = get("DS4_CPU_CCD0_WARM"); v != nullptr) {
        char* end = nullptr;
        const long m = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && m >= 1 && m <= 5) {
            c.mode = static_cast<Ccd0Mode>(m);
            c.enabled = true;
        }
    }
    if (const char* v = get("DS4_CPU_CCD0_SLOTS"); v != nullptr) {
        const int s = std::atoi(v);
        if (s > 0) c.slots = std::clamp(s, 1, 32);
    }
    if (const char* v = get("DS4_CPU_CCD0_COLD_SPILL"); v != nullptr) {
        const int s = std::atoi(v);
        c.cold_spill = s > 0 ? s : 0;
    }
    if (const char* v = get("DS4_CPU_CCD0_DECAY"); v != nullptr) {
        const int d = std::atoi(v);
        if (d > 0) c.decay_every = d;
    }
    if (const char* v = get("DS4_CPU_CCD0_ADMIT"); v != nullptr) {
        const float a = std::strtof(v, nullptr);
        if (std::isfinite(a) && a >= 1.0f) c.admit_min = a;
    }
    if (const char* v = get("DS4_CPU_CCD0_MARGIN"); v != nullptr) {
        const float m = std::strtof(v, nullptr);
        if (std::isfinite(m) && m >= 0.0f) c.promote_margin = m;
    }
    if (const char* v = get("DS4_CPU_CCD0_STATS"); v != nullptr && std::atoi(v) != 0) c.stats = true;
    if (const char* v = get("DS4_CPU_CCD0_SEED_PROFILE"); v != nullptr && std::atoi(v) != 0) c.seed_profile = true;
    return c;
}

/// Global decaying frequency/recency tracker for the top-K non-VRAM boundary experts pinned to CCD0.
/// Not internally locked: call from the engine's single service thread (serve_lane).
class Ccd0WarmTracker {
public:
    struct Stats {
        uint64_t warm_hits = 0;
        uint64_t cold_misses = 0;
        uint64_t cold_spills = 0;
        uint64_t promotions = 0;
        uint64_t evictions = 0;
        uint64_t decays = 0;
        int warm_count = 0;
    };

    explicit Ccd0WarmTracker(const Ccd0Config& cfg = {}) : cfg_(cfg) {
        cfg_.slots = std::clamp(cfg_.slots, 1, 32);
        cfg_.decay_every = std::max(1, cfg_.decay_every);
        const size_t cap = std::max<size_t>(128, (size_t) cfg_.slots * 16);
        entries_.resize(cap);
        warm_.reserve((size_t) cfg_.slots);
    }

    const Ccd0Config& config() const { return cfg_; }
    Stats stats() const {
        Stats s = stats_;
        s.warm_count = (int) warm_.size();
        return s;
    }

    void reset() {
        for (Entry& e : entries_) e = Entry{};
        warm_.clear();
        access_seq_ = 0;
        stats_ = Stats{};
    }

    /// Seeds up to `cfg_.slots` boundary `(layer, expert)` pairs directly into the warm set with
    /// initial score `admit_min + promote_margin`, deduplicating duplicates. Returns count seeded.
    int seed_warm(const std::vector<std::pair<int, int>>& pairs) {
        const float init_score = cfg_.admit_min + cfg_.promote_margin;
        int added = 0;
        for (const auto& pr : pairs) {
            if ((int) warm_.size() >= cfg_.slots) break;
            if (pr.first < 0 || pr.second < 0) continue;
            if (is_warm(pr.first, pr.second)) continue;
            const uint64_t k = make_key(pr.first, pr.second);
            const uint64_t seq = ++access_seq_;
            size_t idx = find_entry(k);
            if (idx == kNoIdx) idx = alloc_entry(k, seq);
            entries_[idx].score = std::max(entries_[idx].score, init_score);
            entries_[idx].last_seen = seq;
            entries_[idx].warm = true;
            warm_.push_back(idx);
            ++added;
        }
        return added;
    }

    bool is_warm(int layer, int expert) const {
        const uint64_t k = make_key(layer, expert);
        for (size_t idx : warm_)
            if (entries_[idx].key == k) return true;
        return false;
    }

    /// Updates decaying score for `(layer, expert)` and applies hysteresis promotion/eviction against the warm set.
    /// `was_warm` records whether this call routed the expert to CCD0.
    void record(int layer, int expert, bool was_warm) {
        if (was_warm) ++stats_.warm_hits;
        else ++stats_.cold_misses;

        const uint64_t seq = ++access_seq_;
        if (seq % (uint64_t) cfg_.decay_every == 0) decay_all();

        const uint64_t k = make_key(layer, expert);
        size_t idx = find_entry(k);
        if (idx == kNoIdx) {
            idx = alloc_entry(k, seq);
            entries_[idx].score = 1.0f;
            entries_[idx].last_seen = seq;
        } else {
            entries_[idx].score += 1.0f;
            entries_[idx].last_seen = seq;
        }
        Entry& cur = entries_[idx];
        if (cur.warm) return;
        if (cur.score < cfg_.admit_min) return;

        if ((int) warm_.size() < cfg_.slots) {
            cur.warm = true;
            warm_.push_back(idx);
            ++stats_.promotions;
            return;
        }

        // Evict weakest warm resident (lowest score, oldest last_seen on tie) if candidate clears hysteresis margin.
        size_t weak_pos = 0;
        for (size_t p = 1; p < warm_.size(); ++p) {
            const Entry& a = entries_[warm_[p]];
            const Entry& b = entries_[warm_[weak_pos]];
            if (a.score < b.score || (a.score == b.score && a.last_seen < b.last_seen)) weak_pos = p;
        }
        Entry& weak = entries_[warm_[weak_pos]];
        const bool beats = cfg_.promote_margin > 0.0f ? (cur.score >= weak.score + cfg_.promote_margin)
                                                      : (cur.score > weak.score);
        if (beats) {
            weak.warm = false;
            cur.warm = true;
            warm_[weak_pos] = idx;
            ++stats_.promotions;
            ++stats_.evictions;
        }
    }

    void note_cold_spill() { ++stats_.cold_spills; }

    /// Cache-line-isolated per-entry gate/up completion counter for single-node MXFP4 flow mode.
    struct alignas(64) MxFlowCnt {
        std::atomic<int> gu{0};
    };

    /// Classifies all entries in a batch BEFORE recording scores so duplicate entries of the same (layer, expert)
    /// always take the exact same tier inside one call.  When `ord != nullptr`, traverses entries in `ord[0..ne-1]`
    /// order so both `warm_out` and `cold_out` preserve caller-specified priority (e.g. lookahead order).
    void classify_and_record_batch(int layer, const LaneEnt* ents, int ne, std::vector<LaneEnt>& warm_out,
                                   std::vector<LaneEnt>& cold_out, const int* ord = nullptr) {
        warm_out.clear();
        cold_out.clear();
        if (ne <= 0) return;
        warm_out.reserve((size_t) ne);
        cold_out.reserve((size_t) ne);
        warm_flags_.resize((size_t) ne);
        for (int i = 0; i < ne; ++i) {
            const LaneEnt& en = ents[ord != nullptr ? ord[i] : i];
            const bool w = is_warm(layer, en.e);
            warm_flags_[(size_t) i] = w ? 1 : 0;
            if (w) warm_out.push_back(en);
            else cold_out.push_back(en);
        }
        for (int i = 0; i < ne; ++i) {
            const LaneEnt& en = ents[ord != nullptr ? ord[i] : i];
            record(layer, en.e, warm_flags_[(size_t) i] != 0);
        }
    }

    /// Disjoint flow-mode atomic counter arrays for concurrent warm (CCD0) and cold (CCD1) execution.
    std::atomic<int>* ensure_warm_cnt(int slots) {
        ensure_cnt(cnt_warm_, cnt_warm_slots_, slots);
        return cnt_warm_.get();
    }
    std::atomic<int>* ensure_cold_cnt(int slots) {
        ensure_cnt(cnt_cold_, cnt_cold_slots_, slots);
        return cnt_cold_.get();
    }
    MxFlowCnt* ensure_mx_warm_cnt(int count) {
        ensure_mx_cnt(mx_cnt_warm_, mx_cnt_warm_cap_, count);
        return mx_cnt_warm_.get();
    }
    MxFlowCnt* ensure_mx_cold_cnt(int count) {
        ensure_mx_cnt(mx_cnt_cold_, mx_cnt_cold_cap_, count);
        return mx_cnt_cold_.get();
    }

    /// Reusable scratch vectors to avoid per-call heap allocations in the hot decode loop.
    std::vector<LaneEnt>& warm_buf() { return warm_ents_; }
    std::vector<LaneEnt>& cold_buf() { return cold_ents_; }
    std::vector<LaneEnt>& shard_buf() { return shard_ents_; }

private:
    static constexpr size_t kNoIdx = std::numeric_limits<size_t>::max();
    struct Entry {
        uint64_t key = 0;
        uint64_t last_seen = 0;
        float score = 0.0f;
        bool used = false;
        bool warm = false;
    };

    static uint64_t make_key(int layer, int expert) {
        return ((uint64_t) static_cast<uint32_t>(layer) << 32) | (uint64_t) static_cast<uint32_t>(expert);
    }

    size_t find_entry(uint64_t key) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].used && entries_[i].key == key) return i;
        return kNoIdx;
    }

    size_t alloc_entry(uint64_t key, uint64_t seq) {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i].used) {
                entries_[i] = Entry{key, seq, 0.0f, true, false};
                return i;
            }
        // Evict weakest non-warm entry (guaranteed to exist since entries_.size() >= 128 > max slots = 32).
        size_t victim = kNoIdx;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].warm) continue;
            if (victim == kNoIdx || entries_[i].score < entries_[victim].score ||
                (entries_[i].score == entries_[victim].score && entries_[i].last_seen < entries_[victim].last_seen)) {
                victim = i;
            }
        }
        entries_[victim] = Entry{key, seq, 0.0f, true, false};
        return victim;
    }

    void decay_all() {
        ++stats_.decays;
        for (Entry& e : entries_) {
            if (!e.used) continue;
            e.score *= 0.5f;
        }
    }

    static void ensure_cnt(std::unique_ptr<std::atomic<int>[]>& buf, int& cur_slots, int slots) {
        if (buf && cur_slots >= slots) return;
        cur_slots = slots;
        buf.reset(new std::atomic<int>[(size_t) 3 * (size_t) slots]);
    }
    static void ensure_mx_cnt(std::unique_ptr<MxFlowCnt[]>& buf, int& cur_cap, int count) {
        if (buf && cur_cap >= count) return;
        cur_cap = std::max(count, 64);
        buf.reset(new MxFlowCnt[(size_t) cur_cap]);
    }

    Ccd0Config cfg_;
    std::vector<Entry> entries_;
    std::vector<size_t> warm_;
    std::vector<uint8_t> warm_flags_;
    std::vector<LaneEnt> warm_ents_;
    std::vector<LaneEnt> cold_ents_;
    std::vector<LaneEnt> shard_ents_;
    std::unique_ptr<std::atomic<int>[]> cnt_warm_, cnt_cold_;
    int cnt_warm_slots_ = 0, cnt_cold_slots_ = 0;
    std::unique_ptr<MxFlowCnt[]> mx_cnt_warm_, mx_cnt_cold_;
    int mx_cnt_warm_cap_ = 0, mx_cnt_cold_cap_ = 0;
    uint64_t access_seq_ = 0;
    Stats stats_;
};

/// Single-node (NH == 1) EXL3 batch builder matching `exl3_experts` / `exl3_experts_cols` arithmetic bit-for-bit.
/// Each entry writes strictly to its own `en.slot0 .. en.slot0 + en.n - 1` rows and uses its own `cnt` buffer, so a
/// warm batch on CCD0 and a cold batch on CCD1 execute concurrently with zero data races.
template <class Part>
struct SingleNodeExl3Batch {
    const Exl3Lane* c = nullptr;
    const float* x = nullptr;
    size_t ldx = 0;
    const LaneEnt* ents = nullptr;
    int ne = 0;
    const Part* part = nullptr;
    std::atomic<int>* cnt = nullptr;
    int R0 = 1, R2 = 1;
    int J0 = 0, J1 = 0, J2 = 0, J3 = 0;
    int GQ = 0, DQ = 0, GB = 0, DB = 0, EB = 0, FB = 0, CG = 0, CD = 0;
    bool split_cols = false;

    SingleNodeExl3Batch() = default;
    SingleNodeExl3Batch(const Exl3Lane& lane, const float* x_in, size_t ldx_in, const LaneEnt* e_in, int ne_in,
                        const Part& p_in, std::atomic<int>* cnt_in, int split_threads, bool flow)
        : c(&lane), x(x_in), ldx(ldx_in), ents(e_in), ne(ne_in), part(&p_in), cnt(cnt_in) {
        if (ne <= 0) return;
        const int E = lane.E, FF = lane.FF;
        GQ = E / 256;
        DQ = FF / 128;
        GB = FF / 128;
        DB = E / 128;
        EB = E / 128;
        FB = FF / 128;
        if (split_threads > 1 && FF % 128 == 0) {
            R0 = exl3_split_runs(ne * 2 * GQ, split_threads, GB);
            R2 = exl3_split_runs(ne * DQ, split_threads, DB);
            split_cols = (R0 > 1 || R2 > 1);
        }
        CG = 128 * (GB / R0);
        CD = 128 * (DB / R2);
        J0 = ne * 2 * GQ * R0;
        J1 = ne * GB;
        J2 = ne * DQ * R2;
        J3 = ne * DB;
        if (flow && cnt != nullptr) {
            for (int i = 0; i < 3 * lane.slots; ++i) cnt[i].store(0, std::memory_order_relaxed);
        }
    }

    int flow_jobs() const { return J0 + J1 + J2 + J3; }
    int step_jobs(int s) const { return s == 0 ? J0 : (s == 1 ? J1 : (s == 2 ? J2 : J3)); }

    void run_step(int s, int j) const {
        namespace kc = maya::kernels::cpu;
        const Exl3Lane& lane = *c;
        const int E = lane.E, FF = lane.FF, S = lane.slots;
        const float lim = lane.lim;
        auto xh = [&](int sl, int r) { return lane.xh + ((size_t) sl * 2 + r) * E; };
        auto xsb = [&](int sl, int r) { return lane.xsb + ((size_t) sl * 2 + r) * EB; };
        auto acc = [&](int sl, int r, int q) { return lane.acc + (((size_t) sl * 2 + r) * GQ + q) * FF; };
        auto xhd = [&](int sl) { return lane.xhd + (size_t) sl * FF; };
        auto xsd = [&](int sl) { return lane.xsd + (size_t) sl * FB; };
        auto accd = [&](int sl, int q) { return lane.accd + ((size_t) sl * DQ + q) * E; };

        if (s == 0) {
            if (split_cols) {
                const int u = j % R0;
                j /= R0;
                const LaneEnt& en = ents[j / (2 * GQ)];
                const int r = (j / GQ) % 2, q = j % GQ;
                const kc::Exl3Part p = (*part)(en.e, 0, r);
                kc::Exl3Part pq = p;
                pq.trellis = p.trellis + (size_t) q * 16 * (size_t) (p.n / 16) * (size_t) (4 * p.k2);
                pq.k = 256;
                alignas(64) float xl[kc::kExl3CpuMaxN][256];
                const float* xp[kc::kExl3CpuMaxN];
                float* ap[kc::kExl3CpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    const int sl = en.slot0 + i;
                    const float* xt = x + (size_t) en.tok[i] * ldx;
                    for (int b = 0; b < 2; ++b) {
                        const int g = 2 * q + b;
                        const float sc = kc::exl3_cpu_prepare_block(p.suh + g * 128, xt + g * 128, xl[i] + b * 128);
                        if (u == 0) xsb(sl, r)[g] = sc;
                    }
                    xp[i] = xl[i];
                    ap[i] = acc(sl, r, q);
                }
                kc::exl3_cpu_rows_acc_cols_n(pq, xp, en.n, 0, 16, CG * u, CG * (u + 1), ap);
            } else {
                const LaneEnt& en = ents[j / (2 * GQ)];
                const int r = (j / GQ) % 2, q = j % GQ;
                const kc::Exl3Part p = (*part)(en.e, 0, r);
                const float* xp[kc::kExl3CpuMaxN];
                float* ap[kc::kExl3CpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    const int sl = en.slot0 + i;
                    const float* xt = x + (size_t) en.tok[i] * ldx;
                    for (int b = 2 * q; b < 2 * q + 2; ++b)
                        xsb(sl, r)[b] = kc::exl3_cpu_prepare_block(p.suh + b * 128, xt + b * 128, xh(sl, r) + b * 128);
                    xp[i] = xh(sl, r);
                    ap[i] = acc(sl, r, q);
                }
                if (en.n == 1) kc::exl3_cpu_rows_acc(p, xp[0], q * 16, (q + 1) * 16, ap[0]);
                else kc::exl3_cpu_rows_acc_n(p, xp, en.n, q * 16, (q + 1) * 16, ap);
            }
            return;
        }
        if (s == 1) {
            const LaneEnt& en = ents[j / GB];
            const int b = j % GB;
            const kc::Exl3Part pg = (*part)(en.e, 0, 0), pu = (*part)(en.e, 0, 1), pd = (*part)(en.e, 0, 2);
            for (int i = 0; i < en.n; ++i) {
                const int sl = en.slot0 + i;
                float y[2][128], a[128], hb[128];
                for (int r = 0; r < 2; ++r) {
                    for (int cc = 0; cc < 128; ++cc) a[cc] = 0.0f;
                    for (int q = 0; q < GQ; ++q) {
                        const float* aq = acc(sl, r, q) + b * 128;
                        for (int cc = 0; cc < 128; ++cc) a[cc] += aq[cc];
                    }
                    double xs = 0.0;
                    for (int k = 0; k < EB; ++k) xs += xsb(sl, r)[k];
                    kc::exl3_cpu_band_out(r == 0 ? pg : pu, a, (float) xs, b * 128, y[r]);
                }
                for (int cc = 0; cc < 128; ++cc) {
                    float gv = y[0][cc], uv = y[1][cc];
                    if (lim > 0.0f) {
                        gv = std::min(gv, lim);
                        uv = std::min(std::max(uv, -lim), lim);
                    }
                    hb[cc] = gv / (1.0f + std::exp(-gv)) * uv;
                }
                xsd(sl)[b] = kc::exl3_cpu_prepare_block(pd.suh + b * 128, hb, xhd(sl) + b * 128);
            }
            return;
        }
        if (s == 2) {
            if (split_cols) {
                const int u = j % R2;
                j /= R2;
                const LaneEnt& en = ents[j / DQ];
                const int q = j % DQ;
                const kc::Exl3Part p = (*part)(en.e, 0, 2);
                const float* xp[kc::kExl3CpuMaxN];
                float* ap[kc::kExl3CpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    xp[i] = xhd(en.slot0 + i);
                    ap[i] = accd(en.slot0 + i, q);
                }
                kc::exl3_cpu_rows_acc_cols_n(p, xp, en.n, q * 8, (q + 1) * 8, CD * u, CD * (u + 1), ap);
            } else {
                const LaneEnt& en = ents[j / DQ];
                const int q = j % DQ;
                const kc::Exl3Part p = (*part)(en.e, 0, 2);
                const float* xp[kc::kExl3CpuMaxN];
                float* ap[kc::kExl3CpuMaxN];
                for (int i = 0; i < en.n; ++i) {
                    xp[i] = xhd(en.slot0 + i);
                    ap[i] = accd(en.slot0 + i, q);
                }
                if (en.n == 1) kc::exl3_cpu_rows_acc(p, xp[0], q * 8, (q + 1) * 8, ap[0]);
                else kc::exl3_cpu_rows_acc_n(p, xp, en.n, q * 8, (q + 1) * 8, ap);
            }
            return;
        }
        const LaneEnt& en = ents[j / DB];
        const int b = j % DB;
        const kc::Exl3Part pd = (*part)(en.e, 0, 2);
        for (int i = 0; i < en.n; ++i) {
            const int sl = en.slot0 + i;
            float a[128];
            for (int cc = 0; cc < 128; ++cc) a[cc] = 0.0f;
            for (int q = 0; q < DQ; ++q) {
                const float* aq = accd(sl, q) + b * 128;
                for (int cc = 0; cc < 128; ++cc) a[cc] += aq[cc];
            }
            double xs = 0.0;
            for (int k = 0; k < FB; ++k) xs += xsd(sl)[k];
            kc::exl3_cpu_band_out(pd, a, (float) xs, b * 128, lane.yd + (size_t) sl * E + b * 128);
        }
        (void) S;
    }

    void run_flow(int j) const {
        const int S = c->slots;
        auto c0 = [&](int en) -> std::atomic<int>& { return cnt[en]; };
        auto c1 = [&](int en) -> std::atomic<int>& { return cnt[(size_t) S + en]; };
        auto c2 = [&](int en) -> std::atomic<int>& { return cnt[(size_t) 2 * S + en]; };
        auto until = [](const std::atomic<int>& a, int n) {
            while (a.load(std::memory_order_acquire) < n) cpu_relax();
        };
        if (j < J0) {
            run_step(0, j);
            c0(j / (2 * GQ * R0)).fetch_add(1, std::memory_order_release);
            return;
        }
        j -= J0;
        if (j < J1) {
            until(c0(j / GB), 2 * GQ * R0);
            run_step(1, j);
            c1(j / GB).fetch_add(1, std::memory_order_release);
            return;
        }
        j -= J1;
        if (j < J2) {
            until(c1(j / (DQ * R2)), GB);
            run_step(2, j);
            c2(j / (DQ * R2)).fetch_add(1, std::memory_order_release);
            return;
        }
        j -= J2;
        until(c2(j / DB), DQ * R2);
        run_step(3, j);
    }
};

/// Deterministic LPT (Longest Processing Time) greedy sharder assigning whole experts to disjoint CCD batches.
/// Single-entry batches (ne == 1) go strictly to batch1 (CCD1) to avoid cross-CCD wakeup.
/// For ne >= 2, sorts indices by token count `en.n` descending (tie-break by original index) and assigns each entry
/// to batch0 (CCD0) when `w0 <= w1`, else batch1 (CCD1). Caller must not alias `ents` with output vectors.
inline void shard_entries_by_tokens(const LaneEnt* ents, int ne, std::vector<LaneEnt>& batch0_out,
                                    std::vector<LaneEnt>& batch1_out) {
    batch0_out.clear();
    batch1_out.clear();
    if (ne <= 0) return;
    if (ne == 1) {
        batch1_out.push_back(ents[0]);
        return;
    }
    int order_stack[64];
    std::vector<int> order_heap;
    int* order = order_stack;
    if (ne > 64) {
        order_heap.resize((size_t) ne);
        order = order_heap.data();
    }
    for (int i = 0; i < ne; ++i) order[i] = i;
    std::sort(order, order + ne, [&](int a, int b) {
        if (ents[a].n != ents[b].n) return ents[a].n > ents[b].n;
        return a < b;
    });
    batch0_out.reserve((size_t) (ne + 1) / 2);
    batch1_out.reserve((size_t) (ne + 1) / 2);
    int w0 = 0, w1 = 0;
    for (int k = 0; k < ne; ++k) {
        const LaneEnt& en = ents[order[k]];
        if (w0 <= w1) {
            batch0_out.push_back(en);
            w0 += en.n;
        } else {
            batch1_out.push_back(en);
            w1 += en.n;
        }
    }
}

/// Executes a single-node (NH == 1) EXL3 window using CCD0 warm-cold tier pinning or per-CCD expert sharding on `pool`.
///   Split (1)         : warm entries on tier-0 (CCD0), cold entries on tier-1 (CCD1); optional cold_spill when nw==0.
///   CcdShard (4)      : LPT-shard whole experts independently across tier-0 (CCD0) and tier-1 (CCD1), bypassing tracker.
///   WarmPlusShard (5) : Split when nw > 0; when nw == 0 && nc >= 2, LPT-shard cold entries across CCD0 and CCD1.
template <class Part, class Phase>
void exl3_experts_ccd0(const Exl3Lane& c, const float* x, size_t ldx, const LaneEnt* ents, int ne, const Part& part,
                       Pool& pool, const Phase& phase, bool flow, Ccd0WarmTracker& tracker, int layer) {
    if (ne <= 0) return;
    if (pool.tier_size(0) <= 0 || pool.tier_size(1) <= 0) {
        auto nodes = [&](int n, const std::function<void(int)>* f, int) { pool.run(n, f[0]); };
        exl3_experts(c, x, ldx, ents, ne, part, nodes, phase, flow);
        return;
    }
    std::vector<LaneEnt>& warm = tracker.warm_buf();
    std::vector<LaneEnt>& cold = tracker.cold_buf();
    const Ccd0Mode mode = tracker.config().mode;
    bool spill_to_0 = false;
    bool sharded_cold = false;

    if (mode == Ccd0Mode::CcdShard) {
        shard_entries_by_tokens(ents, ne, warm, cold);
        sharded_cold = (!warm.empty() && !cold.empty());
    } else {
        tracker.classify_and_record_batch(layer, ents, ne, warm, cold);
        const int nw = (int) warm.size();
        const int nc = (int) cold.size();
        if (mode == Ccd0Mode::WarmPlusShard) {
            if (nw == 0 && nc >= 2) {
                std::vector<LaneEnt>& tmp = tracker.shard_buf();
                tmp.assign(cold.begin(), cold.end());
                shard_entries_by_tokens(tmp.data(), nc, warm, cold);
                tracker.note_cold_spill();
                sharded_cold = true;
            }
        } else {
            const int spill_thr = tracker.config().cold_spill;
            spill_to_0 = (nw == 0 && spill_thr > 0 && nc >= spill_thr);
            if (spill_to_0) tracker.note_cold_spill();
        }
    }

    const int nw = (int) warm.size();
    const int nc = (int) cold.size();
    const int w0_thr = pool.tier_size(0);
    const int w1_thr = pool.tier_size(1);
    const int split_w0 = c.split_w > 0 ? w0_thr : 0;
    const int split_w1 = c.split_w > 0 ? (spill_to_0 ? (w0_thr + w1_thr) : w1_thr) : 0;
    (void) sharded_cold;

    std::atomic<int>* cnt_w = flow && nw > 0 ? tracker.ensure_warm_cnt(c.slots) : nullptr;
    std::atomic<int>* cnt_c = flow && nc > 0 ? tracker.ensure_cold_cnt(c.slots) : nullptr;

    SingleNodeExl3Batch<Part> bw(c, x, ldx, warm.data(), nw, part, cnt_w, split_w0, flow);
    SingleNodeExl3Batch<Part> bc(c, x, ldx, cold.data(), nc, part, cnt_c, split_w1, flow);

    if (flow) {
        std::function<void(int)> fw = [&](int j) { bw.run_flow(j); };
        std::function<void(int)> fc = [&](int j) { bc.run_flow(j); };
        pool.run_tiered(bw.flow_jobs(), fw, bc.flow_jobs(), fc, spill_to_0);
        return;
    }
    for (int s = 0; s < 4; ++s) {
        std::function<void(int)> fw = [&, s](int j) { bw.run_step(s, j); };
        std::function<void(int)> fc = [&, s](int j) { bc.run_step(s, j); };
        pool.run_tiered(bw.step_jobs(s), fw, bc.step_jobs(s), fc, spill_to_0);
        phase(s);
    }
}

/// Single-node (NH == 1) MXFP4 CPU-lane geometry, scratch buffers, and dispatch knobs matching `cpu_experts_mx`.
struct MxLane {
    int E = 0, FF = 0, slots = 0, k_win = 0;
    float lim = 0.0f;             // SwiGLU clamp (0: none)
    bool band_q = true;           // FF % 32 == 0: quantize each gate/up band straight into hq
    bool act_copy = true;         // DS4_ACT_COPY: copy hq row to thread-local aligned stack buffer before down
    bool lpt_on = true;           // DS4_LANE_LPT: sort entries by token count desc in flow mode when ord == nullptr
    bool wave_on = false;         // DS4_LANE_WAVE=1: wave-balanced row blocks for small ne <= 2
    uint8_t* xq = nullptr;        // [k_win][mx_act_bytes(E)] quantized x for tok < k_win
    uint8_t* hq = nullptr;        // [slots][mx_act_bytes(FF)] quantized SwiGLU hidden activations
    uint8_t* xq_extra = nullptr;  // [slots][mx_act_bytes(E)] quantized x for tok >= k_win
    float* xhd = nullptr;         // [slots][FF] F32 SwiGLU buffer (used only when !band_q)
    float* yd = nullptr;          // [slots][E] F32 expert outputs
};

/// Quantizes every unique token activation referenced by `ents[0..ne-1]` into `c.xq` (for `0 <= t < c.k_win`) or
/// `c.xq_extra` (for `t >= c.k_win`, indexed by `en.slot0 + i`), matching `cpu_experts_mx` bit-for-bit.
inline void mx_quant_inputs(const MxLane& c, const float* x, size_t ldx, const LaneEnt* ents, int ne) {
    if (ne <= 0) return;
    const size_t xa = gguf::mx_act_bytes(c.E);
    bool done_stack[64] = {};
    std::vector<uint8_t> done_heap;
    if (c.k_win > 64) done_heap.assign((size_t) c.k_win, 0);
    for (int k = 0; k < ne; ++k) {
        const LaneEnt& en = ents[k];
        for (int i = 0; i < en.n; ++i) {
            const int t = en.tok[i];
            if (t >= 0 && t < c.k_win) {
                if (c.k_win <= 64) {
                    if (done_stack[t]) continue;
                    done_stack[t] = true;
                } else {
                    if (done_heap[(size_t) t]) continue;
                    done_heap[(size_t) t] = 1;
                }
                gguf::mx_quant(x + (size_t) t * ldx, c.E, c.xq + (size_t) t * xa);
            } else {
                gguf::mx_quant(x + (size_t) t * ldx, c.E, c.xq_extra + (size_t) (en.slot0 + i) * xa);
            }
        }
    }
}

/// Single-node (NH == 1) MXFP4 batch builder matching `cpu_experts_mx` arithmetic bit-for-bit.
/// Each entry writes strictly to its own `en.slot0 .. en.slot0 + en.n - 1` rows in `hq` / `xhd` / `yd` and uses its
/// own cache-line-aligned flow counter, so a warm batch on CCD0 and a cold batch on CCD1 execute concurrently with
/// zero data races and zero cross-CCD ticket or flow-counter bouncing.
template <class Part>
struct SingleNodeMxBatch {
    static_assert(maya::kernels::cpu::kExl3CpuMaxN <= gguf::kMxCpuMaxN, "a CPU-lane entry's tokens in one call");

    const MxLane* c = nullptr;
    const LaneEnt* ents = nullptr;
    int ne = 0;
    const Part* part = nullptr;
    Ccd0WarmTracker::MxFlowCnt* cnt = nullptr;
    int RB = 64, RD = 64;
    int GB = 0, DB = 0;
    int J0 = 0, J2 = 0;
    size_t gr = 0, dr = 0, xa = 0, ha = 0;

    SingleNodeMxBatch() = default;
    SingleNodeMxBatch(const MxLane& lane, const LaneEnt* e_in, int ne_in, const Part& p_in,
                      Ccd0WarmTracker::MxFlowCnt* cnt_in, int tier_threads, bool use_flow)
        : c(&lane), ents(e_in), ne(ne_in), part(&p_in), cnt(cnt_in) {
        if (ne <= 0) return;
        const int E = lane.E, FF = lane.FF;
        RB = lane_row_block(FF, ne, tier_threads, 0, 0, lane.wave_on, 32, 64);
        RD = lane_row_block(E, ne, tier_threads, 0, 0, lane.wave_on, 8, 96);
        GB = (FF + RB - 1) / RB;
        DB = (E + RD - 1) / RD;
        J0 = ne * GB;
        J2 = ne * DB;
        gr = (size_t) (E / 32) * 17;
        dr = (size_t) (FF / 32) * 17;
        xa = gguf::mx_act_bytes(E);
        ha = gguf::mx_act_bytes(FF);
        if (use_flow && cnt != nullptr) {
            for (int i = 0; i < ne; ++i) cnt[i].gu.store(0, std::memory_order_relaxed);
        }
    }

    int flow_jobs() const { return J0 + J2; }
    int step0_jobs() const { return J0; }
    int step2_jobs() const { return J2; }

    const void* x_act(const LaneEnt& en, int i) const {
        const int t = en.tok[i];
        return (t >= 0 && t < c->k_win) ? (c->xq + (size_t) t * xa) : (c->xq_extra + (size_t) (en.slot0 + i) * xa);
    }

    void run_step0(int j) const {
        const LaneEnt& en = ents[j / GB];
        const int E = c->E, FF = c->FF;
        const int r0 = (j % GB) * RB;
        const int r1 = std::min(FF, r0 + RB);
        const void* ap[gguf::kMxCpuMaxN];
        float yg[gguf::kMxCpuMaxN][64], yu[gguf::kMxCpuMaxN][64];   // RB <= 64
        float *gp[gguf::kMxCpuMaxN], *up[gguf::kMxCpuMaxN];
        for (int i = 0; i < en.n; ++i) {
            ap[i] = x_act(en, i);
            gp[i] = yg[i];
            up[i] = yu[i];
        }
        gguf::mx_rows((*part)(en, 0), gr, E, r0, r1, ap, en.n, gp);
        gguf::mx_rows((*part)(en, 1), gr, E, r0, r1, ap, en.n, up);
        const float lim = c->lim;
        const bool band_q = c->band_q;
        for (int i = 0; i < en.n; ++i) {
            float* h = band_q ? yg[i] : (c->xhd + (size_t) (en.slot0 + i) * FF + r0);
            for (int r = r0; r < r1; ++r) {
                float gv = yg[i][r - r0], uv = yu[i][r - r0];
                if (lim > 0.0f) {
                    gv = std::min(gv, lim);
                    uv = std::min(std::max(uv, -lim), lim);
                }
                h[r - r0] = gv / (1.0f + std::exp(-gv)) * uv;
            }
            if (band_q) gguf::mx_quant_blocks(h, r0 / 32, r1 / 32, c->hq + (size_t) (en.slot0 + i) * ha, FF);
        }
    }

    void run_quant1(int j) const {
        const LaneEnt& en = ents[j];
        const int FF = c->FF;
        for (int i = 0; i < en.n; ++i)
            gguf::mx_quant(c->xhd + (size_t) (en.slot0 + i) * FF, FF, c->hq + (size_t) (en.slot0 + i) * ha);
    }

    void run_step2(int j) const {
        const LaneEnt& en = ents[j / DB];
        const int E = c->E, FF = c->FF;
        const int r0 = (j % DB) * RD;
        const int r1 = std::min(E, r0 + RD);
        const void* ap[gguf::kMxCpuMaxN];
        float* yp[gguf::kMxCpuMaxN];
        constexpr size_t kAct = 3072;
        alignas(64) uint8_t abuf[gguf::kMxCpuMaxN * kAct];
        const bool act_copy = c->act_copy;
        for (int i = 0; i < en.n; ++i) {
            ap[i] = c->hq + (size_t) (en.slot0 + i) * ha;
            if (act_copy && ha <= kAct) {
                std::memcpy(abuf + (size_t) i * kAct, ap[i], ha);
                ap[i] = abuf + (size_t) i * kAct;
            }
            yp[i] = c->yd + (size_t) (en.slot0 + i) * E + r0;
        }
        gguf::mx_rows((*part)(en, 2), dr, FF, r0, r1, ap, en.n, yp);
    }

    void run_flow(int j) const {
        if (j < J0) {
            run_step0(j);
            cnt[j / GB].gu.fetch_add(1, std::memory_order_release);
            return;
        }
        j -= J0;
        const std::atomic<int>& gu = cnt[j / DB].gu;
        while (gu.load(std::memory_order_acquire) < GB) cpu_relax();
        run_step2(j);
    }
};

/// Single-node (NH == 1) untiered MXFP4 execution matching baseline `cpu_experts_mx` (`WARM=0`) bit-for-bit.
/// Used both as the single-tier fallback of `mx_experts_ccd0` and as the `WARM=0` oracle in unit tests.
template <class Part>
void mx_experts_untiered(const MxLane& c, const LaneEnt* ents, int ne, const Part& part, Pool& pool, const int* ord,
                         bool flow, std::vector<LaneEnt>& scratch, Ccd0WarmTracker::MxFlowCnt* cnt) {
    if (ne <= 0) return;
    const bool use_flow = flow && c.band_q && ne <= c.slots && cnt != nullptr;
    const LaneEnt* run_ents = ents;
    if (ord != nullptr || (use_flow && ne > 1 && c.lpt_on)) {
        scratch.resize((size_t) ne);
        for (int i = 0; i < ne; ++i) scratch[(size_t) i] = ents[ord != nullptr ? ord[i] : i];
        if (use_flow && ord == nullptr && ne > 1 && c.lpt_on) {
            std::stable_sort(scratch.begin(), scratch.end(),
                             [](const LaneEnt& a, const LaneEnt& b) { return a.n > b.n; });
        }
        run_ents = scratch.data();
    }
    SingleNodeMxBatch<Part> b(c, run_ents, ne, part, cnt, pool.size(), use_flow);
    if (use_flow) {
        pool.run(b.flow_jobs(), [&](int j) { b.run_flow(j); });
        return;
    }
    pool.run(b.step0_jobs(), [&](int j) { b.run_step0(j); });
    if (!c.band_q) {
        for (int j = 0; j < ne; ++j) b.run_quant1(j);
    }
    pool.run(b.step2_jobs(), [&](int j) { b.run_step2(j); });
}

/// Convenience wrapper for baseline `WARM=0` single-node MXFP4 execution (quantizes inputs then runs untiered).
template <class Part>
void mx_experts_single_node(const MxLane& c, const float* x, size_t ldx, const LaneEnt* ents, int ne, const Part& part,
                            Pool& pool, const int* ord = nullptr, bool flow = true) {
    if (ne <= 0) return;
    mx_quant_inputs(c, x, ldx, ents, ne);
    std::vector<LaneEnt> scratch;
    std::unique_ptr<Ccd0WarmTracker::MxFlowCnt[]> cnt;
    const bool need_cnt = flow && c.band_q && ne <= c.slots;
    if (need_cnt) cnt.reset(new Ccd0WarmTracker::MxFlowCnt[(size_t) ne]);
    mx_experts_untiered(c, ents, ne, part, pool, ord, flow, scratch, cnt.get());
}

/// Executes a single-node (NH == 1) MXFP4 window using CCD0 warm-cold tier pinning or per-CCD expert sharding on
/// `pool`, preserving 100% bit-exact parity with baseline `cpu_experts_mx` (`WARM=0`):
///   Split (1)         : warm entries on tier-0 (CCD0), cold entries on tier-1 (CCD1); optional cold_spill when nw==0.
///   CcdShard (4)      : LPT-shard whole experts independently across tier-0 (CCD0) and tier-1 (CCD1), bypassing tracker.
///   WarmPlusShard (5) : Split when nw > 0; when nw == 0 && nc >= 2, LPT-shard cold entries across CCD0 and CCD1.
template <class Part>
void mx_experts_ccd0(const MxLane& c, const float* x, size_t ldx, const LaneEnt* ents, int ne, const Part& part,
                     Pool& pool, const int* ord, bool flow, Ccd0WarmTracker& tracker, int layer) {
    if (ne <= 0) return;
    mx_quant_inputs(c, x, ldx, ents, ne);
    const bool use_flow = flow && c.band_q && ne <= c.slots;
    if (pool.tier_size(0) <= 0 || pool.tier_size(1) <= 0) {
        Ccd0WarmTracker::MxFlowCnt* cnt = use_flow ? tracker.ensure_mx_warm_cnt(ne) : nullptr;
        mx_experts_untiered(c, ents, ne, part, pool, ord, flow, tracker.shard_buf(), cnt);
        return;
    }

    std::vector<LaneEnt>& warm = tracker.warm_buf();
    std::vector<LaneEnt>& cold = tracker.cold_buf();
    const Ccd0Mode mode = tracker.config().mode;
    bool spill_to_0 = false;

    if (mode == Ccd0Mode::CcdShard) {
        if (ord != nullptr) {
            std::vector<LaneEnt>& tmp = tracker.shard_buf();
            tmp.resize((size_t) ne);
            for (int i = 0; i < ne; ++i) tmp[(size_t) i] = ents[ord[i]];
            shard_entries_by_tokens(tmp.data(), ne, warm, cold);
        } else {
            shard_entries_by_tokens(ents, ne, warm, cold);
        }
    } else {
        tracker.classify_and_record_batch(layer, ents, ne, warm, cold, ord);
        const int nw0 = (int) warm.size();
        const int nc0 = (int) cold.size();
        bool sharded_cold = false;
        if (mode == Ccd0Mode::WarmPlusShard) {
            if (nw0 == 0 && nc0 >= 2) {
                std::vector<LaneEnt>& tmp = tracker.shard_buf();
                tmp.assign(cold.begin(), cold.end());
                shard_entries_by_tokens(tmp.data(), nc0, warm, cold);
                tracker.note_cold_spill();
                sharded_cold = true;
            }
        } else {
            const int spill_thr = tracker.config().cold_spill;
            spill_to_0 = (nw0 == 0 && spill_thr > 0 && nc0 >= spill_thr);
            if (spill_to_0) tracker.note_cold_spill();
        }
        // Within each tier, honor DS4_LANE_LPT in flow mode unless an explicit caller order (`ord`) took precedence
        // or shard_entries_by_tokens already ordered both batches by descending token count.
        if (use_flow && ord == nullptr && c.lpt_on && !sharded_cold) {
            if (warm.size() > 1)
                std::stable_sort(warm.begin(), warm.end(),
                                 [](const LaneEnt& a, const LaneEnt& b) { return a.n > b.n; });
            if (cold.size() > 1)
                std::stable_sort(cold.begin(), cold.end(),
                                 [](const LaneEnt& a, const LaneEnt& b) { return a.n > b.n; });
        }
    }

    const int nw = (int) warm.size();
    const int nc = (int) cold.size();
    const int w0_thr = pool.tier_size(0);
    const int w1_thr = spill_to_0 ? (w0_thr + pool.tier_size(1)) : pool.tier_size(1);

    Ccd0WarmTracker::MxFlowCnt* cnt_w = (use_flow && nw > 0) ? tracker.ensure_mx_warm_cnt(nw) : nullptr;
    Ccd0WarmTracker::MxFlowCnt* cnt_c = (use_flow && nc > 0) ? tracker.ensure_mx_cold_cnt(nc) : nullptr;

    SingleNodeMxBatch<Part> bw(c, warm.data(), nw, part, cnt_w, w0_thr, use_flow);
    SingleNodeMxBatch<Part> bc(c, cold.data(), nc, part, cnt_c, w1_thr, use_flow);

    if (use_flow) {
        std::function<void(int)> fw = [&](int j) { bw.run_flow(j); };
        std::function<void(int)> fc = [&](int j) { bc.run_flow(j); };
        pool.run_tiered(bw.flow_jobs(), fw, bc.flow_jobs(), fc, spill_to_0);
        return;
    }
    {
        std::function<void(int)> fw = [&](int j) { bw.run_step0(j); };
        std::function<void(int)> fc = [&](int j) { bc.run_step0(j); };
        pool.run_tiered(bw.step0_jobs(), fw, bc.step0_jobs(), fc, spill_to_0);
    }
    if (!c.band_q) {
        for (int j = 0; j < nw; ++j) bw.run_quant1(j);
        for (int j = 0; j < nc; ++j) bc.run_quant1(j);
    }
    {
        std::function<void(int)> fw = [&](int j) { bw.run_step2(j); };
        std::function<void(int)> fc = [&](int j) { bc.run_step2(j); };
        pool.run_tiered(bw.step2_jobs(), fw, bc.step2_jobs(), fc, spill_to_0);
    }
}

}  // namespace maya::ds4
