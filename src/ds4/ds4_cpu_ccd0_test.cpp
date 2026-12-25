// src/ds4/ds4_cpu_ccd0_test.cpp - Unit tests for asymmetric L3 (CCD0 3D V-Cache) warm-cold tier pinning.
// Covers:
//   1. Sysfs L3 cache size parser and topology detector (7950X3D 98304K vs 32768K, symmetric no-op,
//      sub-64 MiB asymmetric no-op, offline CPUs, malformed inputs).
//   2. Env config parser (defaults, clamping, MAYA_ fallback, invalid values).
//   3. Ccd0WarmTracker stability, admit threshold, hysteresis promotion/eviction, capacity cap (6-7),
//      decay-driven replacement, and duplicate-expert batch consistency.
//   4. Pool::run_tiered tier isolation (warm strictly on tier 0, cold strictly on tier 1 unless spill_to_0).
//   5. Bit-exact numerical parity between baseline exl3_experts (DS4_CPU_CCD0_WARM=0) and
//      exl3_experts_ccd0 (DS4_CPU_CCD0_WARM=1) across steps & flow, split & uncut, k2 = 4/5/6,
//      warm-only, cold-only (isolated & spilled), mixed warm+cold, and duplicate experts in one call.
#include "ds4_cpu_ccd0.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace kc = maya::kernels::cpu;
using namespace maya::ds4;

static int g_fail = 0;

static void expect(bool ok, const std::string& msg) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

static void test_parse_cache_size() {
    uint64_t b = 0;
    expect(parse_cache_size_bytes("98304K", b) && b == 98304ull * 1024ull, "98304K");
    expect(parse_cache_size_bytes("32768K\n", b) && b == 32768ull * 1024ull, "32768K\\n");
    expect(parse_cache_size_bytes(" 96M ", b) && b == 96ull * 1024ull * 1024ull, "96M");
    expect(parse_cache_size_bytes("1G", b) && b == 1024ull * 1024ull * 1024ull, "1G");
    expect(parse_cache_size_bytes("67108864", b) && b == 67108864ull, "raw bytes");
    expect(parse_cache_size_bytes("64m", b) && b == 64ull * 1024ull * 1024ull, "lowercase m");
    expect(parse_cache_size_bytes("4096B", b) && b == 4096ull, "4096B");

    // Malformed / rejected
    expect(!parse_cache_size_bytes("", b), "empty");
    expect(!parse_cache_size_bytes("   ", b), "whitespace");
    expect(!parse_cache_size_bytes("0K", b), "zero");
    expect(!parse_cache_size_bytes("-98304K", b), "negative");
    expect(!parse_cache_size_bytes("98304KB", b), "multi-char suffix");
    expect(!parse_cache_size_bytes("98304X", b), "unknown suffix");
    expect(!parse_cache_size_bytes("abc", b), "alpha");
    expect(!parse_cache_size_bytes("98304K junk", b), "trailing junk");
    expect(!parse_cache_size_bytes("999999999999999999999G", b), "overflow");
}

static void test_topology_detection() {
    // Synthetic Ryzen 9 7950X3D matching bailey: CCD0 = 0-7,16-23 (98304K), CCD1 = 8-15,24-31 (32768K)
    std::vector<int> cpus32;
    for (int i = 0; i < 32; ++i) cpus32.push_back(i);
    auto read_7950x3d = [](int cpu) -> std::string {
        const int core = cpu % 16;
        return core < 8 ? "98304K\n" : "32768K\n";
    };
    const L3Topology t = detect_l3_topology(cpus32, read_7950x3d);
    expect(t.asymmetric, "7950X3D detected as asymmetric");
    expect(t.ccd0_l3_bytes == 96ull * 1024ull * 1024ull, "CCD0 96 MiB");
    expect(t.ccd1_l3_bytes == 32ull * 1024ull * 1024ull, "CCD1 32 MiB");
    expect(t.ccd0_cpus.size() == 16 && t.ccd1_cpus.size() == 16, "7950X3D 16+16 logical CPUs");
    expect(t.tier_of(0) == 0 && t.tier_of(7) == 0 && t.tier_of(16) == 0 && t.tier_of(23) == 0, "CCD0 tier 0");
    expect(t.tier_of(8) == 1 && t.tier_of(15) == 1 && t.tier_of(24) == 1 && t.tier_of(31) == 1, "CCD1 tier 1");
    expect(t.tier_of(99) == -1, "unknown cpu tier -1");

    // Symmetric CPU (no-op)
    const L3Topology sym = detect_l3_topology(cpus32, [](int) { return std::string("98304K\n"); });
    expect(!sym.asymmetric, "symmetric CPU must be no-op");
    expect(sym.tier_of(0) == -1, "symmetric tier_of == -1");

    // Asymmetric but below 64 MiB threshold (no-op)
    const L3Topology small = detect_l3_topology({0, 1, 2, 3}, [](int c) {
        return c < 2 ? std::string("32768K") : std::string("16384K");
    });
    expect(!small.asymmetric, "sub-64 MiB asymmetric must be no-op");

    // Offline CPU skipped cleanly
    const L3Topology off = detect_l3_topology({0, 1, 2, 8, 9}, [](int c) {
        if (c == 1) return std::string();   // offline / missing
        return c < 8 ? std::string("98304K") : std::string("32768K");
    });
    expect(off.asymmetric && off.ccd0_cpus == std::vector<int>({0, 2}) && off.ccd1_cpus == std::vector<int>({8, 9}),
           "offline CPU skipped cleanly");

    // Malformed sysfs input -> safe no-op
    const L3Topology bad = detect_l3_topology({0, 1, 8, 9}, [](int c) {
        if (c == 8) return std::string("not-a-size");
        return c < 8 ? std::string("98304K") : std::string("32768K");
    });
    expect(!bad.asymmetric, "malformed sysfs must be no-op");

    // Empty allowed list
    expect(!detect_l3_topology({}, read_7950x3d).asymmetric, "empty cpu list");

    // Real filesystem round-trip using a temporary sysfs-shaped directory
    const auto tmp = std::filesystem::temp_directory_path() / "maya_ccd0_sysfs_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    for (int c : {0, 1, 8, 9}) {
        const auto dir = tmp / ("cpu" + std::to_string(c)) / "cache" / "index3";
        std::filesystem::create_directories(dir, ec);
        std::ofstream f(dir / "size");
        f << (c < 8 ? "98304K\n" : "32768K\n");
    }
    const L3Topology fs_topo = detect_host_l3_topology({}, tmp.string());
    std::filesystem::remove_all(tmp, ec);
    expect(fs_topo.asymmetric && fs_topo.ccd0_cpus == std::vector<int>({0, 1}) &&
               fs_topo.ccd1_cpus == std::vector<int>({8, 9}),
           "sysfs directory enumeration round-trip");

    // CCD0-only CPU selection (modes 2 & 3) matching bailey 7950X3D layout
    std::vector<maya::ds4::os::Core> cores;
    for (int i = 0; i < 16; ++i) cores.push_back({{i, i + 16}, 0});
    const std::vector<int> ccd0_phys = select_ccd0_cpus(cores, t, false);
    const std::vector<int> ccd0_smt = select_ccd0_cpus(cores, t, true);
    expect(ccd0_phys == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}), "select_ccd0_cpus physical cores 0..7");
    expect(ccd0_smt == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23}),
           "select_ccd0_cpus primaries then SMT siblings");
    expect(select_ccd0_cpus(cores, sym, true).empty(), "select_ccd0_cpus empty on symmetric L3");
}

static void test_config_parsing() {
    const Ccd0Config def = ccd0_config_from_env([](const char*) { return nullptr; });
    expect(!def.enabled && def.mode == Ccd0Mode::Off && def.slots == 6 && def.cold_spill == 0 &&
               def.decay_every == 128 && def.admit_min == 2.0f && def.promote_margin == 1.0f && !def.stats,
           "default config");

    for (int m = 1; m <= 5; ++m) {
        const std::string ms = std::to_string(m);
        const Ccd0Config cm = ccd0_config_from_env([&](const char* k) -> const char* {
            return std::strcmp(k, "DS4_CPU_CCD0_WARM") == 0 ? ms.c_str() : nullptr;
        });
        expect(cm.enabled && cm.mode == static_cast<Ccd0Mode>(m), "mode " + ms + " parsed");
    }

    for (const char* bad_m : {"0", "6", "-1", "1x", "abc", ""}) {
        const Ccd0Config cm = ccd0_config_from_env([&](const char* k) -> const char* {
            return std::strcmp(k, "DS4_CPU_CCD0_WARM") == 0 ? bad_m : nullptr;
        });
        expect(!cm.enabled && cm.mode == Ccd0Mode::Off, std::string("invalid mode rejected: ") + bad_m);
    }

    std::map<std::string, std::string> env = {
        {"DS4_CPU_CCD0_WARM", "5"},
        {"DS4_CPU_CCD0_SLOTS", "7"},
        {"DS4_CPU_CCD0_COLD_SPILL", "12"},
        {"DS4_CPU_CCD0_DECAY", "64"},
        {"DS4_CPU_CCD0_ADMIT", "3.0"},
        {"DS4_CPU_CCD0_MARGIN", "1.5"},
        {"DS4_CPU_CCD0_STATS", "1"},
        {"DS4_CPU_CCD0_SEED_PROFILE", "1"},
    };
    const Ccd0Config c = ccd0_config_from_env([&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    });
    expect(c.enabled && c.mode == Ccd0Mode::WarmPlusShard && c.slots == 7 && c.cold_spill == 12 && c.decay_every == 64 &&
               c.admit_min == 3.0f && c.promote_margin == 1.5f && c.stats && c.seed_profile,
           "custom config");

    std::map<std::string, std::string> bad_env = {
        {"DS4_CPU_CCD0_WARM", "0"},
        {"DS4_CPU_CCD0_SLOTS", "999"},
        {"DS4_CPU_CCD0_COLD_SPILL", "-5"},
        {"DS4_CPU_CCD0_DECAY", "0"},
        {"DS4_CPU_CCD0_ADMIT", "0.2"},
        {"DS4_CPU_CCD0_MARGIN", "-1.0"},
    };
    const Ccd0Config bc = ccd0_config_from_env([&](const char* k) -> const char* {
        auto it = bad_env.find(k);
        return it == bad_env.end() ? nullptr : it->second.c_str();
    });
    expect(!bc.enabled && bc.slots == 32 && bc.cold_spill == 0 && bc.decay_every == 128 &&
               bc.admit_min == 2.0f && bc.promote_margin == 1.0f,
           "clamping / invalid config fallback");
}

static void test_warm_tracker() {
    Ccd0Config cfg;
    cfg.enabled = true;
    cfg.slots = 6;
    cfg.decay_every = 32;
    cfg.admit_min = 2.0f;
    cfg.promote_margin = 1.0f;
    Ccd0WarmTracker tr(cfg);

    // 1-hit scans must never enter CCD0 warm set (admit_min = 2.0).
    for (int e = 0; e < 20; ++e) {
        expect(!tr.is_warm(0, 100 + e), "1-hit cold before record");
        tr.record(0, 100 + e, false);
        expect(!tr.is_warm(0, 100 + e), "1-hit scan stays cold");
    }
    expect(tr.stats().warm_count == 0, "zero warm after 1-hit scans");

    // Promote 6 warm experts (layer 1, experts 0..5) with 3 hits each -> fills capacity = 6.
    for (int round = 0; round < 3; ++round)
        for (int e = 0; e < 6; ++e) tr.record(1, e, tr.is_warm(1, e));
    expect(tr.stats().warm_count == 6, "capacity capped at 6");
    for (int e = 0; e < 6; ++e) expect(tr.is_warm(1, e), "expert 0..5 warm");

    // Capacity cap holds: a 7th expert hit twice (score 2.0) must NOT evict stronger warm experts (score >= 3.0).
    tr.record(2, 7, false);
    tr.record(2, 7, false);
    expect(!tr.is_warm(2, 7), "weak challenger blocked by hysteresis");
    expect(tr.stats().warm_count == 6, "capacity stays 6");

    // Duplicate entries of the same (layer, expert) in one batch must get the same tier decision.
    LaneEnt dup[3];
    dup[0].e = 99; dup[0].n = 1; dup[0].slot0 = 0;
    dup[1].e = 99; dup[1].n = 1; dup[1].slot0 = 1;
    dup[2].e = 0;  dup[2].n = 1; dup[2].slot0 = 2;
    std::vector<LaneEnt> w, co;
    // Prime (layer 3, expert 99) with 1 hit so a single record would hit admit_min, verifying batch-first classification!
    tr.record(3, 99, false);
    tr.classify_and_record_batch(3, dup, 3, w, co);
    expect(w.empty() && co.size() == 3, "duplicate expert in same batch stays consistently cold");

    // Now test decay allowing a new hot working set to replace an old idle set.
    Ccd0WarmTracker tr2(cfg);
    for (int r = 0; r < 4; ++r)
        for (int e = 0; e < 6; ++e) tr2.record(0, e, tr2.is_warm(0, e));
    for (int e = 0; e < 6; ++e) expect(tr2.is_warm(0, e), "old set warm");

    // Pump new experts (10..15) repeatedly across several decay windows.
    for (int r = 0; r < 20; ++r)
        for (int e = 10; e < 16; ++e) tr2.record(0, e, tr2.is_warm(0, e));
    expect(tr2.stats().decays > 0, "decay executed");
    expect(tr2.stats().evictions >= 6, "old warm set evicted after decay");
    for (int e = 10; e < 16; ++e) expect(tr2.is_warm(0, e), "new working set promoted to CCD0");
    for (int e = 0; e < 6; ++e) expect(!tr2.is_warm(0, e), "old working set demoted");

    // Profile seeding: deduplicates, clamps at cfg.slots, and gives immediate warm hit on first access.
    Ccd0WarmTracker tr_seed(cfg);
    std::vector<std::pair<int, int>> seed_pairs = {
        {1, 10}, {2, 20}, {1, 10}, {3, 30}, {4, 40}, {5, 50}, {6, 60}, {7, 70}, {8, 80}};
    const int seeded = tr_seed.seed_warm(seed_pairs);
    expect(seeded == 6 && tr_seed.stats().warm_count == 6, "seed_warm deduplicates and clamps at slots");
    expect(tr_seed.is_warm(1, 10) && tr_seed.is_warm(6, 60) && !tr_seed.is_warm(7, 70), "seed_warm entries active");
    LaneEnt sb[2];
    sb[0].e = 10; sb[0].n = 1; sb[0].slot0 = 0;
    sb[1].e = 99; sb[1].n = 1; sb[1].slot0 = 1;
    std::vector<LaneEnt> sw, sc;
    tr_seed.classify_and_record_batch(1, sb, 2, sw, sc);
    expect(sw.size() == 1 && sw[0].e == 10 && sc.size() == 1 && sc[0].e == 99 && tr_seed.stats().warm_hits == 1,
           "seeded expert hits warm on first access");
}

static void test_shard_entries() {
    std::vector<LaneEnt> b0, b1;
    // ne == 1 must go strictly to tier 1 (CCD1)
    LaneEnt one;
    one.e = 42; one.n = 3; one.slot0 = 0;
    shard_entries_by_tokens(&one, 1, b0, b1);
    expect(b0.empty() && b1.size() == 1 && b1[0].e == 42, "ne=1 routed strictly to CCD1");

    // ne = 2..12: balanced disjoint union preserving every LaneEnt
    for (int ne = 2; ne <= 12; ++ne) {
        std::vector<LaneEnt> ents((size_t) ne);
        int total_toks = 0;
        for (int i = 0; i < ne; ++i) {
            ents[(size_t) i].e = i + 1;
            ents[(size_t) i].n = 1 + ((i * 5 + 3) % 8);
            ents[(size_t) i].slot0 = total_toks;
            total_toks += ents[(size_t) i].n;
        }
        shard_entries_by_tokens(ents.data(), ne, b0, b1);
        expect(!b0.empty() && !b1.empty() && (int) (b0.size() + b1.size()) == ne, "shard disjoint non-empty union");
        int w0 = 0, w1 = 0;
        std::vector<int> seen((size_t) ne + 1, 0);
        for (const LaneEnt& x : b0) { w0 += x.n; ++seen[(size_t) x.e]; }
        for (const LaneEnt& x : b1) { w1 += x.n; ++seen[(size_t) x.e]; }
        for (int i = 1; i <= ne; ++i) expect(seen[(size_t) i] == 1, "each entry appears exactly once");
        expect(w0 + w1 == total_toks && std::abs(w0 - w1) <= 8, "LPT token balance holds");
    }
}

static void test_pool_tier_isolation() {
    // 4 workers: workers 0,1 = tier 0; workers 2,3 = tier 1; caller = tier 0 (total: 3 tier-0, 2 tier-1).
    Pool pool(4, {}, 200, {0, 0, 1, 1});
    pool.set_caller_tier(0);
    expect(pool.tier_size(0) == 3 && pool.tier_size(1) == 2, "tier sizes 3 and 2");

    std::atomic<int> c0{0}, c1{0};
    // Verify mixed warm/cold runs each lane completely AND strictly isolates thread sets between tier 0 and tier 1.
    const std::thread::id caller_id = std::this_thread::get_id();
    std::vector<std::thread::id> tid0(32), tid1(32);
    std::vector<int> seen0(32, 0), seen1(32, 0);
    std::function<void(int)> f0 = [&](int j) {
        tid0[(size_t) j] = std::this_thread::get_id();
        seen0[(size_t) j] = 1;
        c0.fetch_add(1, std::memory_order_relaxed);
    };
    std::function<void(int)> f1 = [&](int j) {
        tid1[(size_t) j] = std::this_thread::get_id();
        seen1[(size_t) j] = 1;
        c1.fetch_add(1, std::memory_order_relaxed);
    };
    pool.run_tiered(32, f0, 32, f1, false);
    expect(c0.load() == 32 && c1.load() == 32, "mixed run_tiered completes all jobs");
    for (int i = 0; i < 32; ++i) expect(seen0[(size_t) i] == 1 && seen1[(size_t) i] == 1, "every job ran once");
    bool overlap = false;
    bool caller_in_cold = false;
    for (int i = 0; i < 32; ++i) {
        if (tid1[(size_t) i] == caller_id) caller_in_cold = true;
        for (int k = 0; k < 32; ++k)
            if (tid0[(size_t) i] == tid1[(size_t) k]) overlap = true;
    }
    expect(!overlap, "tier 0 and tier 1 worker sets must be completely disjoint when spill_to_0=false");
    expect(!caller_in_cold, "tier-0 caller must never execute cold jobs when spill_to_0=false");

    // Verify cold-only with spill_to_0=false completes without touching caller (tier 0) or hanging.
    c0.store(0);
    c1.store(0);
    std::fill(tid1.begin(), tid1.end(), std::thread::id{});
    pool.run_tiered(0, f0, 24, f1, false);
    expect(c0.load() == 0 && c1.load() == 24, "cold-only isolated completes");
    bool cold_only_caller = false;
    for (int i = 0; i < 24; ++i)
        if (tid1[(size_t) i] == caller_id) cold_only_caller = true;
    expect(!cold_only_caller, "tier-0 caller must stay off cold-only batch when spill_to_0=false");

    // Verify warm-only completes cleanly on tier 0.
    c0.store(0);
    c1.store(0);
    pool.run_tiered(24, f0, 0, f1, false);
    expect(c0.load() == 24 && c1.load() == 0, "warm-only completes");

    // Verify cold-only with spill_to_0=true completes cleanly (and allows caller to help).
    c0.store(0);
    c1.store(0);
    pool.run_tiered(0, f0, 24, f1, true);
    expect(c0.load() == 0 && c1.load() == 24, "cold-only spilled completes");

    // Verify standard untiered run() still works after run_tiered().
    std::atomic<int> cu{0};
    pool.run(40, [&](int) { cu.fetch_add(1, std::memory_order_relaxed); });
    expect(cu.load() == 40, "untiered run() after run_tiered()");
}

static void test_exl3_bit_exact_parity() {
    constexpr int E = 1280, FF = 768, kWin = 16, S = 64, kExp = 10;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rs(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t) kWin * E);
    for (auto& v : x) v = nd(rs);

    Pool pool(7, {}, 200, {0, 0, 0, 1, 1, 1, 1});   // 4 tier-0 (caller + 3), 4 tier-1
    pool.set_caller_tier(0);
    auto nodes = [&](int n, const std::function<void(int)>* f, int) { pool.run(n, f[0]); };
    auto nophase = [](int) {};

    long cases = 0, diffs = 0;
    for (const int k2 : {4, 5, 6}) {   // 2.0, 2.5, 3.0 bpw
        const int GQ = E / 256, DQ = FF / 128;
        const size_t w_gu = (size_t) (E / 16) * (FF / 16) * 4 * k2;
        const size_t w_d = (size_t) (FF / 16) * (E / 16) * 4 * k2;
        const size_t w_exp = 2 * w_gu + w_d;
        std::vector<uint32_t> tr((size_t) kExp * w_exp);
        std::mt19937 wr(101 + k2);
        for (auto& w : tr) w = (uint32_t) wr();

        std::vector<uint16_t> suh_gu((size_t) kExp * 2 * E), svh_gu((size_t) kExp * 2 * FF);
        std::vector<uint16_t> suh_d((size_t) kExp * FF), svh_d((size_t) kExp * E);
        auto sc = [](int e, int r, int col) { return (uint16_t) (0x3800 + ((e * 211 + r * 397 + col * 17) % 0x800)); };
        for (int e = 0; e < kExp; ++e) {
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < E; ++i) suh_gu[((size_t) e * 2 + r) * E + i] = sc(e, r, i);
                for (int i = 0; i < FF; ++i) svh_gu[((size_t) e * 2 + r) * FF + i] = sc(e, r + 3, i);
            }
            for (int i = 0; i < FF; ++i) suh_d[(size_t) e * FF + i] = sc(e, 2, i);
            for (int i = 0; i < E; ++i) svh_d[(size_t) e * E + i] = sc(e, 5, i);
        }

        auto part = [&](int e, int, int r) {
            kc::Exl3Part p;
            const uint32_t* b = tr.data() + (size_t) e * w_exp;
            p.k2 = k2;
            if (r < 2) {
                p.trellis = b + (size_t) r * w_gu;
                p.suh = suh_gu.data() + ((size_t) e * 2 + r) * E;
                p.svh = svh_gu.data() + ((size_t) e * 2 + r) * FF;
                p.k = E;
                p.n = FF;
            } else {
                p.trellis = b + 2 * w_gu;
                p.suh = suh_d.data() + (size_t) e * FF;
                p.svh = svh_d.data() + (size_t) e * E;
                p.k = FF;
                p.n = E;
            }
            return p;
        };

        std::vector<float> xh((size_t) S * 2 * E), xsb((size_t) S * 2 * (E / 128)),
            acc((size_t) S * 2 * GQ * FF), xhd((size_t) S * FF), xsd((size_t) S * (FF / 128)),
            accd((size_t) S * DQ * E), yd((size_t) S * E);
        Exl3Lane c;
        c.E = E;
        c.FF = FF;
        c.NH = 1;
        c.ff_off[0] = 0;
        c.ff_n[0] = FF;
        c.ff_stride = FF;
        c.slots = S;
        c.lim = 10.0f;
        c.xh = xh.data();
        c.xsb = xsb.data();
        c.acc = acc.data();
        c.xhd = xhd.data();
        c.xsd = xsd.data();
        c.accd = accd.data();
        c.yd = yd.data();
        c.alloc_counters(1);

        auto poison = [&] {
            std::fill(xh.begin(), xh.end(), nan);
            std::fill(xsb.begin(), xsb.end(), nan);
            std::fill(acc.begin(), acc.end(), nan);
            std::fill(xhd.begin(), xhd.end(), nan);
            std::fill(xsd.begin(), xsd.end(), nan);
            std::fill(accd.begin(), accd.end(), nan);
            std::fill(yd.begin(), yd.end(), nan);
        };

        // Test batches: all-cold, all-warm, mixed warm+cold, duplicate expert across two entries
        std::vector<std::vector<LaneEnt>> batches;
        {   // 1. all-cold (experts 6,7,8)
            std::vector<LaneEnt> b(3);
            for (int i = 0; i < 3; ++i) {
                b[i].e = 6 + i; b[i].n = 1 + i; b[i].slot0 = i == 0 ? 0 : b[i - 1].slot0 + b[i - 1].n;
                for (int t = 0; t < b[i].n; ++t) b[i].tok[t] = (i * 3 + t) % kWin;
            }
            batches.push_back(b);
        }
        {   // 2. all-warm (experts 0,1,2)
            std::vector<LaneEnt> b(3);
            for (int i = 0; i < 3; ++i) {
                b[i].e = i; b[i].n = 2; b[i].slot0 = i * 2;
                b[i].tok[0] = i; b[i].tok[1] = (i + 5) % kWin;
            }
            batches.push_back(b);
        }
        {   // 3. mixed warm+cold + duplicate warm expert across 2 entries
            std::vector<LaneEnt> b(5);
            b[0].e = 0; b[0].n = 8; b[0].slot0 = 0;
            for (int t = 0; t < 8; ++t) b[0].tok[t] = t;
            b[1].e = 0; b[1].n = 3; b[1].slot0 = 8;
            for (int t = 0; t < 3; ++t) b[1].tok[t] = 8 + t;
            b[2].e = 6; b[2].n = 1; b[2].slot0 = 11; b[2].tok[0] = 11;
            b[3].e = 1; b[3].n = 4; b[3].slot0 = 12;
            for (int t = 0; t < 4; ++t) b[3].tok[t] = (12 + t) % kWin;
            b[4].e = 7; b[4].n = 2; b[4].slot0 = 16; b[4].tok[0] = 14; b[4].tok[1] = 15;
            batches.push_back(b);
        }
        {   // 4. single cold expert (tests split_cols path)
            std::vector<LaneEnt> b(1);
            b[0].e = 9; b[0].n = 1; b[0].slot0 = 0; b[0].tok[0] = 3;
            batches.push_back(b);
        }

        for (const Ccd0Mode mode : {Ccd0Mode::Split, Ccd0Mode::CcdShard, Ccd0Mode::WarmPlusShard})
            for (const bool flow : {false, true})
                for (const int split_w : {0, 8})
                    for (const int cold_spill : {0, 1})
                        for (const auto& b : batches) {
                            if (mode != Ccd0Mode::Split && cold_spill != 0) continue;
                            int rows = 0;
                            for (const LaneEnt& en : b) rows = std::max(rows, en.slot0 + en.n);

                            // Reference baseline (DS4_CPU_CCD0_WARM=0)
                            c.split_w = 0;
                            poison();
                            exl3_experts(c, x.data(), E, b.data(), (int) b.size(), part, nodes, nophase, false);
                            std::vector<float> ref(yd.begin(), yd.begin() + (size_t) rows * E);

                            // Candidate (mode 1/4/5) with experts 0,1,2 warmed
                            Ccd0Config cfg;
                            cfg.enabled = true;
                            cfg.mode = mode;
                            cfg.slots = 6;
                            cfg.cold_spill = cold_spill;
                            Ccd0WarmTracker tracker(cfg);
                            if (mode != Ccd0Mode::CcdShard) {
                                for (int r = 0; r < 3; ++r)
                                    for (int e = 0; e < 3; ++e) tracker.record(0, e, tracker.is_warm(0, e));
                            }

                            c.split_w = split_w;
                            poison();
                            exl3_experts_ccd0(c, x.data(), E, b.data(), (int) b.size(), part, pool, nophase, flow,
                                              tracker, 0);
                            ++cases;
                            if (std::memcmp(ref.data(), yd.data(), ref.size() * sizeof(float)) != 0) {
                                ++diffs;
                                size_t idx = 0;
                                while (idx < ref.size() && std::memcmp(&ref[idx], &yd[idx], 4) == 0) ++idx;
                                std::fprintf(stderr,
                                             "PARITY FAIL mode=%d k2=%d flow=%d split_w=%d spill=%d ne=%zu idx=%zu: "
                                             "ref=%.9g got=%.9g\n",
                                             (int) mode, k2, (int) flow, split_w, cold_spill, b.size(), idx,
                                             ref[idx], yd[idx]);
                            }
                        }

        // Single-tier pool regression check (#42 P1 #4): must fall back to untiered exl3_experts without deadlocking
        // and preserve bit-exact output.
        {
            Pool single_tier(3, {}, 200, {0, 0, 0});
            single_tier.set_caller_tier(0);
            expect(single_tier.tier_size(0) == 4 && single_tier.tier_size(1) == 0, "single-tier pool sizes 4 and 0");
            const auto& b = batches[2];
            int rows = 0;
            for (const LaneEnt& en : b) rows = std::max(rows, en.slot0 + en.n);
            c.split_w = 0;
            poison();
            exl3_experts(c, x.data(), E, b.data(), (int) b.size(), part, nodes, nophase, false);
            std::vector<float> ref(yd.begin(), yd.begin() + (size_t) rows * E);

            Ccd0Config cfg;
            cfg.enabled = true;
            cfg.slots = 6;
            Ccd0WarmTracker tracker(cfg);
            for (int r = 0; r < 3; ++r)
                for (int e = 0; e < 3; ++e) tracker.record(0, e, tracker.is_warm(0, e));
            poison();
            exl3_experts_ccd0(c, x.data(), E, b.data(), (int) b.size(), part, single_tier, nophase, true, tracker, 0);
            ++cases;
            if (std::memcmp(ref.data(), yd.data(), ref.size() * sizeof(float)) != 0) {
                ++diffs;
                std::fprintf(stderr, "PARITY FAIL single-tier fallback k2=%d\n", k2);
            }
        }
    }
    std::printf("exl3 parity: %ld cases, %ld diffs (tier %d)\n", cases, diffs, kc::exl3_cpu_tier());
    expect(cases > 0 && diffs == 0, "all EXL3 CCD0 parity cases bit-exact");
}

int main() {
    test_parse_cache_size();
    test_topology_detection();
    test_config_parsing();
    test_warm_tracker();
    test_shard_entries();
    test_pool_tier_isolation();
    test_exl3_bit_exact_parity();
    std::printf("%s\n", g_fail == 0 ? "ds4_cpu_ccd0_test: ok" : "ds4_cpu_ccd0_test: FAIL");
    return g_fail == 0 ? 0 : 1;
}
