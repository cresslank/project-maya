// tests/ds4_engram_io_test.cpp - unit tests for maya::ds4::EngramIo, EngramLruCache, PinnedScaleBuffer,
// Linux O_DIRECT reader + fallback, and DS4_EG_THREADS parsing/clamping (CPU-only, no GPU or model required).
#include "../src/ds4/ds4_engram_io.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using maya::ds4::EgBatch;
using maya::ds4::EgDedupTable;
using maya::ds4::EgRead;
using maya::ds4::EgReader;
using maya::ds4::EngramAsyncInserter;
using maya::ds4::EngramIo;
using maya::ds4::EngramLruCache;
using maya::ds4::EngramLruSizing;
using maya::ds4::PinnedScaleBuffer;

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);                     \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

uint8_t weight_byte(uint64_t row, size_t j) {
    return static_cast<uint8_t>((row * 131ULL + static_cast<uint64_t>(j) * 17ULL + 29ULL) & 0xffULL);
}

uint8_t scale_byte(uint64_t row, size_t j) {
    return static_cast<uint8_t>(((row * 73ULL) ^ (row >> 7) ^ (static_cast<uint64_t>(j) * 41ULL + 11ULL)) & 0xffULL);
}

std::string make_temp_path(const std::string& dir, const char* suffix) {
#if defined(_WIN32)
    return dir + "\\ds4_engram_io_test_" + suffix;
#else
    return dir + "/ds4_engram_io_test_" + std::to_string(static_cast<long long>(::getpid())) + "_" + suffix;
#endif
}

// Finds a writable directory that supports real Linux O_DIRECT when available (falls back to /tmp otherwise).
std::string find_odirect_dir(bool& supports_odirect) {
    supports_odirect = false;
#if defined(__linux__)
    std::vector<std::string> candidates;
    if (const char* env_dir = std::getenv("DS4_TEST_ODIRECT_DIR"); env_dir != nullptr && *env_dir != '\0') {
        candidates.emplace_back(env_dir);
    }
    candidates.emplace_back("/var/tmp");
    candidates.emplace_back("/srv/gen5/tmp");
    candidates.emplace_back(".");
    candidates.emplace_back("/tmp");

    for (const std::string& dir : candidates) {
        const std::string probe = make_temp_path(dir, "odirect_probe.bin");
        {
            std::ofstream f(probe, std::ios::binary | std::ios::trunc);
            if (!f) continue;
            std::vector<uint8_t> zeros(8192, 0x5A);
            f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
            if (!f.good()) {
                std::remove(probe.c_str());
                continue;
            }
        }
        int err = 0;
        const int fd = maya::ds4::detail::open_odirect_probed(probe, 0ULL, 256u, &err);
        std::remove(probe.c_str());
        if (fd >= 0) {
            ::close(fd);
            supports_odirect = true;
            return dir;
        }
    }
    return "/tmp";
#elif defined(_WIN32)
    const char* tmp = std::getenv("TEMP");
    return (tmp != nullptr && *tmp != '\0') ? std::string(tmp) : std::string(".");
#else
    return "/tmp";
#endif
}

void test_env_parsers_and_eg_threads() {
    // DS4_ENGRAM_LRU_MB: default 0 (disabled), 49152 (48 GiB) and beyond supported, clamped at kMaxLruMb
    CHECK(EngramIo::parse_lru_mb(nullptr, 0) == 0ULL, "lru default 0 on null");
    CHECK(EngramIo::parse_lru_mb("", 0) == 0ULL, "lru default 0 on empty");
    CHECK(EngramIo::parse_lru_mb("0", 64) == 0ULL, "lru 0 disables");
    CHECK(EngramIo::parse_lru_mb("-5", 64) == 0ULL, "lru negative disables");
    CHECK(EngramIo::parse_lru_mb("49152", 0) == 49152ULL, "lru supports 49152 MiB (48 GiB)");
    CHECK(EngramIo::parse_lru_mb("65536", 0) == 65536ULL, "lru supports 65536 MiB (64 GiB)");
    CHECK(EngramIo::parse_lru_mb(" 49152 ", 0) == 49152ULL, "lru trims surrounding whitespace");
    CHECK(EngramIo::parse_lru_mb("999999999", 0) == EngramIo::kMaxLruMb, "lru clamped at kMaxLruMb");
    CHECK(EngramIo::parse_lru_mb("abc", 0) == 0ULL, "lru invalid string keeps default");
    CHECK(EngramIo::parse_lru_mb("49152mb", 0) == 0ULL, "lru trailing garbage keeps default");

    // Boolean parsers (DS4_ENGRAM_ODIRECT, DS4_ENGRAM_PIN_SCALES)
    CHECK(EngramIo::parse_bool_env(nullptr, false) == false, "bool default false");
    CHECK(EngramIo::parse_bool_env(nullptr, true) == true, "bool default true");
    CHECK(EngramIo::parse_bool_env("", false) == false, "bool empty keeps default");
    CHECK(EngramIo::parse_bool_env("0", true) == false, "bool 0");
    CHECK(EngramIo::parse_bool_env("off", true) == false, "bool off");
    CHECK(EngramIo::parse_bool_env("FALSE", true) == false, "bool FALSE");
    CHECK(EngramIo::parse_bool_env("no", true) == false, "bool no");
    CHECK(EngramIo::parse_bool_env("1", false) == true, "bool 1");
    CHECK(EngramIo::parse_bool_env("on", false) == true, "bool on");
    CHECK(EngramIo::parse_bool_env("true", false) == true, "bool true");
    CHECK(EngramIo::parse_bool_env("YES", false) == true, "bool YES");

    // DS4_EG_THREADS parsing & [1, 64] clamping
    CHECK(EngramIo::parse_eg_threads(nullptr, 64) == 64, "eg_threads null keeps default 64");
    CHECK(EngramIo::parse_eg_threads("", 32) == 32, "eg_threads empty keeps default 32");
    CHECK(EngramIo::parse_eg_threads(nullptr, 128) == 64, "eg_threads clamps default high");
    CHECK(EngramIo::parse_eg_threads(nullptr, 0) == 1, "eg_threads clamps default low");
    CHECK(EngramIo::parse_eg_threads("1", 64) == 1, "eg_threads min 1");
    CHECK(EngramIo::parse_eg_threads("12", 64) == 12, "eg_threads 12");
    CHECK(EngramIo::parse_eg_threads("16", 64) == 16, "eg_threads 16");
    CHECK(EngramIo::parse_eg_threads("64", 16) == 64, "eg_threads max 64");
    CHECK(EngramIo::parse_eg_threads(" 16 ", 64) == 16, "eg_threads whitespace");
    CHECK(EngramIo::parse_eg_threads("0", 64) == 1, "eg_threads 0 clamps to 1");
    CHECK(EngramIo::parse_eg_threads("-8", 64) == 1, "eg_threads negative clamps to 1");
    CHECK(EngramIo::parse_eg_threads("65", 16) == 64, "eg_threads 65 clamps to 64");
    CHECK(EngramIo::parse_eg_threads("999999", 16) == 64, "eg_threads large clamps to 64");
    CHECK(EngramIo::parse_eg_threads("abc", 32) == 32, "eg_threads invalid keeps default");
    CHECK(EngramIo::parse_eg_threads("16x", 32) == 32, "eg_threads trailing garbage keeps default");
}

void test_64bit_lru_sizing_48gb_and_beyond() {
    // kdesk lossless MXFP4 Engram geometry:
    //   layer 1:  384,006,168 rows x (256 B F8_E4M3 + 8 B F8_E8M0) = 264 B/row
    //   layer 14: 384,016,682 rows x (256 B F8_E4M3 + 8 B F8_E8M0) = 264 B/row
    //   total rows = 768,022,850
    constexpr uint64_t kRowBytes = 264ULL;
    constexpr uint64_t kTotalRows = 384006168ULL + 384016682ULL;
    constexpr uint64_t kBudget48G = 49152ULL << 20;  // 51,539,607,552 bytes (> 12x UINT32_MAX)

    const EngramLruSizing s48 = EngramIo::compute_lru_sizing(kBudget48G, kRowBytes, kTotalRows);
    CHECK(!s48.overflow, "48 GiB sizing does not overflow");
    CHECK(s48.bytes_per_set == sizeof(EngramLruCache::SetMeta) + 8ULL * kRowBytes, "exact bytes_per_set");
    CHECK(s48.n_sets == kBudget48G / s48.bytes_per_set, "exact 64-bit set count at 48 GiB");
    CHECK(s48.n_sets > 20000000ULL, "48 GiB has >20M sets");
    CHECK(s48.capacity_rows == s48.n_sets * 8ULL, "exact 8-way row capacity");
    CHECK(s48.capacity_rows > 180000000ULL, "48 GiB caches >180M rows");
    CHECK(s48.payload_bytes > (1ULL << 32) * 11ULL, "48 GiB payload exceeds 44 GiB without 32-bit truncation");
    CHECK(s48.total_bytes == s48.meta_bytes + s48.payload_bytes, "total bytes = meta + payload");
    CHECK(s48.total_bytes <= kBudget48G, "48 GiB strictly respects budget");
    CHECK(kBudget48G - s48.total_bytes < s48.bytes_per_set, "within one set of budget");

    // Verify last slot's 64-bit byte offset matches payload_bytes - entry_bytes exactly.
    const uint64_t last_off = EngramLruCache::slot_byte_offset(s48.n_sets - 1ULL, 7u, kRowBytes);
    CHECK(last_off > (1ULL << 32) * 11ULL, "last slot offset exceeds 32-bit range");
    CHECK(last_off + kRowBytes == s48.payload_bytes, "last slot offset + entry_bytes == payload_bytes");

    // Verify 64 GiB and 128 GiB sizing too (beyond 48 GiB).
    const EngramLruSizing s64 = EngramIo::compute_lru_sizing(65536ULL << 20, kRowBytes, kTotalRows);
    CHECK(!s64.overflow && s64.total_bytes <= (65536ULL << 20) && s64.n_sets > s48.n_sets, "64 GiB sizing valid");
    const EngramLruSizing s128 = EngramIo::compute_lru_sizing(131072ULL << 20, kRowBytes, kTotalRows);
    CHECK(!s128.overflow && s128.total_bytes <= (131072ULL << 20) && s128.n_sets > s64.n_sets, "128 GiB sizing valid");

    // Budget larger than table caps at ceil(max_rows / 8) sets.
    const EngramLruSizing capped = EngramIo::compute_lru_sizing(kBudget48G, kRowBytes, 100ULL);
    CHECK(!capped.overflow && capped.n_sets == 13ULL && capped.capacity_rows == 104ULL, "max_rows caps set count");

    // Budget 0 allocates zero sets and zero bytes.
    const EngramLruSizing zero = EngramIo::compute_lru_sizing(0ULL, kRowBytes, kTotalRows);
    CHECK(!zero.overflow && zero.n_sets == 0ULL && zero.total_bytes == 0ULL, "budget 0 -> 0 bytes");

    // Overflow guard on absurd entry_bytes.
    const EngramLruSizing ovf = EngramIo::compute_lru_sizing(kBudget48G, UINT64_MAX / 4ULL, 0ULL);
    CHECK(ovf.overflow, "detects entry_bytes multiplication overflow");
}

void test_zero_ram_lru_disabled() {
    constexpr uint64_t kRows = 256;
    constexpr size_t kRowBytes = 256;
    constexpr size_t kScaleBytes = 8;
    std::vector<uint8_t> table(kRows * kRowBytes);
    std::vector<uint8_t> scales(kRows * kScaleBytes);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (size_t j = 0; j < kRowBytes; ++j) table[r * kRowBytes + j] = weight_byte(r, j);
        for (size_t j = 0; j < kScaleBytes; ++j) scales[r * kScaleBytes + j] = scale_byte(r, j);
    }

    EngramIo io;
    EngramIo::Config cfg;
    cfg.mmap_table = table.data();
    cfg.table_bytes = table.size();
    cfg.total_rows = kRows;
    cfg.row_bytes = kRowBytes;
    cfg.mmap_scale = scales.data();
    cfg.scale_bytes = scales.size();
    cfg.scale_row_bytes = kScaleBytes;
    cfg.request_direct = false;
    cfg.pin_scales = false;
    cfg.lru_budget_bytes = 0ULL;

    CHECK(io.init(cfg), "init with lru_budget_bytes=0");
    CHECK(!io.lru_enabled(), "lru disabled when budget=0");
    CHECK(io.capacity() == 0ULL, "zero capacity when budget=0");
    CHECK(io.budget_bytes() == 0ULL, "zero bytes allocated when budget=0");

    std::vector<uint8_t> dst(kRowBytes);
    uint8_t sc[kScaleBytes];
    for (uint64_t r = 0; r < kRows; ++r) {
        CHECK(!io.fetch(r, dst.data(), sc), "always miss when lru=0");
        CHECK(std::memcmp(dst.data(), table.data() + r * kRowBytes, kRowBytes) == 0, "exact weight bytes");
        CHECK(std::memcmp(sc, scales.data() + r * kScaleBytes, kScaleBytes) == 0, "exact F8_E8M0 scale bytes");
    }
    const auto st = io.stats();
    CHECK(st.lookups == kRows, "lookups count");
    CHECK(st.hits == 0ULL, "zero hits");
    CHECK(st.misses == kRows, "misses count");
    CHECK(st.mmap_reads == kRows, "mmap reads count");
}

void test_exact_8way_lru_and_64stripe_stress() {
    // Part 1: exact 8-way LRU eviction proof on a 1-set cache (including boundary keys 0 and UINT64_MAX).
    constexpr size_t kCode = 256;
    constexpr size_t kScale = 8;
    constexpr size_t kEntry = kCode + kScale;
    const uint64_t one_set_budget = sizeof(EngramLruCache::SetMeta) + 8ULL * kEntry;

    EngramLruCache cache;
    CHECK(cache.init(one_set_budget, kEntry), "init 1-set exact LRU");
    CHECK(cache.enabled() && cache.n_sets() == 1ULL && cache.capacity() == 8ULL, "exact 1-set 8-way geometry");
    CHECK(cache.budget_bytes() == one_set_budget, "exact budget accounting");

    const uint64_t keys[9] = {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, UINT64_MAX, 8ULL};
    std::vector<uint8_t> w(kCode), out_w(kCode);
    uint8_t s[kScale], out_s[kScale];

    // Insert 8 keys: keys[0] is LRU, keys[7] (UINT64_MAX) is MRU.
    for (int i = 0; i < 8; ++i) {
        for (size_t j = 0; j < kCode; ++j) w[j] = weight_byte(keys[i], j);
        for (size_t j = 0; j < kScale; ++j) s[j] = scale_byte(keys[i], j);
        CHECK(!cache.lookup_split(keys[i], out_w.data(), kCode, out_s, kScale), "cold miss before insert");
        cache.insert_split(keys[i], w.data(), kCode, s, kScale);
    }
    CHECK(cache.size() == 8ULL, "8 entries resident");

    // Touch keys[0] (0ULL) and keys[7] (UINT64_MAX) -> keys[1] is now exact LRU!
    CHECK(cache.lookup_split(keys[0], out_w.data(), kCode, out_s, kScale), "hit key 0");
    for (size_t j = 0; j < kCode; ++j) CHECK(out_w[j] == weight_byte(keys[0], j), "key 0 weight exact");
    for (size_t j = 0; j < kScale; ++j) CHECK(out_s[j] == scale_byte(keys[0], j), "key 0 scale exact");
    CHECK(cache.lookup_split(keys[7], out_w.data(), kCode, out_s, kScale), "hit key UINT64_MAX");

    // Insert keys[8] -> must evict keys[1], keeping keys[0] and keys[2..8].
    for (size_t j = 0; j < kCode; ++j) w[j] = weight_byte(keys[8], j);
    for (size_t j = 0; j < kScale; ++j) s[j] = scale_byte(keys[8], j);
    cache.insert_split(keys[8], w.data(), kCode, s, kScale);

    CHECK(!cache.lookup_split(keys[1], out_w.data(), kCode, out_s, kScale), "key 1 evicted as exact LRU");
    CHECK(cache.lookup_split(keys[0], out_w.data(), kCode, out_s, kScale), "key 0 survived eviction");
    CHECK(cache.lookup_split(keys[7], out_w.data(), kCode, out_s, kScale), "key UINT64_MAX survived eviction");
    CHECK(cache.lookup_split(keys[8], out_w.data(), kCode, out_s, kScale), "key 8 resident");
    const auto st1 = cache.stats();
    CHECK(st1.evictions == 1ULL && st1.entries == 8ULL, "exact 1 eviction, 8 resident");
    cache.close();

    // Part 2: 64-stripe multithreaded stress test across 1024 sets (8192 slots) with 16 threads and heavy evictions.
    const uint64_t stress_budget = 1024ULL * (sizeof(EngramLruCache::SetMeta) + 8ULL * kEntry);
    CHECK(cache.init(stress_budget, kEntry), "init 1024-set 64-stripe LRU");
    CHECK(cache.n_sets() == 1024ULL && cache.capacity() == 8192ULL, "1024 sets x 8 ways");

    constexpr int kThreads = 16;
    constexpr uint64_t kIters = 12000;
    constexpr uint64_t kKeySpace = 20000;  // 2.4x capacity -> continuous evictions across all 64 stripes
    std::atomic<uint64_t> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            std::vector<uint8_t> lw(kCode), rw(kCode);
            uint8_t ls[kScale], rs[kScale];
            uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(t + 1) * 0xbf58476d1ce4e5b9ULL);
            for (uint64_t i = 0; i < kIters; ++i) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                // Skewed access distribution (hot 10% + cold tail) to exercise both hits and evictions.
                const uint64_t k = (i % 3 == 0) ? (rng % 2048ULL) : (rng % kKeySpace);
                if (cache.lookup_split(k, rw.data(), kCode, rs, kScale)) {
                    for (size_t j = 0; j < kCode; ++j) {
                        if (rw[j] != weight_byte(k, j)) {
                            bad.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                    }
                    for (size_t j = 0; j < kScale; ++j) {
                        if (rs[j] != scale_byte(k, j)) {
                            bad.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                    }
                } else {
                    for (size_t j = 0; j < kCode; ++j) lw[j] = weight_byte(k, j);
                    for (size_t j = 0; j < kScale; ++j) ls[j] = scale_byte(k, j);
                    cache.insert_split(k, lw.data(), kCode, ls, kScale);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(bad.load() == 0ULL, "64-stripe multithreaded LRU hits are 100% bit-exact");
    const auto st2 = cache.stats();
    CHECK(st2.lookups == static_cast<uint64_t>(kThreads) * kIters, "exact concurrent lookup count");
    CHECK(st2.lookups == st2.hits + st2.misses, "lookups == hits + misses");
    CHECK(st2.hits > 0ULL && st2.evictions > 0ULL, "concurrent hits and evictions occurred");
    CHECK(st2.entries <= cache.capacity(), "entries never exceed capacity");
    cache.close();
}

void test_uneven_stripe_payloads() {
    // Stripe zero owns two sets, all others own one. The first two keys mix to 0 and 65:
    // same set, differing only in the low seven bits. Neither can alias the other.
    constexpr size_t sets = 65, ways = EngramLruCache::kWays;
    EngramLruCache cache;
    CHECK(cache.init(sets * (sizeof(EngramLruCache::SetMeta) + ways * sizeof(uint64_t)), sizeof(uint64_t)),
          "init uneven stripes");
    uint64_t keys[sets][ways + 1] = {};
    size_t counts[sets] = {};
    for (uint64_t i = 0; i < 4096; ++i) {
        const uint64_t key = i == 1 ? 0xc4c91e71514ebd41ULL : i;
        const size_t set = EngramLruCache::mix64(key) % sets;
        if (counts[set] > ways) continue;
        keys[set][counts[set]++] = key;
        cache.insert(key, reinterpret_cast<const uint8_t*>(&key));
    }
    for (size_t set = 0; set < sets; ++set) {
        CHECK(counts[set] == ways + 1, "exercised an eviction in each set");
        uint64_t got = 0;
        auto* bytes = reinterpret_cast<uint8_t*>(&got);
        CHECK(!cache.lookup(keys[set][0], bytes), "oldest key gone");
        for (size_t w = 1; w <= ways; ++w)
            CHECK(cache.lookup(keys[set][w], bytes) && got == keys[set][w], "surviving row not overwritten");
    }
}

void test_odirect_parity_pinned_scales_and_fallback() {
    bool has_odirect = false;
    const std::string dir = find_odirect_dir(has_odirect);
    std::printf("ds4_engram_io_test: test dir=%s (real O_DIRECT=%s)\n", dir.c_str(), has_odirect ? "yes" : "no");

    // 1. Test EngramIo with unaligned safetensors-like offsets (664, 672), unaligned row sizes (96, 210, 256),
    //    cross-4KiB boundaries, EOF tail rows, zero-mmap O_DIRECT mode, AND pinned vs unpinned F8_E8M0 scales.
    for (size_t row_bytes : {size_t{96}, size_t{210}, size_t{256}}) {
        constexpr uint64_t kRows = 777;
        const uint64_t kWeightOff = (row_bytes == 256) ? 664ULL : 549ULL;  // intentionally unaligned
        const size_t kScaleBytes = 8u;                                      // F8_E8M0 for hd=256
        const uint64_t kScaleOff = kWeightOff + kRows * static_cast<uint64_t>(row_bytes);
        const uint64_t kFileSize = kScaleOff + kRows * static_cast<uint64_t>(kScaleBytes);  // unaligned EOF!

        std::vector<uint8_t> file_buf(static_cast<size_t>(kFileSize), 0xA5);
        for (uint64_t r = 0; r < kRows; ++r) {
            uint8_t* wp = file_buf.data() + static_cast<size_t>(kWeightOff + r * row_bytes);
            for (size_t j = 0; j < row_bytes; ++j) wp[j] = weight_byte(r, j);
            uint8_t* sp = file_buf.data() + static_cast<size_t>(kScaleOff + r * kScaleBytes);
            for (size_t j = 0; j < kScaleBytes; ++j) sp[j] = scale_byte(r, j);
        }

        const std::string tag = "combo_" + std::to_string(row_bytes) + ".bin";
        const std::string fpath = make_temp_path(dir, tag.c_str());
        {
            std::ofstream f(fpath, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(file_buf.data()), static_cast<std::streamsize>(file_buf.size()));
            CHECK(f.good(), "wrote synthetic safetensors-like Engram file");
        }

        // Compare unpinned O_DIRECT (no mmap!) vs pinned-scales O_DIRECT (no mmap!) vs raw reference bytes.
        for (bool pin_scales : {false, true}) {
            EngramIo io;
            EngramIo::Config cfg;
            cfg.mmap_table = nullptr;  // verify O_DIRECT works with ZERO mmap of weight file!
            cfg.table_bytes = kRows * static_cast<uint64_t>(row_bytes);
            cfg.total_rows = kRows;
            cfg.row_bytes = row_bytes;
            cfg.table_path = fpath;
            cfg.table_base_off = kWeightOff;
            cfg.mmap_scale = nullptr;
            cfg.scale_bytes = kRows * static_cast<uint64_t>(kScaleBytes);
            cfg.scale_row_bytes = kScaleBytes;
            cfg.scale_path = fpath;
            cfg.scale_base_off = kScaleOff;
            cfg.request_direct = true;
            cfg.request_direct_scales = true;
            cfg.pin_scales = pin_scales;
            cfg.lru_budget_bytes = 64ULL * 1024ULL;  // small bounded LRU to exercise misses + evictions

            std::string err;
            CHECK(io.init(cfg, &err), err.empty() ? "init EngramIo failed" : err.c_str());
            if (has_odirect) {
                CHECK(io.direct_active(), "real Linux O_DIRECT active on disk FS");
                CHECK(!io.odirect_refused(), "no O_DIRECT refusal on disk FS");
                if (pin_scales) {
                    CHECK(io.scales_pinned(), "scales pinned in anon RAM");
                    CHECK(io.pinned_scale_bytes() == kRows * kScaleBytes, "exact pinned scale bytes");
                    CHECK(!io.scale_direct_active(), "no scale O_DIRECT fd opened when scales are pinned");
                }
            }

            std::atomic<int> bad{0};
            std::vector<std::thread> threads;
            for (int t = 0; t < 8; ++t) {
                threads.emplace_back([&, t]() {
                    std::vector<uint8_t> dst(row_bytes);
                    uint8_t sc[kScaleBytes];
                    for (int iter = 0; iter < 3; ++iter) {
                        for (uint64_t i = 0; i < kRows; ++i) {
                            const uint64_t r = (i * 19ULL + static_cast<uint64_t>(t) * 11ULL) % kRows;
                            io.fetch(r, dst.data(), sc);
                            const uint8_t* wref = file_buf.data() + static_cast<size_t>(kWeightOff + r * row_bytes);
                            const uint8_t* sref = file_buf.data() + static_cast<size_t>(kScaleOff + r * kScaleBytes);
                            if (std::memcmp(dst.data(), wref, row_bytes) != 0 ||
                                std::memcmp(sc, sref, kScaleBytes) != 0) {
                                bad.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();

            CHECK(bad.load() == 0, "EngramIo O_DIRECT + LRU + pinned/unpinned scale parity is 100% bit-exact");
            const auto st = io.stats();
            CHECK(st.lookups == 8ULL * 3ULL * kRows, "total lookups match");
            CHECK(st.hits > 0ULL, "LRU served hits");
            if (has_odirect) {
                CHECK(st.direct_reads > 0ULL, "O_DIRECT actually issued unbuffered reads");
                CHECK(st.mmap_reads == 0ULL && st.pread_reads == 0ULL, "zero fallback reads when O_DIRECT active");
            }
            if (pin_scales) {
                CHECK(st.pinned_scale_hits == st.misses, "every miss read scales from pinned RAM (0 disk scale IOPS)");
            }
            io.close();
        }
        std::remove(fpath.c_str());
    }

    // 2. Test multi-chunk (>16 MiB) PinnedScaleBuffer loader at unaligned offset (664) to exercise chunk seams,
    //    plus EgReader integration proving exact parity and HALF disk IOPS (1 read/row instead of 2).
    {
        constexpr size_t kWeightBytes = 256;
        constexpr size_t kScaleBytes = 8;
        constexpr uint64_t kRows = 2200000ULL;  // 2.2M rows -> 17.6 MB of scales (> 16 MiB kLoadChunk!)
        constexpr uint64_t kScaleOff = 664ULL;
        const uint64_t kScaleTotal = kRows * kScaleBytes;
        const uint64_t kSmallWeightOff = 664ULL + kScaleTotal + 37ULL;  // unaligned after scales
        constexpr uint64_t kWeightRows = 512ULL;
        const uint64_t kFileTotal = kSmallWeightOff + kWeightRows * kWeightBytes;

        const std::string spath = make_temp_path(dir, "multichunk_scales.bin");
        {
            std::ofstream f(spath, std::ios::binary | std::ios::trunc);
            std::vector<uint8_t> hdr(static_cast<size_t>(kScaleOff), 0xCC);
            f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

            // Stream 17.6 MB of deterministic scale rows without holding redundant huge buffers.
            std::vector<uint8_t> chunk(1u << 20);
            uint64_t row = 0;
            while (row < kRows) {
                const uint64_t batch = (std::min)(kRows - row, static_cast<uint64_t>(chunk.size() / kScaleBytes));
                for (uint64_t i = 0; i < batch; ++i) {
                    for (size_t j = 0; j < kScaleBytes; ++j)
                        chunk[static_cast<size_t>(i) * kScaleBytes + j] = scale_byte(row + i, j);
                }
                f.write(reinterpret_cast<const char*>(chunk.data()),
                        static_cast<std::streamsize>(batch * kScaleBytes));
                row += batch;
            }
            std::vector<uint8_t> gap(37u, 0xEE);
            f.write(reinterpret_cast<const char*>(gap.data()), static_cast<std::streamsize>(gap.size()));

            std::vector<uint8_t> wbuf(static_cast<size_t>(kWeightRows * kWeightBytes));
            for (uint64_t r = 0; r < kWeightRows; ++r)
                for (size_t j = 0; j < kWeightBytes; ++j)
                    wbuf[static_cast<size_t>(r) * kWeightBytes + j] = weight_byte(r, j);
            f.write(reinterpret_cast<const char*>(wbuf.data()), static_cast<std::streamsize>(wbuf.size()));
            CHECK(f.good(), "wrote >16 MiB multi-chunk scale test file");
        }

        // Error checks on PinnedScaleBuffer::load
        {
            PinnedScaleBuffer bad_buf;
            std::string berr;
            const uint64_t over_eof = ((kFileTotal - kScaleOff + kScaleBytes) / kScaleBytes) * kScaleBytes;
            CHECK(!bad_buf.load(spath, 0, kScaleOff, over_eof, kScaleBytes, true, berr),
                  "rejects scale range exceeding available file bytes");
            CHECK(!bad_buf.load(spath, 0, kScaleOff, 13ULL, kScaleBytes, true, berr),
                  "rejects non-multiple of row_bytes");
            CHECK(!bad_buf.load(spath, 0, kFileTotal, 8ULL, kScaleBytes, true, berr),
                  "rejects offset at EOF");
        }

        // Verify multi-chunk PinnedScaleBuffer parity across start, 16 MiB seam, and final row.
        PinnedScaleBuffer ps;
        std::string perr;
        CHECK(ps.load(spath, 0, kScaleOff, kScaleTotal, kScaleBytes, true, perr),
              perr.empty() ? "load >16 MiB PinnedScaleBuffer failed" : perr.c_str());
        CHECK(ps.bytes() == kScaleTotal && ps.total_rows() == kRows, "exact pinned scale byte & row count");
        if (has_odirect) CHECK(ps.loaded_direct(), "scale tensor loaded via chunked O_DIRECT");

        const uint64_t seam_row = PinnedScaleBuffer::kLoadChunk / kScaleBytes;
        const uint64_t probe_rows[] = {0ULL, 1ULL, 511ULL, seam_row - 2ULL, seam_row - 1ULL, seam_row,
                                       seam_row + 1ULL, kRows - 2ULL, kRows - 1ULL};
        uint8_t got[kScaleBytes];
        for (uint64_t r : probe_rows) {
            CHECK(ps.copy_row(r, got), "copy_row succeeds");
            for (size_t j = 0; j < kScaleBytes; ++j) CHECK(got[j] == scale_byte(r, j), "pinned scale byte matches");
        }
        ps.close();

        // Verify EgReader with Linux O_DIRECT + pinned scales vs unpinned scales (exact parity + 50% disk IOPS!).
        EgReader rd_pinned, rd_unpinned;
        CHECK(rd_pinned.pin_scale_range(spath, 0, kScaleOff, kScaleTotal, kScaleBytes, true, perr),
              "EgReader::pin_scale_range succeeds");
        CHECK(rd_pinned.pinned_scale_count() == 1u && rd_pinned.pinned_scale_bytes() == kScaleTotal,
              "EgReader pinned scale accounting");

        const std::vector<std::string> paths = {spath};
        const std::vector<char> want_direct = {1};
        const std::vector<uint64_t> probe_offs = {kSmallWeightOff};
        const std::vector<size_t> probe_lens = {kWeightBytes};
        const size_t act_pin = rd_pinned.enable_linux_odirect(paths, want_direct, probe_offs, probe_lens);
        const size_t act_unpin = rd_unpinned.enable_linux_odirect(paths, want_direct, probe_offs, probe_lens);
        if (has_odirect) {
            CHECK(act_pin == 1u && act_unpin == 1u, "EgReader Linux O_DIRECT active on both readers");
        }
        rd_pinned.start(paths, 4);
        rd_unpinned.start(paths, 4);

        std::vector<uint8_t> dst_pin(static_cast<size_t>(kWeightRows * kWeightBytes), 0);
        std::vector<uint8_t> sc_pin(static_cast<size_t>(kWeightRows * kScaleBytes), 0);
        std::vector<uint8_t> dst_unpin(static_cast<size_t>(kWeightRows * kWeightBytes), 0);
        std::vector<uint8_t> sc_unpin(static_cast<size_t>(kWeightRows * kScaleBytes), 0);

        EgBatch b_pin, b_unpin;
        for (uint64_t r = 0; r < kWeightRows; ++r) {
            // Pick scale rows spread across start, 16 MiB seam, and tail.
            const uint64_t srow = (r * 4289ULL) % kRows;
            EgRead q;
            q.file = 0;
            q.off = kSmallWeightOff + r * kWeightBytes;
            q.n = static_cast<uint32_t>(kWeightBytes);
            q.file2 = 0;
            q.off2 = kScaleOff + srow * kScaleBytes;
            q.n2 = static_cast<uint32_t>(kScaleBytes);
            q.key = r * 8ULL;

            q.dst = dst_pin.data() + static_cast<size_t>(r * kWeightBytes);
            q.scales = sc_pin.data() + static_cast<size_t>(r * kScaleBytes);
            b_pin.reads.push_back(q);

            q.dst = dst_unpin.data() + static_cast<size_t>(r * kWeightBytes);
            q.scales = sc_unpin.data() + static_cast<size_t>(r * kScaleBytes);
            b_unpin.reads.push_back(q);
        }

        rd_pinned.submit(b_pin);
        rd_unpinned.submit(b_unpin);
        rd_pinned.wait(b_pin);
        rd_unpinned.wait(b_unpin);

        for (size_t i = 0; i < kWeightRows; ++i) {
            CHECK(b_pin.ok[i] == 1 && b_unpin.ok[i] == 1, "all EgReader batch reads succeeded");
        }
        CHECK(dst_pin == dst_unpin, "pinned vs unpinned weight bytes are 100% bit-identical");
        CHECK(sc_pin == sc_unpin, "pinned vs unpinned scale bytes are 100% bit-identical");
        for (uint64_t r = 0; r < kWeightRows; ++r) {
            const uint64_t srow = (r * 4289ULL) % kRows;
            for (size_t j = 0; j < kWeightBytes; ++j)
                CHECK(dst_pin[static_cast<size_t>(r * kWeightBytes + j)] == weight_byte(r, j), "weight matches truth");
            for (size_t j = 0; j < kScaleBytes; ++j)
                CHECK(sc_pin[static_cast<size_t>(r * kScaleBytes + j)] == scale_byte(srow, j), "scale matches truth");
        }

        // Verify IOPS reduction: pinned reader did 0 disk reads for scales (1 disk read/row vs 2 disk reads/row!).
        CHECK(rd_pinned.pinned_scale_hits() == kWeightRows, "all scale lookups served from pinned RAM");
        CHECK(rd_unpinned.pinned_scale_hits() == 0ULL, "unpinned reader had 0 pinned scale hits");
        const uint64_t disk_pin = rd_pinned.direct_reads() + rd_pinned.buffered_reads();
        const uint64_t disk_unpin = rd_unpinned.direct_reads() + rd_unpinned.buffered_reads();
        CHECK(disk_pin == kWeightRows, "pinned reader issued exactly 1 disk read per row (weights only)");
        CHECK(disk_unpin == 2ULL * kWeightRows, "unpinned reader issued 2 disk reads per row (weights + scales)");
        if (has_odirect) {
            CHECK(rd_pinned.direct_reads() == kWeightRows && rd_pinned.buffered_reads() == 0ULL,
                  "pinned O_DIRECT reader used 100% O_DIRECT with 0 buffered fallback");
            CHECK(rd_unpinned.direct_reads() == 2ULL * kWeightRows && rd_unpinned.buffered_reads() == 0ULL,
                  "unpinned O_DIRECT reader used 100% O_DIRECT with 0 buffered fallback");
        }

        // Also test submit_zones with pinned scales + O_DIRECT (>= 4096 rows to engage zone planner!).
        {
            constexpr size_t kZoneRows = 4200;
            std::vector<uint8_t> zdst(kZoneRows * kWeightBytes, 0);
            std::vector<uint8_t> zsc(kZoneRows * kScaleBytes, 0);
            EgBatch zb;
            for (size_t i = 0; i < kZoneRows; ++i) {
                const uint64_t r = (i * 37ULL) % kWeightRows;
                const uint64_t srow = (r * 4289ULL) % kRows;
                EgRead q;
                q.file = 0;
                q.off = kSmallWeightOff + r * kWeightBytes;
                q.n = static_cast<uint32_t>(kWeightBytes);
                q.file2 = 0;
                q.off2 = kScaleOff + srow * kScaleBytes;
                q.n2 = static_cast<uint32_t>(kScaleBytes);
                q.key = r * 8ULL;  // intentionally contains duplicates to exercise dedup too!
                q.dst = zdst.data() + i * kWeightBytes;
                q.scales = zsc.data() + i * kScaleBytes;
                zb.reads.push_back(q);
            }
            rd_pinned.submit_zones(zb, 64u << 10);
            rd_pinned.wait(zb);
            for (const auto& d : zb.dups) {
                const EgRead& canon = zb.reads[static_cast<size_t>(d.first)];
                CHECK(zb.ok[static_cast<size_t>(d.first)] == 1, "zone canonical read ok");
                std::memcpy(d.second.first, canon.dst, kWeightBytes);
                std::memcpy(d.second.second, canon.scales, kScaleBytes);
            }
            for (size_t i = 0; i < kZoneRows; ++i) {
                const uint64_t r = (i * 37ULL) % kWeightRows;
                const uint64_t srow = (r * 4289ULL) % kRows;
                CHECK(zb.ok[i] == 1 || zb.ok[i] == 2, "zone read ok or dedup");
                for (size_t j = 0; j < kWeightBytes; ++j)
                    CHECK(zdst[i * kWeightBytes + j] == weight_byte(r, j), "zone weight exact");
                for (size_t j = 0; j < kScaleBytes; ++j)
                    CHECK(zsc[i * kScaleBytes + j] == scale_byte(srow, j), "zone pinned scale exact");
            }
        }

        rd_pinned.stop();
        rd_unpinned.stop();
        std::remove(spath.c_str());
    }

    // 3. Test O_DIRECT fallback cleanly when O_DIRECT is refused (e.g. tmpfs /tmp on Linux or unopenable path).
    {
        constexpr uint64_t kRows = 64;
        constexpr size_t kRowBytes = 256;
        constexpr size_t kScaleBytes = 8;
        std::vector<uint8_t> table(kRows * kRowBytes);
        std::vector<uint8_t> scales(kRows * kScaleBytes);
        for (uint64_t r = 0; r < kRows; ++r) {
            for (size_t j = 0; j < kRowBytes; ++j) table[r * kRowBytes + j] = weight_byte(r, j);
            for (size_t j = 0; j < kScaleBytes; ++j) scales[r * kScaleBytes + j] = scale_byte(r, j);
        }

        // Case A: nonexistent table_path with valid mmap_table -> O_DIRECT refused at init, falls back to mmap!
        EngramIo io;
        EngramIo::Config cfg;
        cfg.mmap_table = table.data();
        cfg.table_bytes = table.size();
        cfg.total_rows = kRows;
        cfg.row_bytes = kRowBytes;
        cfg.table_path = "/nonexistent_maya_engram_odirect_fallback_test.bin";
        cfg.mmap_scale = scales.data();
        cfg.scale_bytes = scales.size();
        cfg.scale_row_bytes = kScaleBytes;
        cfg.request_direct = true;
        cfg.lru_budget_bytes = 0ULL;

        CHECK(io.init(cfg), "init succeeds with O_DIRECT fallback to mmap");
        CHECK(!io.direct_active(), "O_DIRECT inactive after refusal");
#if defined(__linux__)
        CHECK(io.odirect_refused(), "odirect_refused flagged on Linux refusal");
#endif
        std::vector<uint8_t> dst(kRowBytes);
        uint8_t sc[kScaleBytes];
        for (uint64_t r = 0; r < kRows; ++r) {
            io.fetch(r, dst.data(), sc);
            CHECK(std::memcmp(dst.data(), table.data() + r * kRowBytes, kRowBytes) == 0, "mmap fallback weight exact");
            CHECK(std::memcmp(sc, scales.data() + r * kScaleBytes, kScaleBytes) == 0, "mmap fallback scale exact");
        }
        CHECK(io.stats().mmap_reads == kRows && io.stats().direct_reads == 0ULL, "all reads used mmap fallback");
        io.close();

#if defined(__linux__)
        // Case B: file on /tmp (tmpfs on kdesk -> EINVAL for O_DIRECT) falls back cleanly to buffered pread!
        const std::string tpath = make_temp_path("/tmp", "tmpfs_fallback.bin");
        {
            std::ofstream f(tpath, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(table.data()), static_cast<std::streamsize>(table.size()));
        }
        EgReader rd;
        (void) rd.enable_linux_odirect({tpath}, {1}, {0ULL}, {kRowBytes});
        rd.start({tpath}, 2);
        std::vector<uint8_t> out(kRows * kRowBytes, 0);
        EgBatch b;
        for (uint64_t r = 0; r < kRows; ++r) {
            EgRead q;
            q.file = 0;
            q.off = r * kRowBytes;
            q.n = static_cast<uint32_t>(kRowBytes);
            q.dst = out.data() + r * kRowBytes;
            b.reads.push_back(q);
        }
        rd.submit(b);
        rd.wait(b);
        for (size_t i = 0; i < kRows; ++i) CHECK(b.ok[i] == 1, "tmpfs fallback EgReader read succeeded");
        CHECK(out == table, "tmpfs fallback EgReader bytes 100% bit-exact");
        rd.stop();
        std::remove(tpath.c_str());
#endif
    }
}

void test_linux_uring_odirect_overlapping_and_fallbacks() {
#if defined(__linux__)
    const char* probe_dir = "/srv/gen5/tmp";
    if (access(probe_dir, W_OK) != 0) probe_dir = "/tmp";
    const std::string spath = make_temp_path(probe_dir, "uring_test.bin");

    // Layout: non-4KiB weight start (off=664), 256 B rows crossing 4 KiB boundaries,
    // unaligned scale tensor and unaligned EOF (total % 4096 != 0).
    constexpr uint64_t kRows = 2 * EgReader::kUringEntries + 53u;
    constexpr uint64_t kWeightOff = 664ULL;
    constexpr size_t kWeightBytes = 256;
    constexpr size_t kScaleBytes = 8;
    constexpr uint64_t kScaleOff = kWeightOff + kRows * kWeightBytes;
    constexpr uint64_t kScaleTotal = kRows * kScaleBytes;
    constexpr uint64_t kFileTotal = kScaleOff + kScaleTotal + 137ULL;  // unaligned tail

    // Include one extra row right at the unaligned EOF to test short-tail O_DIRECT handling.
    constexpr uint64_t kTailOff = kFileTotal - kWeightBytes;
    std::vector<uint8_t> raw(static_cast<size_t>(kFileTotal), 0xA5);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (size_t j = 0; j < kWeightBytes; ++j)
            raw[static_cast<size_t>(kWeightOff + r * kWeightBytes + j)] = weight_byte(r ^ (r >> 8), j);
        for (size_t j = 0; j < kScaleBytes; ++j)
            raw[static_cast<size_t>(kScaleOff + r * kScaleBytes + j)] = scale_byte(r, j);
    }
    {
        std::ofstream f(spath, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }

    EgReader rd;
    std::string perr;
    CHECK(rd.pin_scale_range(spath, 0, kScaleOff, kScaleTotal, kScaleBytes, true, perr),
          "uring test: pin_scale_range succeeds");
    const size_t act = rd.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes});
    int uerr = 0;
    const bool uring_ok = act == 1u && rd.enable_linux_uring(&uerr);
    std::printf("ds4_engram_io_test: io_uring=%s (odirect_files=%zu, errno=%d)\n",
                uring_ok ? "active" : "fallback", act, uerr);
    rd.start({spath}, 4);

    // 1. Two overlapping EgBatches submitted back-to-back (Layer 1 + Layer 14 simulation),
    //    including unaligned/cross-4KiB rows and pinned scales.
    constexpr size_t kN = 128;
    std::vector<uint8_t> dst1(kN * kWeightBytes, 0), sc1(kN * kScaleBytes, 0);
    std::vector<uint8_t> dst2(kN * kWeightBytes, 0), sc2(kN * kScaleBytes, 0);
    EgBatch b1, b2;
    for (size_t i = 0; i < kN; ++i) {
        const uint64_t r1 = (i * 19ULL) % kRows;
        const uint64_t r2 = (i * 31ULL + 7ULL) % kRows;
        EgRead q1;
        q1.file = 0; q1.off = kWeightOff + r1 * kWeightBytes; q1.n = kWeightBytes;
        q1.file2 = 0; q1.off2 = kScaleOff + r1 * kScaleBytes; q1.n2 = kScaleBytes;
        q1.dst = dst1.data() + i * kWeightBytes; q1.scales = sc1.data() + i * kScaleBytes;
        b1.reads.push_back(q1);

        EgRead q2;
        q2.file = 0; q2.off = kWeightOff + r2 * kWeightBytes; q2.n = kWeightBytes;
        q2.file2 = 0; q2.off2 = kScaleOff + r2 * kScaleBytes; q2.n2 = kScaleBytes;
        q2.dst = dst2.data() + i * kWeightBytes; q2.scales = sc2.data() + i * kScaleBytes;
        b2.reads.push_back(q2);
    }
    rd.submit(b1);
    rd.submit(b2);
    rd.wait(b1);
    rd.wait(b2);
    if (uring_ok) {
        CHECK(b1.uring && b2.uring, "overlapping batches used io_uring");
        CHECK(rd.uring_reads() == 2ULL * kN && rd.uring_fallbacks() == 0ULL,
              "all overlapping reads completed cleanly on io_uring with 0 fallbacks");
    }
    for (size_t i = 0; i < kN; ++i) {
        const uint64_t r1 = (i * 19ULL) % kRows;
        const uint64_t r2 = (i * 31ULL + 7ULL) % kRows;
        CHECK(b1.ok[i] == 1 && b2.ok[i] == 1, "overlapping reads ok");
        CHECK(std::memcmp(dst1.data() + i * kWeightBytes, raw.data() + kWeightOff + r1 * kWeightBytes, kWeightBytes) == 0,
              "b1 weight byte-exact");
        CHECK(std::memcmp(sc1.data() + i * kScaleBytes, raw.data() + kScaleOff + r1 * kScaleBytes, kScaleBytes) == 0,
              "b1 pinned scale byte-exact");
        CHECK(std::memcmp(dst2.data() + i * kWeightBytes, raw.data() + kWeightOff + r2 * kWeightBytes, kWeightBytes) == 0,
              "b2 weight byte-exact");
        CHECK(std::memcmp(sc2.data() + i * kScaleBytes, raw.data() + kScaleOff + r2 * kScaleBytes, kScaleBytes) == 0,
              "b2 pinned scale byte-exact");
    }

    // 2. Unaligned EOF tail row (file size % 4096 != 0).
    {
        std::vector<uint8_t> tdst(kWeightBytes, 0);
        EgBatch tb;
        EgRead q;
        q.file = 0; q.off = kTailOff; q.n = kWeightBytes;
        q.dst = tdst.data();
        tb.reads.push_back(q);
        rd.submit(tb);
        rd.wait(tb);
        CHECK(tb.ok[0] == 1, "EOF tail read ok");
        CHECK(std::memcmp(tdst.data(), raw.data() + kTailOff, kWeightBytes) == 0, "EOF tail read byte-exact");
    }

    // 3. Cross multiple ring windows, including a short last window. Check each batch
    //    as soon as its own wait returns, without relying on another wait to drain it.
    struct Rows {
        EgBatch batch;
        std::vector<uint8_t> codes, scales;
    };
    auto prepare = [&](Rows& rows, size_t n, uint64_t seed) {
        rows.batch.reads.resize(n);
        rows.codes.resize(n * kWeightBytes);
        rows.scales.resize(n * kScaleBytes);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t r = (i * 19ULL + seed) % kRows;
            EgRead& q = rows.batch.reads[i];
            q.file = 0; q.off = kWeightOff + r * kWeightBytes; q.n = kWeightBytes;
            q.file2 = 0; q.off2 = kScaleOff + r * kScaleBytes; q.n2 = kScaleBytes;
            q.dst = rows.codes.data() + i * kWeightBytes;
            q.scales = rows.scales.data() + i * kScaleBytes;
        }
    };
    auto finish = [&](EgReader& reader, Rows& rows, bool expect_ring) {
        reader.wait(rows.batch);
        CHECK(rows.batch.uring == expect_ring, "batch used expected reader");
        for (size_t i = 0; i < rows.batch.reads.size(); ++i) {
            const EgRead& q = rows.batch.reads[i];
            CHECK(rows.batch.ok[i] == 1, "windowed read ok");
            CHECK(std::memcmp(rows.codes.data() + i * kWeightBytes, raw.data() + q.off, kWeightBytes) == 0,
                  "windowed weight byte-exact");
            CHECK(std::memcmp(rows.scales.data() + i * kScaleBytes, raw.data() + q.off2, kScaleBytes) == 0,
                  "windowed scale byte-exact");
        }
    };
    constexpr size_t kBig = EgReader::kUringEntries + 52u;
    {
        constexpr size_t kDecode = 32 * 24;
        Rows big, first, later, decode1, decode2;
        prepare(big, kBig, 3);
        prepare(first, kRows, 7);
        prepare(later, kBig, 23);
        prepare(decode1, kDecode, 31);
        prepare(decode2, kDecode, 37);
        const auto before = rd.uring_reads();
        const auto fallbacks = rd.uring_fallbacks();
        rd.submit(big.batch);
        finish(rd, big, uring_ok);
        // Issue the later layer first. The next prompt window belongs to
        // the first table, even when both producers are low priority.
        rd.submit(later.batch, true, 1);
        rd.submit(first.batch, true, 0);
        rd.submit(decode1.batch);
        rd.submit(decode2.batch);
        finish(rd, decode2, uring_ok);
        finish(rd, decode1, uring_ok);
        finish(rd, later, uring_ok);
        finish(rd, first, uring_ok);
        if (uring_ok) {
            CHECK(first.batch.t1.load() <= later.batch.t1.load(), "earliest table finished before later backlog");
            CHECK(rd.uring_reads() - before == 2 * kBig + kRows + 2 * kDecode && rd.uring_fallbacks() == fallbacks,
                  "all prompt and decode rows served by io_uring without fallback");
        }
    }

    // Zone planning falls back to individual reads below 4096 rows. Even
    // though this fits in the ring, it must not bypass prompt priority.
    if (uring_ok) {
        Rows zone, first;
        prepare(zone, 1536, 17);
        prepare(first, kBig, 19);
        rd.submit_zones(zone.batch, 65536, 1);
        rd.submit(first.batch, false, 0);
        std::thread other([&] { rd.wait(zone.batch); });
        finish(rd, first, true);
        other.join();
        finish(rd, zone, true);
        CHECK(first.batch.t1.load() <= zone.batch.t1.load(), "zone fallback preserved table priority");
    }

    // A valid but unpinned final scale disqualifies the whole batch before any ring issue.
    {
        Rows mixed;
        prepare(mixed, kBig, 11);
        mixed.batch.reads.back().off2 = kScaleOff + kScaleTotal;
        const auto before = rd.uring_reads();
        rd.submit(mixed.batch);
        finish(rd, mixed, false);
        CHECK(rd.uring_reads() == before, "no eligible prefix served by io_uring");
    }

    {
        Rows pending;
        prepare(pending, kRows, 13);
        rd.submit(pending.batch, false, 0);
        rd.stop();
        CHECK(pending.batch.left.load() == 0, "shutdown drained unsubmitted windows");
        finish(rd, pending, uring_ok);
    }

    // Exercise the worker path even on hosts where io_uring is available.
    {
        EgReader workers;
        CHECK(workers.pin_scale_range(spath, 0, kScaleOff, kScaleTotal, kScaleBytes, true, perr),
              "worker test: pin_scale_range succeeds");
        workers.start({spath}, 4);
        Rows big;
        prepare(big, kBig, 13);
        workers.submit(big.batch);
        finish(workers, big, false);
        workers.stop();
    }

    // 4. Env parser check for DS4_ENGRAM_IOURING.
    CHECK(EngramIo::parse_bool_env(nullptr, true) == true, "DS4_ENGRAM_IOURING default true when O_DIRECT on");
    CHECK(EngramIo::parse_bool_env("0", true) == false, "DS4_ENGRAM_IOURING=0 disables");
    CHECK(EngramIo::parse_bool_env("1", false) == true, "DS4_ENGRAM_IOURING=1 enables");

    std::remove(spath.c_str());
#endif
}

void test_linux_uring_fixed_buffers_parity_and_stress() {
#if defined(__linux__)
    // Env parser checks for DS4_ENGRAM_IOURING_FIXED (default ON when io_uring is active).
    CHECK(EngramIo::parse_bool_env(nullptr, true) == true, "DS4_ENGRAM_IOURING_FIXED default true");
    CHECK(EngramIo::parse_bool_env("0", true) == false, "DS4_ENGRAM_IOURING_FIXED=0 disables");
    CHECK(EngramIo::parse_bool_env("1", false) == true, "DS4_ENGRAM_IOURING_FIXED=1 enables");
    CHECK(EngramIo::parse_bool_env("off", true) == false, "DS4_ENGRAM_IOURING_FIXED=off disables");
    CHECK(EngramIo::parse_bool_env("on", false) == true, "DS4_ENGRAM_IOURING_FIXED=on enables");

    // Prefer /srv/gen5/tmp/r3-engram (real NVMe O_DIRECT); create and clean up only if we created it.
    std::string dir = "/srv/gen5/tmp/r3-engram";
    bool created_dir = false;
    if (::access(dir.c_str(), W_OK) != 0) {
        if (::mkdir(dir.c_str(), 0755) == 0) {
            created_dir = true;
        } else if (::access("/srv/gen5/tmp", W_OK) == 0) {
            dir = "/srv/gen5/tmp";
        } else {
            dir = "/tmp";
        }
    }
    const std::string spath = make_temp_path(dir, "uring_fixed_test.bin");

    // Layout:
    //   - unaligned weight base (664)
    //   - 512 x 256 B rows (crosses 4096 B page boundaries)
    //   - unaligned pinned scale tensor (8 B/row)
    //   - 1 oversized row (12288 B > kUringSlotBytes = 8192 B)
    //   - unaligned EOF tail (+137 B)
    constexpr uint64_t kRows = 512;
    constexpr uint64_t kWeightOff = 664ULL;
    constexpr size_t kWeightBytes = 256;
    constexpr size_t kScaleBytes = 8;
    constexpr uint64_t kScaleOff = kWeightOff + kRows * kWeightBytes;
    constexpr uint64_t kScaleTotal = kRows * kScaleBytes;
    constexpr uint64_t kOversizedOff = kScaleOff + kScaleTotal + 37ULL;
    constexpr size_t kOversizedBytes = 12288u;  // > kUringSlotBytes (8192)
    constexpr uint64_t kFileTotal = kOversizedOff + kOversizedBytes + 137ULL;

    std::vector<uint8_t> raw(static_cast<size_t>(kFileTotal), 0xA5);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (size_t j = 0; j < kWeightBytes; ++j)
            raw[static_cast<size_t>(kWeightOff + r * kWeightBytes + j)] = weight_byte(r, j);
        for (size_t j = 0; j < kScaleBytes; ++j)
            raw[static_cast<size_t>(kScaleOff + r * kScaleBytes + j)] = scale_byte(r, j);
    }
    for (size_t j = 0; j < kOversizedBytes; ++j)
        raw[static_cast<size_t>(kOversizedOff + j)] = static_cast<uint8_t>((j * 53u + 17u) & 0xffu);
    {
        std::ofstream f(spath, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        CHECK(f.good(), "fixed-buf test: wrote synthetic file");
    }

    // 1. 4-way byte-for-byte parity:
    //    (0) buffered pread reference
    //    (1) O_DIRECT pread reference (no io_uring)
    //    (2) io_uring + DS4_ENGRAM_IOURING_FIXED=0 (IORING_OP_READ)
    //    (3) io_uring + forced reg failure fallback (IORING_OP_READ, errno=ENOMEM)
    //    (4) io_uring + DS4_ENGRAM_IOURING_FIXED=1 (IORING_OP_READ_FIXED)
    constexpr size_t kBatchN = 128;
    std::vector<uint8_t> ref_w, ref_s;
    bool uring_available = false;
    bool fixed_registered_any = false;
    for (int mode = 0; mode < 5; ++mode) {
        EgReader rd;
        std::string perr;
        CHECK(rd.pin_scale_range(spath, 0, kScaleOff, kScaleTotal, kScaleBytes, mode != 0, perr),
              "fixed-buf parity: pin_scale_range");
        if (mode >= 1) {
            const size_t act = rd.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes});
            if (act != 1u) {
                if (mode >= 2) {
                    rd.stop();
                    continue;
                }
            }
        }
        if (mode >= 2) {
            EgReader::UringOptions opts;
            if (mode == 2) {
                opts.fixed_bufs = 0;
            } else if (mode == 3) {
                opts.fixed_bufs = 1;
                opts.force_reg_fail = true;
            } else {
                opts.fixed_bufs = 1;
            }
            int uerr = 0;
            if (!rd.enable_linux_uring(&uerr, opts)) {
                rd.stop();
                continue;
            }
            uring_available = true;
            if (mode == 2) {
                CHECK(!rd.uring_fixed_active(), "mode 2: fixed buffers disabled");
                CHECK(rd.uring_fixed_slots() == 0u && rd.uring_fixed_bytes() == 0u,
                      "mode 2: zero fixed slots/bytes");
            } else if (mode == 3) {
                CHECK(rd.uring_active() && !rd.uring_fixed_active(), "mode 3: fallback keeps ring active");
                CHECK(rd.uring_fixed_errno() == ENOMEM, "mode 3: forced reg failure reports ENOMEM");
            } else if (mode == 4) {
                fixed_registered_any = rd.uring_fixed_active();
                CHECK(rd.uring_fixed_active(), "mode 4: fixed buffers registered on kdesk without root");
                CHECK(rd.uring_fixed_slots() > 0u && rd.uring_fixed_buf_count() > 0u &&
                          rd.uring_fixed_bytes() == static_cast<size_t>(rd.uring_fixed_slots()) * EgReader::kUringSlotBytes,
                      "mode 4: fixed buffer accounting consistent");
                CHECK(rd.uring_fixed_buf_count() <= EgReader::kUringMaxIov,
                      "mode 4: iov count respects UIO_MAXIOV limit");
                std::printf(
                    "ds4_engram_io_test: fixed_bufs registered slots=%u/%u bufs=%u bytes=%zu\n",
                    rd.uring_fixed_slots(), EgReader::kUringEntries, rd.uring_fixed_buf_count(),
                    rd.uring_fixed_bytes());
            }
        }
        rd.start({spath}, 4);

        // Mix aligned and unaligned offsets across kRows.
        std::vector<uint8_t> dst_w(kBatchN * kWeightBytes, 0);
        std::vector<uint8_t> dst_s(kBatchN * kScaleBytes, 0);
        EgBatch b;
        for (size_t i = 0; i < kBatchN; ++i) {
            const uint64_t r = (i * 23ULL + 5ULL) % kRows;
            EgRead q;
            q.file = 0;
            q.off = kWeightOff + r * kWeightBytes;
            q.n = kWeightBytes;
            q.file2 = 0;
            q.off2 = kScaleOff + r * kScaleBytes;
            q.n2 = kScaleBytes;
            q.dst = dst_w.data() + i * kWeightBytes;
            q.scales = dst_s.data() + i * kScaleBytes;
            b.reads.push_back(q);
        }
        rd.submit(b);
        rd.wait(b);
        for (size_t i = 0; i < kBatchN; ++i) {
            CHECK(b.ok[i] == 1, "fixed-buf parity: read ok");
        }
        if (mode == 0) {
            ref_w = dst_w;
            ref_s = dst_s;
        } else {
            CHECK(dst_w == ref_w, "fixed-buf parity: weight bytes identical to buffered pread");
            CHECK(dst_s == ref_s, "fixed-buf parity: scale bytes identical to buffered pread");
        }
        if (mode == 2 || mode == 3) {
            CHECK(b.uring, "unfixed/fallback mode used io_uring");
            CHECK(rd.uring_fixed_reads() == 0ULL && rd.uring_unfixed_reads() == kBatchN &&
                      rd.uring_reads() == kBatchN && rd.uring_fallbacks() == 0ULL,
                  "unfixed/fallback counters exact");
        } else if (mode == 4 && fixed_registered_any) {
            CHECK(b.uring, "fixed mode used io_uring");
            CHECK(rd.uring_fixed_reads() == kBatchN && rd.uring_unfixed_reads() == 0ULL &&
                      rd.uring_reads() == kBatchN && rd.uring_fallbacks() == 0ULL,
                  "fixed mode served 100% via IORING_OP_READ_FIXED with 0 fallbacks");
        }

        // Oversized read (> kUringSlotBytes) must fall back cleanly and remain byte-exact.
        {
            std::vector<uint8_t> obuf(kOversizedBytes, 0);
            EgBatch ob;
            EgRead q;
            q.file = 0;
            q.off = kOversizedOff;
            q.n = static_cast<uint32_t>(kOversizedBytes);
            q.dst = obuf.data();
            ob.reads.push_back(q);
            rd.submit(ob);
            rd.wait(ob);
            CHECK(!ob.uring, "oversized read fell back cleanly from io_uring");
            CHECK(ob.ok[0] == 1, "oversized read ok");
            CHECK(std::memcmp(obuf.data(), raw.data() + kOversizedOff, kOversizedBytes) == 0,
                  "oversized read byte-exact");
        }
        rd.stop();
    }

    // 2. Mixed fixed + unfixed slots in the SAME batch + fixed-slot priority + 12-thread stress + teardown cycles.
    if (uring_available && fixed_registered_any) {
        // 2a. Mixed batch (64 fixed slots cap, batch of 256 -> 64 fixed + 192 unfixed, then 32 -> all 32 fixed).
        {
            EgReader rd;
            std::string perr;
            CHECK(rd.pin_scale_range(spath, 0, kScaleOff, kScaleTotal, kScaleBytes, true, perr),
                  "mixed fixed test: pin_scale_range");
            CHECK(rd.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes}) == 1u,
                  "mixed fixed test: odirect");
            EgReader::UringOptions opts;
            opts.fixed_bufs = 1;
            opts.max_fixed_bytes = 64u * EgReader::kUringSlotBytes;
            opts.quiet = true;
            int uerr = 0;
            CHECK(rd.enable_linux_uring(&uerr, opts), "mixed fixed test: enable_linux_uring");
            CHECK(rd.uring_fixed_active() && rd.uring_fixed_slots() == 64u, "mixed fixed test: 64 fixed slots");
            rd.start({spath}, 4);

            constexpr size_t kMix = 256;
            std::vector<uint8_t> mw(kMix * kWeightBytes, 0), ms(kMix * kScaleBytes, 0);
            EgBatch mb;
            for (size_t i = 0; i < kMix; ++i) {
                const uint64_t r = (i * 17ULL) % kRows;
                EgRead q;
                q.file = 0; q.off = kWeightOff + r * kWeightBytes; q.n = kWeightBytes;
                q.file2 = 0; q.off2 = kScaleOff + r * kScaleBytes; q.n2 = kScaleBytes;
                q.dst = mw.data() + i * kWeightBytes; q.scales = ms.data() + i * kScaleBytes;
                mb.reads.push_back(q);
            }
            rd.submit(mb);
            rd.wait(mb);
            CHECK(mb.uring && rd.uring_fixed_reads() == 64ULL && rd.uring_unfixed_reads() == 192ULL &&
                      rd.uring_fallbacks() == 0ULL,
                  "mixed batch used exact 64 fixed + 192 unfixed slots");
            for (size_t i = 0; i < kMix; ++i) {
                const uint64_t r = (i * 17ULL) % kRows;
                CHECK(mb.ok[i] == 1, "mixed read ok");
                CHECK(std::memcmp(mw.data() + i * kWeightBytes, raw.data() + kWeightOff + r * kWeightBytes,
                                  kWeightBytes) == 0,
                      "mixed weight byte-exact");
                CHECK(std::memcmp(ms.data() + i * kScaleBytes, raw.data() + kScaleOff + r * kScaleBytes,
                                  kScaleBytes) == 0,
                      "mixed scale byte-exact");
            }

            // Follow-up small batch must prefer fixed slots again (64 + 32 = 96 fixed, unfixed stays 192).
            EgBatch sb;
            std::vector<uint8_t> sw(32 * kWeightBytes, 0), ss(32 * kScaleBytes, 0);
            for (size_t i = 0; i < 32; ++i) {
                const uint64_t r = i % kRows;
                EgRead q;
                q.file = 0; q.off = kWeightOff + r * kWeightBytes; q.n = kWeightBytes;
                q.file2 = 0; q.off2 = kScaleOff + r * kScaleBytes; q.n2 = kScaleBytes;
                q.dst = sw.data() + i * kWeightBytes; q.scales = ss.data() + i * kScaleBytes;
                sb.reads.push_back(q);
            }
            rd.submit(sb);
            rd.wait(sb);
            CHECK(sb.uring && rd.uring_fixed_reads() == 96ULL && rd.uring_unfixed_reads() == 192ULL,
                  "follow-up small batch prioritized fixed slots");
            rd.stop();
        }

        // 2b. 12-thread concurrent stress test with mixed batch sizes, aligned+unaligned offsets, and oversized reads.
        {
            EgReader rd;
            std::string perr;
            CHECK(rd.pin_scale_range(spath, 0, kScaleOff, kScaleTotal, kScaleBytes, true, perr),
                  "stress: pin_scale_range");
            CHECK(rd.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes}) == 1u, "stress: odirect");
            EgReader::UringOptions opts;
            opts.fixed_bufs = 1;
            opts.quiet = true;
            int uerr = 0;
            CHECK(rd.enable_linux_uring(&uerr, opts), "stress: enable_linux_uring");
            CHECK(rd.uring_fixed_active(), "stress: fixed buffers active");
            rd.start({spath}, 12);

            constexpr int kThreads = 12;
            constexpr int kIters = 24;
            const size_t batch_sizes[] = {1u, 17u, 64u, 128u, 256u};
            std::atomic<int> bad{0};
            std::vector<std::thread> threads;
            for (int t = 0; t < kThreads; ++t) {
                threads.emplace_back([&, t]() {
                    for (int it = 0; it < kIters; ++it) {
                        const size_t bn = batch_sizes[(t + it) % 5];
                        std::vector<uint8_t> dw(bn * kWeightBytes, 0), ds(bn * kScaleBytes, 0);
                        EgBatch b;
                        b.reads.reserve(bn);
                        for (size_t i = 0; i < bn; ++i) {
                            const uint64_t r = (static_cast<uint64_t>(t) * 97ULL + static_cast<uint64_t>(it) * 31ULL +
                                                i * 19ULL) %
                                               kRows;
                            EgRead q;
                            q.file = 0;
                            q.off = kWeightOff + r * kWeightBytes;
                            q.n = kWeightBytes;
                            q.file2 = 0;
                            q.off2 = kScaleOff + r * kScaleBytes;
                            q.n2 = kScaleBytes;
                            q.dst = dw.data() + i * kWeightBytes;
                            q.scales = ds.data() + i * kScaleBytes;
                            b.reads.push_back(q);
                        }
                        rd.submit(b);
                        rd.wait(b);
                        for (size_t i = 0; i < bn; ++i) {
                            const uint64_t r = (static_cast<uint64_t>(t) * 97ULL + static_cast<uint64_t>(it) * 31ULL +
                                                i * 19ULL) %
                                               kRows;
                            if (b.ok[i] != 1 ||
                                std::memcmp(dw.data() + i * kWeightBytes, raw.data() + kWeightOff + r * kWeightBytes,
                                            kWeightBytes) != 0 ||
                                std::memcmp(ds.data() + i * kScaleBytes, raw.data() + kScaleOff + r * kScaleBytes,
                                            kScaleBytes) != 0) {
                                bad.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                        if (it % 8 == 0) {
                            // Exercise concurrent oversized fallback alongside fixed io_uring traffic.
                            std::vector<uint8_t> obuf(kOversizedBytes, 0);
                            EgBatch ob;
                            EgRead q;
                            q.file = 0; q.off = kOversizedOff; q.n = static_cast<uint32_t>(kOversizedBytes);
                            q.dst = obuf.data();
                            ob.reads.push_back(q);
                            rd.submit(ob);
                            rd.wait(ob);
                            if (ob.uring || ob.ok[0] != 1 ||
                                std::memcmp(obuf.data(), raw.data() + kOversizedOff, kOversizedBytes) != 0) {
                                bad.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            CHECK(bad.load() == 0, "12-thread concurrent fixed-buffer stress 100% bit-exact");
            CHECK(rd.uring_fixed_reads() > 0ULL && rd.uring_fallbacks() == 0ULL,
                  "12-thread stress served via fixed buffers with 0 fallbacks");
            rd.stop();
        }

        // 2c. Clean teardown / re-init cycles verifying synchronous IORING_UNREGISTER_BUFFERS (no memlock leak).
        uint32_t baseline_slots = 0u;
        for (int cyc = 0; cyc < 10; ++cyc) {
            EgReader rd;
            CHECK(rd.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes}) == 1u, "cycle: odirect");
            EgReader::UringOptions opts;
            opts.fixed_bufs = 1;
            opts.quiet = true;
            int uerr = 0;
            CHECK(rd.enable_linux_uring(&uerr, opts), "cycle: enable_linux_uring");
            CHECK(rd.uring_fixed_active(), "cycle: fixed buffers registered");
            if (cyc == 0) baseline_slots = rd.uring_fixed_slots();
            else CHECK(rd.uring_fixed_slots() == baseline_slots, "cycle: no memlock leak across re-init");
            rd.start({spath}, 2);
            std::vector<uint8_t> out(kWeightBytes, 0);
            EgBatch b;
            EgRead q;
            q.file = 0; q.off = kWeightOff; q.n = kWeightBytes; q.dst = out.data();
            b.reads.push_back(q);
            rd.submit(b);
            rd.wait(b);
            CHECK(b.uring && b.ok[0] == 1 &&
                      std::memcmp(out.data(), raw.data() + kWeightOff, kWeightBytes) == 0,
                  "cycle: read byte-exact");
            rd.stop();
        }

        // 2d. Verify real DS4_ENGRAM_IOURING_FIXED env var via the 1-arg enable_linux_uring(&uerr) call path.
        {
            ::unsetenv("DS4_ENGRAM_IOURING_FIXED");
            EgReader rd_def;
            CHECK(rd_def.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes}) == 1u, "env def: odirect");
            int uerr = 0;
            CHECK(rd_def.enable_linux_uring(&uerr), "env def: enable_linux_uring");
            CHECK(rd_def.uring_fixed_active(), "env def: DS4_ENGRAM_IOURING_FIXED unset defaults ON");
            rd_def.stop();

            ::setenv("DS4_ENGRAM_IOURING_FIXED", "0", 1);
            EgReader rd_off;
            CHECK(rd_off.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes}) == 1u, "env off: odirect");
            CHECK(rd_off.enable_linux_uring(&uerr), "env off: enable_linux_uring");
            CHECK(!rd_off.uring_fixed_active(), "env off: DS4_ENGRAM_IOURING_FIXED=0 disables");
            rd_off.stop();

            ::setenv("DS4_ENGRAM_IOURING_FIXED", "1", 1);
            EgReader rd_on;
            CHECK(rd_on.enable_linux_odirect({spath}, {1}, {kWeightOff}, {kWeightBytes}) == 1u, "env on: odirect");
            CHECK(rd_on.enable_linux_uring(&uerr), "env on: enable_linux_uring");
            CHECK(rd_on.uring_fixed_active(), "env on: DS4_ENGRAM_IOURING_FIXED=1 enables");
            rd_on.stop();
            ::unsetenv("DS4_ENGRAM_IOURING_FIXED");
        }
    }

    std::remove(spath.c_str());
    if (created_dir) (void) ::rmdir(dir.c_str());
#endif
}

void test_eg_dedup_table() {
    EgDedupTable tbl;
    CHECK(tbl.capacity() == 0u && tbl.size() == 0u, "initial table allocates 0 slots");

    // 1. Exact parity vs std::unordered_map across random/adversarial/boundary keys and repeated resets.
    uint64_t rng = 0xd1b54a32d192ed03ULL;
    auto next_rng = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545f4914f6cdd1dULL;
    };

    const uint64_t* stable_ptr = nullptr;
    size_t stable_cap = 0;
    for (int round = 0; round < 32; ++round) {
        const size_t n = 256u;
        tbl.reset(n);
        if (round == 0) {
            stable_ptr = tbl.keys_data();
            stable_cap = tbl.capacity();
            CHECK(stable_cap >= 512u && (stable_cap & (stable_cap - 1u)) == 0u,
                  "power-of-two capacity enforcing load factor <= 0.5");
        } else {
            CHECK(tbl.keys_data() == stable_ptr && tbl.capacity() == stable_cap,
                  "steady-state reset() performs zero reallocations");
            CHECK(tbl.size() == 0u, "reset clears logical size");
        }

        std::unordered_map<uint64_t, int> ref;
        ref.reserve(n);
        std::vector<std::pair<int, int>> got_dups, ref_dups;
        int got_reads = 0, ref_reads = 0;

        // Seed boundary and stride-colliding keys on every round.
        std::vector<uint64_t> batch_keys = {0ULL, 1ULL, UINT64_MAX, UINT64_MAX - 1ULL, 0ULL, UINT64_MAX,
                                            (1ULL << 16), (2ULL << 16), (1ULL << 16), (1ULL << 32), (1ULL << 32)};
        while (batch_keys.size() < n) {
            const uint64_t r = next_rng();
            // Mix low-entropy Engram-like keys (id * 8 + layer) to trigger duplicates and collisions.
            const uint64_t k = (r & 3u) == 0u ? ((r % 32ULL) * 8ULL + (r & 1ULL)) : ((r % 96ULL) << 3);
            batch_keys.push_back(k);
        }

        for (size_t i = 0; i < batch_keys.size(); ++i) {
            const uint64_t k = batch_keys[i];
            const int prev_got = tbl.find_or_insert(k, got_reads);
            if (prev_got >= 0) {
                got_dups.push_back({prev_got, static_cast<int>(i)});
            } else {
                ++got_reads;
            }

            const auto it = ref.find(k);
            if (it != ref.end()) {
                ref_dups.push_back({it->second, static_cast<int>(i)});
            } else {
                ref.emplace(k, ref_reads);
                ++ref_reads;
            }
        }
        CHECK(got_reads == ref_reads, "exact canonical read count parity");
        CHECK(got_dups == ref_dups, "exact canonical-first dup order parity");
        CHECK(tbl.size() == ref.size(), "exact unique entry count");
        CHECK(tbl.size() * 2u <= tbl.capacity(), "load factor stays <= 0.5");
    }

    // 2. Dynamic growth when actual entries vastly exceed reset() hint.
    tbl.reset(4u);
    std::unordered_map<uint64_t, int> big_ref;
    constexpr int kGrowN = 1000;
    for (int i = 0; i < kGrowN; ++i) {
        const uint64_t k = static_cast<uint64_t>(i) * 4096ULL + 1ULL;  // high-stride keys
        CHECK(tbl.find_or_insert(k, i) == -1, "first insert returns -1 during growth");
        big_ref.emplace(k, i);
    }
    CHECK(tbl.size() == static_cast<size_t>(kGrowN), "all grown entries accounted");
    CHECK(tbl.size() * 2u <= tbl.capacity() && (tbl.capacity() & (tbl.capacity() - 1u)) == 0u,
          "grown table stays power-of-two with load factor <= 0.5");
    for (int i = 0; i < kGrowN; ++i) {
        const uint64_t k = static_cast<uint64_t>(i) * 4096ULL + 1ULL;
        CHECK(tbl.find_or_insert(k, 99999) == big_ref[k], "grown entries remain intact after rehash");
    }

    // 3. Generation wraparound: UINT32_MAX -> reset() -> 1 invalidates every prior entry cleanly.
    const size_t cap_before_wrap = tbl.capacity();
    tbl.reset(16u);
    tbl.set_generation_for_test(std::numeric_limits<uint32_t>::max());
    // Re-insert keys stamped directly at UINT32_MAX.
    for (uint64_t k = 0; k < 64ULL; ++k) {
        CHECK(tbl.find_or_insert(k, static_cast<int>(k)) == -1, "insert at UINT32_MAX");
    }
    CHECK(tbl.find_or_insert(42ULL, 999) == 42, "hit at UINT32_MAX");
    tbl.reset(16u);  // wraps uint32_t UINT32_MAX + 1 == 0 -> zeros slot_gen_, sets gen_ = 1
    CHECK(tbl.generation() == 1u, "gen wraps cleanly from UINT32_MAX to 1");
    CHECK(tbl.capacity() == cap_before_wrap, "wraparound reset does not reallocate");
    for (uint64_t k = 0; k < 64ULL; ++k) {
        CHECK(tbl.find_or_insert(k, static_cast<int>(k + 1000)) == -1,
              "no stale slot survives UINT32_MAX wraparound");
    }
    CHECK(tbl.find_or_insert(7ULL, 0) == 1007, "new entries valid after wraparound");
    tbl.reset(16u);
    CHECK(tbl.generation() == 2u, "gen increments normally after wraparound");
}

void test_engram_async_inserter() {
    // 1. Env parser checks for DS4_ENGRAM_ASYNC_Q.
    CHECK(EngramAsyncInserter::parse_queue_cap(nullptr) == EngramAsyncInserter::kDefaultQueueCap, "async q default");
    CHECK(EngramAsyncInserter::parse_queue_cap("") == EngramAsyncInserter::kDefaultQueueCap, "async q empty");
    CHECK(EngramAsyncInserter::parse_queue_cap("2048") == 2048u, "async q 2048");
    CHECK(EngramAsyncInserter::parse_queue_cap(" 512 ") == 512u, "async q whitespace");
    CHECK(EngramAsyncInserter::parse_queue_cap("0") == EngramAsyncInserter::kMinQueueCap, "async q 0 clamps to min");
    CHECK(EngramAsyncInserter::parse_queue_cap("-5") == EngramAsyncInserter::kMinQueueCap, "async q negative clamps");
    CHECK(EngramAsyncInserter::parse_queue_cap("999999999") == EngramAsyncInserter::kMaxQueueCap,
          "async q huge clamps to max");
    CHECK(EngramAsyncInserter::parse_queue_cap("bad") == EngramAsyncInserter::kDefaultQueueCap, "async q invalid");
    CHECK(EngramAsyncInserter::parse_queue_cap("128x") == EngramAsyncInserter::kDefaultQueueCap, "async q trailing");

    // 1b. Async insertion eligibility predicate (should_async_insert / should_use).
    CHECK(!EngramAsyncInserter::should_async_insert(false, true, true, 16u, 4096u), "should_async_insert: !use_lru");
    CHECK(!EngramAsyncInserter::should_async_insert(true, false, true, 16u, 4096u),
          "should_async_insert: !account (prefetch/read-ahead must insert sync)");
    CHECK(!EngramAsyncInserter::should_async_insert(true, true, false, 16u, 4096u), "should_async_insert: !running");
    CHECK(!EngramAsyncInserter::should_async_insert(true, true, true, 16u, 0u), "should_async_insert: zero qcap");
    CHECK(!EngramAsyncInserter::should_async_insert(true, true, true, 4097u, 4096u),
          "should_async_insert: oversized prefill batch must insert sync");
    CHECK(EngramAsyncInserter::should_async_insert(true, true, true, 4096u, 4096u),
          "should_async_insert: exact queue_cap allowed");
    CHECK(EngramAsyncInserter::should_async_insert(true, true, true, 256u, 4096u),
          "should_async_insert: decode batch allowed");
    {
        EngramAsyncInserter idle;
        CHECK(!idle.should_use(true, 1u), "should_use false when stopped");
        CHECK(!idle.should_use(false, 1u), "should_use false when stopped and !account");
    }

    constexpr size_t kCode = 256;
    constexpr size_t kScale = 8;
    constexpr size_t kEntry = kCode + kScale;
    const uint64_t lru_budget = 256ULL * (sizeof(EngramLruCache::SetMeta) + 8ULL * kEntry);  // 2048 slots

    // 2. Single-producer enqueue_batch + immediate source poisoning (proves zero aliasing / lifetime safety)
    //    and verifies ok != 1 rows (failed=0, sorted-dup=2) are skipped.
    {
        EngramLruCache lru;
        CHECK(lru.init(lru_budget, kEntry), "async test lru init");
        EngramAsyncInserter ins;
        CHECK(ins.start(&lru, kEntry, 512u), "async inserter start");
        CHECK(ins.should_use(true, 0u), "should_use true for accounted empty batch");
        CHECK(ins.should_use(true, 512u), "should_use true at exact queue_cap");
        CHECK(!ins.should_use(true, 513u), "should_use false above queue_cap");
        CHECK(!ins.should_use(false, 1u), "should_use false for !account even when small");
        CHECK(!ins.should_use(false, 512u), "should_use false for !account at queue_cap");

        constexpr size_t kRows = 200;
        std::vector<uint8_t> codes(kRows * kCode), scales(kRows * kScale);
        EgBatch b;
        b.reads.resize(kRows);
        b.ok.assign(kRows, 1u);
        for (size_t i = 0; i < kRows; ++i) {
            for (size_t j = 0; j < kCode; ++j) codes[i * kCode + j] = weight_byte(i, j);
            for (size_t j = 0; j < kScale; ++j) scales[i * kScale + j] = scale_byte(i, j);
            b.reads[i].key = static_cast<uint64_t>(i);
            b.reads[i].dst = codes.data() + i * kCode;
            b.reads[i].scales = scales.data() + i * kScale;
            if (i % 10 == 3) b.ok[i] = 0u;  // failed read: must NOT enter LRU
            if (i % 10 == 7) b.ok[i] = 2u;  // sorted dup: must NOT enter LRU
        }
        const size_t expected = kRows - (kRows / 10) * 2;
        const size_t added = ins.enqueue_batch(b, kCode, kScale, /*notify_now=*/false);
        CHECK(added == expected, "enqueue_batch enqueued only ok==1 rows");
        // Immediately poison source buffers BEFORE notify() or flush()!
        std::memset(codes.data(), 0xA5, codes.size());
        std::memset(scales.data(), 0x5A, scales.size());
        ins.notify();
        ins.flush();

        CHECK(ins.enqueued() == expected && ins.inserted() == expected && ins.dropped() == 0u,
              "single-producer flush counters exact");
        std::vector<uint8_t> out_c(kCode), out_s(kScale);
        for (size_t i = 0; i < kRows; ++i) {
            const bool hit = lru.lookup_split(static_cast<uint64_t>(i), out_c.data(), kCode, out_s.data(), kScale);
            if (i % 10 == 3 || i % 10 == 7) {
                CHECK(!hit, "non-ok==1 row skipped by async inserter");
            } else {
                CHECK(hit, "ok==1 row resident after flush");
                for (size_t j = 0; j < kCode; ++j)
                    CHECK(out_c[j] == weight_byte(i, j), "poisoned source did not corrupt cached code bytes");
                for (size_t j = 0; j < kScale; ++j)
                    CHECK(out_s[j] == scale_byte(i, j), "poisoned source did not corrupt cached scale bytes");
            }
        }
        ins.stop(true);
        lru.close();
    }

    // 3. Multi-producer concurrent enqueue_batch with immediate source poisoning + zero drops.
    {
        // Use a large cache (4096 sets = 32768 ways) so all 1600 distinct rows fit with zero evictions.
        const uint64_t big_budget = 4096ULL * (sizeof(EngramLruCache::SetMeta) + 8ULL * kEntry);
        EngramLruCache lru;
        CHECK(lru.init(big_budget, kEntry), "mp lru init");
        EngramAsyncInserter ins;
        CHECK(ins.start(&lru, kEntry, 4096u), "mp async inserter start");

        constexpr int kProducers = 8;
        constexpr size_t kPerProd = 200;
        std::vector<std::thread> threads;
        std::atomic<uint64_t> total_added{0};
        for (int p = 0; p < kProducers; ++p) {
            threads.emplace_back([&, p]() {
                std::vector<uint8_t> lc(16 * kCode), ls(16 * kScale);
                EgBatch b;
                for (size_t base = 0; base < kPerProd; base += 16) {
                    const size_t cnt = (std::min)(size_t{16}, kPerProd - base);
                    b.clear();
                    b.reads.resize(cnt);
                    b.ok.assign(cnt, 1u);
                    for (size_t i = 0; i < cnt; ++i) {
                        const uint64_t key = static_cast<uint64_t>(p) * 10000ULL + static_cast<uint64_t>(base + i);
                        for (size_t j = 0; j < kCode; ++j) lc[i * kCode + j] = weight_byte(key, j);
                        for (size_t j = 0; j < kScale; ++j) ls[i * kScale + j] = scale_byte(key, j);
                        b.reads[i].key = key;
                        b.reads[i].dst = lc.data() + i * kCode;
                        b.reads[i].scales = ls.data() + i * kScale;
                    }
                    total_added.fetch_add(ins.enqueue_batch(b, kCode, kScale, true), std::memory_order_relaxed);
                    // Immediately poison before next iteration reuses lc/ls!
                    std::memset(lc.data(), 0xA5, lc.size());
                    std::memset(ls.data(), 0x5A, ls.size());
                }
            });
        }
        for (auto& th : threads) th.join();
        ins.flush();

        const uint64_t total_rows = static_cast<uint64_t>(kProducers) * kPerProd;
        CHECK(total_added.load() == total_rows, "mp all rows enqueued");
        CHECK(ins.inserted() == total_rows && ins.dropped() == 0u, "mp zero drops and all inserted");

        std::vector<uint8_t> out_c(kCode), out_s(kScale);
        int bad = 0;
        for (int p = 0; p < kProducers; ++p) {
            for (size_t i = 0; i < kPerProd; ++i) {
                const uint64_t key = static_cast<uint64_t>(p) * 10000ULL + static_cast<uint64_t>(i);
                if (!lru.lookup_split(key, out_c.data(), kCode, out_s.data(), kScale)) {
                    ++bad;
                    continue;
                }
                for (size_t j = 0; j < kCode; ++j) {
                    if (out_c[j] != weight_byte(key, j)) {
                        ++bad;
                        break;
                    }
                }
                for (size_t j = 0; j < kScale; ++j) {
                    if (out_s[j] != scale_byte(key, j)) {
                        ++bad;
                        break;
                    }
                }
            }
        }
        CHECK(bad == 0, "mp poisoned-source rows are 100% bit-exact in LRU");
        ins.stop(false);
        lru.close();
    }

    // 4. Bounded drop-on-full non-blocking stress under high contention (tiny ring cap=16, 8 producers).
    {
        EngramLruCache lru;
        CHECK(lru.init(lru_budget, kEntry), "drop stress lru init");
        EngramAsyncInserter ins;
        CHECK(ins.start(&lru, kEntry, 16u), "drop stress start with tiny cap=16");

        constexpr int kProducers = 8;
        constexpr size_t kPerProd = 800;
        std::vector<std::thread> threads;
        for (int p = 0; p < kProducers; ++p) {
            threads.emplace_back([&, p]() {
                std::vector<uint8_t> lc(kCode), ls(kScale);
                for (size_t i = 0; i < kPerProd; ++i) {
                    const uint64_t key = static_cast<uint64_t>(p) * 10000ULL + static_cast<uint64_t>(i);
                    for (size_t j = 0; j < kCode; ++j) lc[j] = weight_byte(key, j);
                    for (size_t j = 0; j < kScale; ++j) ls[j] = scale_byte(key, j);
                    (void) ins.enqueue(key, lc.data(), kCode, ls.data(), kScale, true);
                    std::memset(lc.data(), 0xA5, lc.size());
                    std::memset(ls.data(), 0x5A, ls.size());
                }
            });
        }
        for (auto& th : threads) th.join();
        ins.flush();

        const uint64_t total_rows = static_cast<uint64_t>(kProducers) * kPerProd;
        CHECK(ins.enqueued() + ins.dropped() == total_rows, "drop-on-full accounting exact (enqueued+dropped==total)");
        CHECK(ins.inserted() == ins.enqueued(), "every non-dropped row drained into LRU");
        CHECK(ins.pending() == 0u, "zero pending after flush");

        // Verify every row present in LRU is 100% bit-exact (zero torn payloads).
        std::vector<uint8_t> out_c(kCode), out_s(kScale);
        uint64_t verified = 0;
        int bad = 0;
        for (int p = 0; p < kProducers; ++p) {
            for (size_t i = 0; i < kPerProd; ++i) {
                const uint64_t key = static_cast<uint64_t>(p) * 10000ULL + static_cast<uint64_t>(i);
                if (lru.lookup_split(key, out_c.data(), kCode, out_s.data(), kScale)) {
                    ++verified;
                    for (size_t j = 0; j < kCode; ++j) {
                        if (out_c[j] != weight_byte(key, j)) {
                            ++bad;
                            break;
                        }
                    }
                    for (size_t j = 0; j < kScale; ++j) {
                        if (out_s[j] != scale_byte(key, j)) {
                            ++bad;
                            break;
                        }
                    }
                }
            }
        }
        CHECK(verified > 0u && bad == 0, "drop-on-full stress leaves zero corrupted entries");
        std::printf("ds4_engram_io_test: async drop stress enqueued=%llu dropped=%llu verified=%llu\n",
                    static_cast<unsigned long long>(ins.enqueued()), static_cast<unsigned long long>(ins.dropped()),
                    static_cast<unsigned long long>(verified));
        ins.stop(false);
        lru.close();
    }

    // 5. Rapid start/stop cycles and destructor teardown safety BEFORE lru.close().
    {
        EngramLruCache lru;
        CHECK(lru.init(lru_budget, kEntry), "lifecycle lru init");
        std::vector<uint8_t> lc(kCode, 0x33), ls(kScale, 0x44);
        for (int cycle = 0; cycle < 20; ++cycle) {
            EngramAsyncInserter ins;
            CHECK(ins.start(&lru, kEntry, 64u), "lifecycle start");
            for (int i = 0; i < 32; ++i) {
                (void) ins.enqueue(static_cast<uint64_t>(cycle * 100 + i), lc.data(), kCode, ls.data(), kScale, true);
            }
            if (cycle % 2 == 0) {
                ins.stop(false);  // immediate discard-stop
            } else if (cycle % 4 == 1) {
                ins.flush();
                ins.stop(true);
            }
            // else rely on ~EngramAsyncInserter() stopping & joining safely before next cycle / lru.close()
        }
        lru.close();
    }
}

void test_end_to_end_reader_dedup_async_lru() {
    bool has_odirect = false;
    const std::string dir = find_odirect_dir(has_odirect);
    const std::string fpath = make_temp_path(dir, "e2e_dedup_async.bin");

    constexpr uint64_t kRows = 256;
    constexpr uint64_t kWeightOff = 664ULL;
    constexpr size_t kCode = 256;
    constexpr size_t kScale = 8;
    constexpr size_t kEntry = kCode + kScale;
    constexpr uint64_t kScaleOff = kWeightOff + kRows * kCode;
    constexpr uint64_t kFileTotal = kScaleOff + kRows * kScale + 113ULL;

    std::vector<uint8_t> raw(static_cast<size_t>(kFileTotal), 0x77);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (size_t j = 0; j < kCode; ++j) raw[static_cast<size_t>(kWeightOff + r * kCode + j)] = weight_byte(r, j);
        for (size_t j = 0; j < kScale; ++j) raw[static_cast<size_t>(kScaleOff + r * kScale + j)] = scale_byte(r, j);
    }
    {
        std::ofstream f(fpath, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }

    // Run identical eg_issue + EgReader + eg_finish + poison + flush flow under both pread and io_uring (when avail).
    for (int mode = 0; mode < 2; ++mode) {
        const bool want_uring = (mode == 1);
        EgReader rd;
        std::string perr;
        if (want_uring) {
#if defined(__linux__)
            CHECK(rd.pin_scale_range(fpath, 0, kScaleOff, kRows * kScale, kScale, true, perr),
                  "e2e uring pin_scale_range");
            const size_t act = rd.enable_linux_odirect({fpath}, {1}, {kWeightOff}, {kCode});
            int uerr = 0;
            if (act == 0 || !rd.enable_linux_uring(&uerr)) {
                std::printf("ds4_engram_io_test: e2e mode=io_uring skipped (unavailable, errno=%d)\n", uerr);
                continue;
            }
#else
            continue;
#endif
        }
        rd.start({fpath}, 4);

        EngramLruCache lru;
        const uint64_t budget = 256ULL * (sizeof(EngramLruCache::SetMeta) + 8ULL * kEntry);
        CHECK(lru.init(budget, kEntry, 0, /*use_thp=*/true, /*prefault=*/true), "e2e lru init (thp+prefault)");
        EngramAsyncInserter ins;
        CHECK(ins.start(&lru, kEntry, 1024u), "e2e async inserter start");

        // N=8 window with 16 cols = 128 logical lookups containing intentional duplicates.
        constexpr size_t kLookups = 128;
        std::vector<uint64_t> row_ids(kLookups);
        for (size_t i = 0; i < kLookups; ++i) row_ids[i] = (i * 13ULL) % 48ULL;

        std::vector<uint8_t> dst_c(kLookups * kCode, 0), dst_s(kLookups * kScale, 0);
        EgBatch b;
        b.clear();
        b.dedup.reset(kLookups);
        std::unordered_map<uint64_t, int> ref_first;
        std::vector<std::pair<int, size_t>> ref_dups;

        for (size_t i = 0; i < kLookups; ++i) {
            const uint64_t r = row_ids[i];
            const uint64_t key = r * 8ULL;
            uint8_t* cd = dst_c.data() + i * kCode;
            uint8_t* sd = dst_s.data() + i * kScale;
            const int prev = b.dedup.find_or_insert(key, static_cast<int>(b.reads.size()));
            const auto it = ref_first.find(key);
            if (it != ref_first.end()) {
                CHECK(prev == it->second, "e2e dedup matches std::unordered_map canonical index");
                ref_dups.push_back({it->second, i});
            } else {
                CHECK(prev == -1, "e2e dedup first occurrence returns -1");
                ref_first.emplace(key, static_cast<int>(b.reads.size()));
            }
            if (prev >= 0) {
                b.dups.push_back({prev, {cd, sd}});
                continue;
            }
            EgRead q;
            q.file = 0;
            q.off = kWeightOff + r * kCode;
            q.n = kCode;
            q.file2 = 0;
            q.off2 = kScaleOff + r * kScale;
            q.n2 = kScale;
            q.dst = cd;
            q.scales = sd;
            q.key = key;
            b.reads.push_back(q);
        }
        CHECK(b.dups.size() == ref_dups.size(), "e2e dup count matches reference");

        rd.submit(b);
        rd.wait(b);
        if (want_uring) CHECK(b.uring, "e2e io_uring mode actually used io_uring");
        else CHECK(!b.uring, "e2e pread mode used pread worker pool");

        for (const auto& d : b.dups) {
            const EgRead& canon = b.reads[static_cast<size_t>(d.first)];
            CHECK(b.ok[static_cast<size_t>(d.first)] == 1u, "e2e canonical read ok");
            std::memcpy(d.second.first, canon.dst, kCode);
            std::memcpy(d.second.second, canon.scales, kScale);
        }
        const size_t queued = ins.enqueue_batch(b, kCode, kScale, /*notify_now=*/false);
        CHECK(queued == b.reads.size(), "e2e queued all canonical reads");
        b.post.store(2, std::memory_order_release);
        ins.notify();

        // Check pass-1 bytes BEFORE poisoning staging buffer, then poison staging buffer immediately.
        for (size_t i = 0; i < kLookups; ++i) {
            const uint64_t r = row_ids[i];
            for (size_t j = 0; j < kCode; ++j) CHECK(dst_c[i * kCode + j] == weight_byte(r, j), "e2e pass1 code");
            for (size_t j = 0; j < kScale; ++j) CHECK(dst_s[i * kScale + j] == scale_byte(r, j), "e2e pass1 scale");
        }
        std::memset(dst_c.data(), 0xA5, dst_c.size());
        std::memset(dst_s.data(), 0x5A, dst_s.size());

        // Drain async inserter and verify pass-2 hits 100% in LRU with exact bytes.
        ins.flush();
        for (size_t i = 0; i < kLookups; ++i) {
            const uint64_t r = row_ids[i];
            std::vector<uint8_t> wc(kCode), ws(kScale);
            CHECK(lru.lookup_split(r * 8ULL, wc.data(), kCode, ws.data(), kScale), "e2e pass2 LRU hit");
            for (size_t j = 0; j < kCode; ++j) CHECK(wc[j] == weight_byte(r, j), "e2e pass2 code exact");
            for (size_t j = 0; j < kScale; ++j) CHECK(ws[j] == scale_byte(r, j), "e2e pass2 scale exact");
        }

        ins.stop(false);
        rd.stop();
        lru.close();
        std::printf("ds4_engram_io_test: e2e mode=%s canonical=%zu dups=%zu PASS\n",
                    want_uring ? "io_uring" : "pread", b.reads.size(), b.dups.size());
    }

    std::remove(fpath.c_str());
}

static void test_pr2115_engram_bounds_and_lifecycle() {
    const std::string fpath = make_temp_path("/tmp", "maya_eg_2115.bin");
    {
        FILE* f = std::fopen(fpath.c_str(), "wb");
        CHECK(f != nullptr, "pr2115 create temp file");
        std::vector<uint8_t> data(4096, 0x5Au);
        CHECK(std::fwrite(data.data(), 1, data.size(), f) == data.size(), "pr2115 write temp file");
        std::fclose(f);
    }
    // 0-thread submit / submit_zones must fail cleanly without div-by-zero or hang.
    {
        EgReader rd;
        EgBatch b;
        uint8_t dst[64]{};
        EgRead r{};
        r.file = 0;
        r.off = 0;
        r.n = 64;
        r.dst = dst;
        b.reads.push_back(r);
        rd.submit(b);
        rd.wait(b);
        CHECK(b.ok.size() == 1 && b.ok[0] == 0, "pr2115 0-thread submit fails cleanly");
        rd.submit_zones(b, 64 << 10);
        rd.wait(b);
        CHECK(b.ok.size() == 1 && b.ok[0] == 0, "pr2115 0-thread submit_zones fails cleanly");
    }
    // start -> stop -> start resets quit_ and ignores duplicate start; rejects zero-length and bad mx8 rows.
    {
        EgReader rd;
        rd.start({fpath}, 1);
        rd.start({fpath}, 1);   // must ignore second start
        CHECK(rd.threads() == 1, "pr2115 duplicate start ignored");
        rd.stop();
        rd.start({fpath}, 1);
        EgBatch b;
        uint8_t dst[64]{}, sc[8]{};
        EgRead r_ok{};
        r_ok.file = 0;
        r_ok.off = 0;
        r_ok.n = 32;
        r_ok.dst = dst;
        EgRead r_zero = r_ok;
        r_zero.n = 0;
        EgRead r_bad_mx = r_ok;
        r_bad_mx.mx8 = true;
        r_bad_mx.n = 34;   // not multiple of 33
        r_bad_mx.scales = sc;
        b.reads = {r_ok, r_zero, r_bad_mx};
        rd.submit(b);
        rd.wait(b);
        CHECK(b.ok.size() == 3 && b.ok[0] == 1 && b.ok[1] == 0 && b.ok[2] == 0,
              "pr2115 restart reads valid row and rejects zero-len / non-33 mx8");
        rd.stop();
    }
    std::remove(fpath.c_str());
}

}  // namespace

int main() {
    test_env_parsers_and_eg_threads();
    test_64bit_lru_sizing_48gb_and_beyond();
    test_zero_ram_lru_disabled();
    test_exact_8way_lru_and_64stripe_stress();
    test_uneven_stripe_payloads();
    test_odirect_parity_pinned_scales_and_fallback();
    test_linux_uring_odirect_overlapping_and_fallbacks();
    test_linux_uring_fixed_buffers_parity_and_stress();
    test_eg_dedup_table();
    test_engram_async_inserter();
    test_end_to_end_reader_dedup_async_lru();
    test_pr2115_engram_bounds_and_lifecycle();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_engram_io_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_engram_io_test: PASS\n");
    return 0;
}
