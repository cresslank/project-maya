// src/kernels/cpu/exl3_cpu_bench.cpp - how fast does this CPU run EXL3 routed experts on the CPU lane?
//
//   exl3_cpu_bench [--geom glm53|ds41] [--E N] [--FF N] [--rows] [--split-cols]
//                  [--dual-ccd] [--ccd0 list] [--ccd1 list]
//                  [--K 3,4] [--threads 1,6,12,24] [--tokens 1,2,4,8] [--tiers 0,1,2,3]
//                  [--mb 640] [--per-call 4] [--pin] [--hot-only | --cold-only]
//
// Defaults match upstream GLM-5.3-Flash (4096 -> 2048 -> 4096, band mode, --per-call 4, --K 3,4).
// --geom ds41 selects DeepSeek-V4.1-Flash (5120 -> 2304 -> 5120).
// --rows switches both HOT and COLD to the split-K rows kernel (exl3_cpu_rows_acc_cols_on) matching ds4_cpu_exl3.hpp.
// --split-cols enables column-run splitting (exl3_split_runs) in --rows mode.
// --dual-ccd runs disjoint experts concurrently on CCD0 and CCD1 (auto-detected via Linux sysfs L3 domains, largest
// L3 first, physical cores before SMT siblings; overridable with --ccd0/--ccd1).
#include "maya/kernels/cpu/exl3_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace kc = maya::kernels::cpu;
using clk = std::chrono::steady_clock;

namespace {

struct Geom {
    int E = 4096, FF = 2048;
    int gb() const { return FF / 128; }
    int db() const { return E / 128; }
    int gq() const { return E / 256; }
    int dq() const { return FF / 128; }
    int kh() const { return E / 32; }
    double weights_per_exp() const { return 3.0 * (double) E * (double) FF; }
};

// Matches src/ds4/ds4_cpu_exl3.hpp::exl3_split_runs (DS4_CPU_SPLIT_COLS).
constexpr int kSplitJobs = 8;
int exl3_split_runs(int jobs, int threads, int bands) {
    if (jobs <= 0 || threads <= 1 || bands <= 1 || (long) jobs >= (long) kSplitJobs * threads) return 1;
    int best = 1;
    long best_t = ((long) jobs + threads - 1) / threads;
    for (int s = 2; s <= bands && (long) jobs * s <= (long) kSplitJobs * threads; ++s) {
        if (bands % s != 0) continue;
        const long t = ((long) jobs * s + threads - 1) / threads;
        if (t * best < best_t * s) {
            best = s;
            best_t = t;
        }
    }
    return best;
}

double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

void pin_to(int cpu) {
#if defined(__linux__)
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
#else
    (void) cpu;
#endif
}

std::string format_cpu_list(const std::vector<int>& v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out += ',';
        out += std::to_string(v[i]);
    }
    return out;
}

std::vector<int> int_list(const char* s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        if (!t.empty()) v.push_back(std::atoi(t.c_str()));
    }
    return v;
}

#if defined(__linux__)
std::string read_sysfs_line(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
    return line;
}

uint64_t parse_cache_size_bytes(const std::string& raw) {
    size_t i = 0;
    while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
    if (i == raw.size() || !std::isdigit(static_cast<unsigned char>(raw[i]))) return 0;
    uint64_t val = 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    while (i < raw.size() && std::isdigit(static_cast<unsigned char>(raw[i]))) {
        const uint64_t d = (uint64_t) (raw[i] - '0');
        if (val > (kMax - d) / 10) return 0;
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
        else return 0;
    }
    if (val == 0 || val > kMax / mult) return 0;
    return val * mult;
}

std::vector<int> get_allowed_cpus() {
    std::vector<int> out;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) out.push_back(c);
    }
    return out;
}

std::vector<int> order_phys_first(const std::vector<int>& cpus) {
    struct Entry {
        int pkg = 0, core = 0, cpu = 0;
    };
    std::vector<Entry> all;
    all.reserve(cpus.size());
    for (int c : cpus) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        const std::string pkg_s = read_sysfs_line(base + "physical_package_id");
        const std::string core_s = read_sysfs_line(base + "core_id");
        Entry e;
        e.pkg = pkg_s.empty() ? 0 : std::atoi(pkg_s.c_str());
        e.core = core_s.empty() ? c : std::atoi(core_s.c_str());
        e.cpu = c;
        all.push_back(e);
    }
    std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) {
        return std::tie(a.pkg, a.core, a.cpu) < std::tie(b.pkg, b.core, b.cpu);
    });
    std::vector<int> phys, smt;
    int prev_pkg = -1, prev_core = -1;
    bool have_prev = false;
    for (const auto& e : all) {
        if (!have_prev || e.pkg != prev_pkg || e.core != prev_core) {
            phys.push_back(e.cpu);
            prev_pkg = e.pkg;
            prev_core = e.core;
            have_prev = true;
        } else {
            smt.push_back(e.cpu);
        }
    }
    phys.insert(phys.end(), smt.begin(), smt.end());
    return phys;
}

void detect_ccd_cpus(std::vector<int>& ccd0, std::vector<int>& ccd1) {
    ccd0.clear();
    ccd1.clear();
    const std::vector<int> allowed = get_allowed_cpus();
    struct Domain {
        uint64_t l3_bytes = 0;
        int min_cpu = std::numeric_limits<int>::max();
        std::vector<int> cpus;
    };
    std::map<std::string, Domain> domains;
    for (int c : allowed) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/";
        const std::string key = read_sysfs_line(base + "shared_cpu_list");
        const std::string sz_s = read_sysfs_line(base + "size");
        if (key.empty()) continue;
        Domain& d = domains[key];
        d.l3_bytes = std::max(d.l3_bytes, parse_cache_size_bytes(sz_s));
        d.min_cpu = std::min(d.min_cpu, c);
        d.cpus.push_back(c);
    }
    if (domains.size() >= 2) {
        std::vector<Domain> list;
        list.reserve(domains.size());
        for (auto& kv : domains) list.push_back(std::move(kv.second));
        std::sort(list.begin(), list.end(), [](const Domain& a, const Domain& b) {
            if (a.l3_bytes != b.l3_bytes) return a.l3_bytes > b.l3_bytes;
            return a.min_cpu < b.min_cpu;
        });
        ccd0 = order_phys_first(list[0].cpus);
        ccd1 = order_phys_first(list[1].cpus);
        return;
    }
    std::vector<int> ordered = order_phys_first(allowed);
    if (ordered.empty()) {
        const int hw = std::max(2, (int) std::thread::hardware_concurrency());
        for (int c = 0; c < hw; ++c) ordered.push_back(c);
    }
    const size_t half = ordered.size() / 2;
    ccd0.assign(ordered.begin(), ordered.begin() + (ptrdiff_t) std::max<size_t>(1, half));
    ccd1.assign(ordered.begin() + (ptrdiff_t) std::max<size_t>(1, half), ordered.end());
    if (ccd1.empty()) ccd1 = ccd0;
}
#else
void detect_ccd_cpus(std::vector<int>& ccd0, std::vector<int>& ccd1) {
    ccd0.clear();
    ccd1.clear();
    const int hw = std::max(2, (int) std::thread::hardware_concurrency());
    const int half = hw / 2;
    for (int c = 0; c < half; ++c) ccd0.push_back(c);
    for (int c = half; c < hw; ++c) ccd1.push_back(c);
}
#endif

// nt - 1 spinning workers and the caller; run(n, fn) calls fn(0..n-1) (claimed in turn) and returns once every
// worker is done with the batch.
class Pool {
public:
    Pool(int nt, const std::vector<int>& cpus, bool pin) : nt_(nt) {
        if (pin && !cpus.empty()) pin_to(cpus[0]);
        for (int t = 1; t < nt; ++t) {
            const int cpu = (pin && !cpus.empty()) ? cpus[(size_t) t % cpus.size()] : -1;
            th_.emplace_back([this, cpu] {
                if (cpu >= 0) pin_to(cpu);
                uint64_t seen = 0;
                for (;;) {
                    uint64_t g;
                    while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                    }
                    seen = g;
                    if (quit_.load(std::memory_order_relaxed)) return;
                    work();
                    finished_.fetch_add(1, std::memory_order_acq_rel);
                }
            });
        }
    }
    ~Pool() {
        quit_.store(true, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        for (auto& t : th_) t.join();
    }
    int threads() const { return nt_; }
    void run(int n, const std::function<void(int)>& fn) {
        fn_.store(&fn, std::memory_order_relaxed);
        total_ = n;
        next_.store(0, std::memory_order_relaxed);
        finished_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        work();
        while (finished_.load(std::memory_order_acquire) < nt_ - 1) {
        }
    }

private:
    void work() {
        const auto* fn = fn_.load(std::memory_order_relaxed);
        for (;;) {
            const int j = next_.fetch_add(1, std::memory_order_acq_rel);
            if (j >= total_) return;
            (*fn)(j);
        }
    }
    int nt_;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> next_{0}, finished_{0};
    std::atomic<bool> quit_{false};
    std::atomic<const std::function<void(int)>*> fn_{nullptr};
    int total_ = 0;
};

// Persistent coordinator thread owning CCD1's Pool so --dual-ccd spawns zero threads inside timed loops.
class DualCoordinator {
public:
    DualCoordinator(int nt1, const std::vector<int>& ccd1_cpus, bool pin) {
        th_ = std::thread([this, nt1, ccd1_cpus, pin] {
            Pool pool1(nt1, ccd1_cpus, pin);
            ready_.store(true, std::memory_order_release);
            uint64_t seen = 0;
            for (;;) {
                uint64_t g;
                while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                }
                seen = g;
                if (quit_.load(std::memory_order_relaxed)) return;
                const auto* fn = fn_.load(std::memory_order_relaxed);
                (*fn)(pool1);
                done_.store(seen, std::memory_order_release);
            }
        });
        while (!ready_.load(std::memory_order_acquire)) {
        }
    }
    ~DualCoordinator() {
        quit_.store(true, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        th_.join();
    }
    void run(const std::function<void()>& fn0, const std::function<void(Pool&)>& fn1, bool run1) {
        if (!run1) {
            fn0();
            return;
        }
        fn_.store(&fn1, std::memory_order_relaxed);
        const uint64_t g = gen_.fetch_add(1, std::memory_order_release) + 1;
        fn0();
        while (done_.load(std::memory_order_acquire) < g) {
        }
    }

private:
    std::thread th_;
    std::atomic<bool> ready_{false}, quit_{false};
    std::atomic<uint64_t> gen_{0}, done_{0};
    std::atomic<const std::function<void(Pool&)>*> fn_{nullptr};
};

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}
std::vector<uint16_t> scales(int n) {   // FP16 magnitudes in [0.5, 1), random sign
    std::vector<uint16_t> v((size_t) n);
    for (auto& s : v) s = (uint16_t) (0x3800 | (rnd() & 0x3ff) | ((rnd() & 1u) << 15));
    return v;
}

struct Expert {
    std::vector<uint32_t> tr[3];   // gate, up, down
    std::vector<uint16_t> suh[3], svh[3];
    kc::Exl3Part part(int r, int k2, const Geom& g) const {
        kc::Exl3Part p;
        p.trellis = tr[r].data();
        p.suh = suh[r].data();
        p.svh = svh[r].data();
        p.k = r < 2 ? g.E : g.FF;
        p.n = r < 2 ? g.FF : g.E;
        p.k2 = k2;
        return p;
    }
};

// An expert-token's scratch rows for band or rows mode.
struct Rows {
    std::vector<float> x[2], acc[2], xsb[2], acc_q[2], xd, xds, accd_q, dn;
    float xs[2] = {0, 0};
    void init(const Geom& g) {
        const int E = g.E, FF = g.FF, GB = g.gb(), GQ = g.gq(), DQ = g.dq(), EB = E / 128;
        for (int r = 0; r < 2; ++r) {
            x[r].assign((size_t) E, 0.0f);
            acc[r].assign((size_t) GB * 2 * 128, 0.0f);
            xsb[r].assign((size_t) EB, 0.0f);
            acc_q[r].assign((size_t) GQ * FF, 0.0f);
        }
        xd.assign((size_t) FF, 0.0f);
        xds.assign((size_t) GB, 0.0f);
        accd_q.assign((size_t) DQ * E, 0.0f);
        dn.assign((size_t) E, 0.0f);
    }
};

// "3,3.5,4" -> the bitrates as k2 = 2 K (6, 7, 8); -1 for an entry that is no K or K + 0.5
std::vector<int> k2_list(const char* s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        const bool half = t.size() == 3 && t[1] == '.' && t[2] == '5';
        const bool whole = t.size() == 1;
        v.push_back((half || whole) && t[0] >= '1' && t[0] <= '8' ? 2 * (t[0] - '0') + (half ? 1 : 0) : -1);
    }
    return v;
}

const char* tier_name(int t) {
    return t == 4 ? "avx2w16" : t == 3 ? "avx512vnni" : t == 2 ? "avx512" : t == 1 ? "avx2" : "scalar";
}

void run_band_batch(Pool& pool, const std::vector<Expert>& xs, std::vector<Rows>& rows,
                    const std::vector<float>& xin, const Geom& g, int k2, int tier, int e0, int ne_batch, int n,
                    std::atomic<bool>& runs) {
    const int E = g.E, GB = g.gb(), DB = g.db(), FF = g.FF, KH = g.kh();
    auto R = [&](int e, int i) -> Rows& { return rows[(size_t) (e * n + i)]; };
    pool.run(ne_batch * 2 * n, [&](int j) {
        const int e = j / (2 * n), r = j / n % 2, i = j % n;
        R(e, i).xs[r] = kc::exl3_cpu_prepare(xs[(size_t) (e0 + e)].part(r, k2, g),
                                              xin.data() + (size_t) i * E, R(e, i).x[r].data());
    });
    pool.run(ne_batch * 2 * GB * 2, [&](int j) {
        const int h = j & 1, b = (j >> 1) % GB, r = (j >> 1) / GB % 2, e = (j >> 1) / GB / 2;
        const float* xp[64];
        float* ap[64];
        for (int i = 0; i < n; ++i) {
            xp[i] = R(e, i).x[r].data();
            ap[i] = R(e, i).acc[r].data() + ((size_t) b * 2 + h) * 128;
        }
        if (!kc::exl3_cpu_band_acc_on(tier, xs[(size_t) (e0 + e)].part(r, k2, g), xp, n, b * 128,
                                      h * KH, (h + 1) * KH, ap))
            runs.store(false, std::memory_order_relaxed);
    });
    pool.run(ne_batch * n * GB, [&](int j) {
        const int e = j / (n * GB), i = j / GB % n, b = j % GB;
        const Expert& ex = xs[(size_t) (e0 + e)];
        float y[2][128], a[128], hb[128];
        for (int r = 0; r < 2; ++r) {
            const float* a0 = R(e, i).acc[r].data() + ((size_t) b * 2) * 128;
            for (int c = 0; c < 128; ++c) a[c] = a0[c] + a0[128 + c];
            kc::exl3_cpu_band_out(ex.part(r, k2, g), a, R(e, i).xs[r], b * 128, y[r]);
        }
        for (int c = 0; c < 128; ++c) hb[c] = y[0][c] / (1.0f + std::exp(-y[0][c])) * y[1][c];
        R(e, i).xds[(size_t) b] = kc::exl3_cpu_prepare_block(ex.suh[2].data() + b * 128, hb,
                                                             R(e, i).xd.data() + (size_t) b * 128);
    });
    pool.run(ne_batch * DB, [&](int j) {
        const int e = j / DB, b = j % DB;
        const kc::Exl3Part pd = xs[(size_t) (e0 + e)].part(2, k2, g);
        const float* xp[64];
        float a[64][128];
        float* ap[64];
        for (int i = 0; i < n; ++i) xp[i] = R(e, i).xd.data(), ap[i] = a[i];
        if (!kc::exl3_cpu_band_acc_on(tier, pd, xp, n, b * 128, 0, FF / 16, ap))
            runs.store(false, std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int q = 0; q < GB; ++q) s += R(e, i).xds[(size_t) q];
            kc::exl3_cpu_band_out(pd, a[i], s, b * 128, R(e, i).dn.data() + (size_t) b * 128);
        }
    });
}

void run_rows_batch(Pool& pool, const std::vector<Expert>& xs, std::vector<Rows>& rows,
                    const std::vector<float>& xin, const Geom& g, int k2, int tier, int e0, int ne_batch, int n,
                    bool split_cols, std::atomic<bool>& runs) {
    if (ne_batch <= 0) return;
    const int E = g.E, FF = g.FF, GB = g.gb(), DB = g.db(), GQ = g.gq(), DQ = g.dq();
    const int EB = E / 128, FB = FF / 128;
    const int R0 = split_cols ? exl3_split_runs(ne_batch * 2 * GQ, pool.threads(), GB) : 1;
    const int R2 = split_cols ? exl3_split_runs(ne_batch * DQ, pool.threads(), DB) : 1;
    const int CG = 128 * (GB / R0);
    const int CD = 128 * (DB / R2);
    auto R = [&](int e, int i) -> Rows& { return rows[(size_t) (e * n + i)]; };

    // Step 0: gate / up sums over 256-input pieces (optionally cut into R0 column runs).
    pool.run(ne_batch * 2 * GQ * R0, [&](int j) {
        const int u = j % R0;
        int t = j / R0;
        const int q = t % GQ;
        t /= GQ;
        const int r = t % 2;
        const int e = t / 2;
        const kc::Exl3Part p = xs[(size_t) (e0 + e)].part(r, k2, g);
        kc::Exl3Part pq = p;
        pq.trellis = p.trellis + (size_t) q * 16 * (size_t) (FF / 16) * (size_t) (4 * k2);
        pq.k = 256;
        alignas(64) float xl[kc::kExl3CpuMaxN][256];
        const float* xp[kc::kExl3CpuMaxN];
        float* ap[kc::kExl3CpuMaxN];
        for (int i0 = 0; i0 < n; i0 += kc::kExl3CpuMaxN) {
            const int cnt = std::min(kc::kExl3CpuMaxN, n - i0);
            for (int i = 0; i < cnt; ++i) {
                const float* xt = xin.data() + (size_t) (i0 + i) * E;
                for (int b = 0; b < 2; ++b) {
                    const int blk = 2 * q + b;
                    const float s = kc::exl3_cpu_prepare_block(p.suh + blk * 128, xt + blk * 128, xl[i] + b * 128);
                    if (u == 0) R(e, i0 + i).xsb[r][(size_t) blk] = s;
                }
                xp[i] = xl[i];
                ap[i] = R(e, i0 + i).acc_q[r].data() + (size_t) q * FF;
            }
            if (!kc::exl3_cpu_rows_acc_cols_on(tier, pq, xp, cnt, 0, 16, CG * u, CG * (u + 1), ap))
                runs.store(false, std::memory_order_relaxed);
        }
    });

    // Step 1: reduce gate/up pieces -> band_out -> SwiGLU -> prepare down input block.
    pool.run(ne_batch * GB, [&](int j) {
        const int e = j / GB, b = j % GB;
        const Expert& ex = xs[(size_t) (e0 + e)];
        const kc::Exl3Part pg = ex.part(0, k2, g), pu = ex.part(1, k2, g), pd = ex.part(2, k2, g);
        for (int i = 0; i < n; ++i) {
            float y[2][128], a[128], hb[128];
            for (int r = 0; r < 2; ++r) {
                kc::exl3_cpu_reduce_sum(R(e, i).acc_q[r].data() + (size_t) b * 128, (size_t) FF, GQ, a);
                double xs_sum = 0.0;
                for (int k = 0; k < EB; ++k) xs_sum += R(e, i).xsb[r][(size_t) k];
                kc::exl3_cpu_band_out(r == 0 ? pg : pu, a, (float) xs_sum, b * 128, y[r]);
            }
            for (int c = 0; c < 128; ++c) hb[c] = y[0][c] / (1.0f + std::exp(-y[0][c])) * y[1][c];
            R(e, i).xds[(size_t) b] = kc::exl3_cpu_prepare_block(pd.suh + b * 128, hb,
                                                                 R(e, i).xd.data() + (size_t) b * 128);
        }
    });

    // Step 2: down sums over 128-input pieces (optionally cut into R2 column runs).
    pool.run(ne_batch * DQ * R2, [&](int j) {
        const int u = j % R2;
        int t = j / R2;
        const int q = t % DQ;
        const int e = t / DQ;
        const kc::Exl3Part pd = xs[(size_t) (e0 + e)].part(2, k2, g);
        const float* xp[64];
        float* ap[64];
        for (int i = 0; i < n; ++i) {
            xp[i] = R(e, i).xd.data();
            ap[i] = R(e, i).accd_q.data() + (size_t) q * E;
        }
        if (!kc::exl3_cpu_rows_acc_cols_on(tier, pd, xp, n, q * 8, (q + 1) * 8, CD * u, CD * (u + 1), ap))
            runs.store(false, std::memory_order_relaxed);
    });

    // Step 3: reduce down pieces -> band_out.
    pool.run(ne_batch * DB, [&](int j) {
        const int e = j / DB, b = j % DB;
        const kc::Exl3Part pd = xs[(size_t) (e0 + e)].part(2, k2, g);
        for (int i = 0; i < n; ++i) {
            float a[128];
            kc::exl3_cpu_reduce_sum(R(e, i).accd_q.data() + (size_t) b * 128, (size_t) E, DQ, a);
            double xs_sum = 0.0;
            for (int k = 0; k < FB; ++k) xs_sum += R(e, i).xds[(size_t) k];
            kc::exl3_cpu_band_out(pd, a, (float) xs_sum, b * 128, R(e, i).dn.data() + (size_t) b * 128);
        }
    });
}

void print_usage() {
    std::fprintf(stderr,
                 "usage: exl3_cpu_bench [--geom glm53|ds41] [--E N] [--FF N] [--rows] [--split-cols]\n"
                 "                      [--dual-ccd] [--ccd0 list] [--ccd1 list]\n"
                 "                      [--K 3,4] [--threads 1,6,12,24] [--tokens 1,2,4,8] [--tiers 0,1,2,3]\n"
                 "                      [--mb 640] [--per-call 4] [--pin] [--hot-only | --cold-only]\n");
}

}  // namespace

int main(int argc, char** argv) {
    Geom g;
    std::vector<int> K2s = {6, 8}, threads = {1, 6, 12, 24}, tokens = {1, 2, 4, 8}, tiers = {0, 1, 2, 3};
    std::vector<int> per_calls = {4};
    std::vector<int> ccd0_override, ccd1_override;
    double mb = 640.0;
    bool pin = false, hot = true, cold = true, rows_mode = false, split_cols = false, dual_ccd = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (a == "--geom" && v) {
            const std::string gm = v;
            if (gm == "glm53") g.E = 4096, g.FF = 2048;
            else if (gm == "ds41") g.E = 5120, g.FF = 2304;
            else {
                std::fprintf(stderr, "ERROR: --geom must be glm53 or ds41 (got '%s')\n", v);
                return 2;
            }
            ++i;
        } else if (a == "--E" && v) g.E = std::atoi(v), ++i;
        else if (a == "--FF" && v) g.FF = std::atoi(v), ++i;
        else if (a == "--rows") rows_mode = true;
        else if (a == "--split-cols") split_cols = true;
        else if (a == "--dual-ccd") dual_ccd = true;
        else if (a == "--ccd0" && v) ccd0_override = int_list(v), ++i;
        else if (a == "--ccd1" && v) ccd1_override = int_list(v), ++i;
        else if (a == "--K" && v) K2s = k2_list(v), ++i;
        else if (a == "--threads" && v) threads = int_list(v), ++i;
        else if (a == "--tokens" && v) tokens = int_list(v), ++i;
        else if (a == "--tiers" && v) tiers = int_list(v), ++i;
        else if (a == "--mb" && v) mb = std::atof(v), ++i;
        else if (a == "--per-call" && v) per_calls = int_list(v), ++i;
        else if (a == "--pin") pin = true;
        else if (a == "--hot-only") cold = false;
        else if (a == "--cold-only") hot = false;
        else {
            print_usage();
            return 2;
        }
    }
    if (g.E < 256 || (g.E % 256) != 0 || g.FF < 128 || (g.FF % 128) != 0) {
        std::fprintf(stderr, "ERROR: E must be >=256 and a multiple of 256; FF must be >=128 and a multiple of 128 "
                             "(got %dx%d)\n", g.E, g.FF);
        return 2;
    }
    for (int k2 : K2s)
        if (!kc::exl3_cpu_k2_ok(k2)) {
            std::fprintf(stderr, "ERROR: K must be 1..8, 1.5, 2.5 or 3.5\n");
            return 2;
        }
    if (per_calls.empty()) {
        std::fprintf(stderr, "ERROR: --per-call must not be empty\n");
        return 2;
    }
    for (int per : per_calls)
        if (per < 1 || per > 8) {
            std::fprintf(stderr, "ERROR: --per-call values must be 1..8 (got %d)\n", per);
            return 2;
        }
    if (threads.empty() || tokens.empty() || tiers.empty()) {
        std::fprintf(stderr, "ERROR: --threads, --tokens, and --tiers must not be empty\n");
        return 2;
    }
    for (int T : threads)
        if (T < 1) {
            std::fprintf(stderr, "ERROR: --threads values must be >=1 (got %d)\n", T);
            return 2;
        }
    for (int n : tokens)
        if (n < 1 || n > 64) {
            std::fprintf(stderr, "ERROR: tokens must be 1..64\n");
            return 2;
        }

    const int E = g.E, FF = g.FF;
    const bool use_split = rows_mode && split_cols;
    std::vector<int> ccd0_cpus, ccd1_cpus, default_cpus;
    if (dual_ccd) {
        detect_ccd_cpus(ccd0_cpus, ccd1_cpus);
        if (!ccd0_override.empty()) ccd0_cpus = ccd0_override;
        if (!ccd1_override.empty()) ccd1_cpus = ccd1_override;
        if (ccd0_cpus.empty() || ccd1_cpus.empty()) {
            std::fprintf(stderr, "ERROR: --dual-ccd requires non-empty CCD0 and CCD1 CPU lists\n");
            return 2;
        }
    } else if (pin) {
        const int max_t = *std::max_element(threads.begin(), threads.end());
        default_cpus.reserve((size_t) max_t);
        for (int c = 0; c < max_t; ++c) default_cpus.push_back(c);
    }

    std::printf("exl3_cpu_bench: this CPU's lane runs the %s tier; %u hardware threads; geom=%dx%d (%.2fM w/exp); "
                "mode=%s%s%s\n",
                tier_name(kc::exl3_cpu_tier()), std::thread::hardware_concurrency(), E, FF,
                g.weights_per_exp() / 1e6, rows_mode ? "rows" : "band",
                use_split ? "+split" : "", dual_ccd ? "+dual-ccd" : "");
    if (dual_ccd)
        std::printf("exl3_cpu_bench: ccd0=[%s] ccd1=[%s]\n",
                    format_cpu_list(ccd0_cpus).c_str(), format_cpu_list(ccd1_cpus).c_str());

    std::vector<float> xin((size_t) 64 * E);
    for (auto& v : xin) v = (float) ((int) (rnd() % 2001) - 1000) / 400.0f;

    const int max_per = *std::max_element(per_calls.begin(), per_calls.end());
    const int maxn = *std::max_element(tokens.begin(), tokens.end());
    const bool show_per = per_calls.size() > 1 || dual_ccd;

    for (int k2 : K2s) {
        const double K = k2 / 2.0, expert_mb = g.weights_per_exp() * K / 8.0 / 1e6;
        // ---- HOT: band 0 (or one 256-input full-width piece in --rows mode) of a gate matrix, one thread
        if (hot) {
            Expert ex;
            ex.tr[0].resize((size_t) (E / 16) * (FF / 16) * 4 * k2);
            for (auto& w : ex.tr[0]) w = rnd();
            ex.suh[0] = scales(E);
            ex.svh[0] = scales(FF);
            const kc::Exl3Part p = ex.part(0, k2, g);
            kc::Exl3Part pq = p;
            if (rows_mode) pq.k = 256;
            const int acc_w = rows_mode ? FF : 128;
            std::vector<std::vector<float>> xh(64, std::vector<float>((size_t) E));
            std::vector<std::vector<float>> acc(64, std::vector<float>((size_t) acc_w));
            for (int i = 0; i < 64; ++i) kc::exl3_cpu_prepare(p, xin.data() + (size_t) i * E, xh[(size_t) i].data());
            for (int tier : tiers)
                for (int n : tokens) {
                    std::vector<const float*> xp((size_t) n);
                    std::vector<float*> ap((size_t) n);
                    for (int i = 0; i < n; ++i)
                        xp[(size_t) i] = xh[(size_t) i].data(), ap[(size_t) i] = acc[(size_t) i].data();
                    const bool ok = rows_mode
                                        ? kc::exl3_cpu_rows_acc_cols_on(tier, pq, xp.data(), n, 0, 16, 0, FF, ap.data())
                                        : kc::exl3_cpu_band_acc_on(tier, p, xp.data(), n, 0, 0, E / 16, ap.data());
                    if (!ok) break;
                    const int reps = tier == 0 ? 6 : 200;
                    double best = 1e30;
                    for (int round = 0; round < 3; ++round) {
                        const auto t0 = clk::now();
                        for (int r = 0; r < reps; ++r) {
                            if (rows_mode)
                                (void) kc::exl3_cpu_rows_acc_cols_on(tier, pq, xp.data(), n, 0, 16, 0, FF, ap.data());
                            else
                                (void) kc::exl3_cpu_band_acc_on(tier, p, xp.data(), n, 0, 0, E / 16, ap.data());
                        }
                        best = std::min(best, secs(t0, clk::now()) / reps);
                    }
                    const double w = rows_mode ? 256.0 * (double) FF : 128.0 * (double) E;
                    std::printf("HOT  K%g %-10s %2d token%s 1 thread: %8.1f M weights/s (%7.1f M weight-tokens/s), "
                                "%.3f ms an expert-token\n",
                                K, rows_mode ? (std::string("rows-") + tier_name(tier)).c_str() : tier_name(tier), n,
                                n > 1 ? "s" : " ", w / best / 1e6, w * n / best / 1e6,
                                best / n * (g.weights_per_exp() / w) * 1e3);
                    std::fflush(stdout);
                }
        }
        // ---- COLD: experts from DRAM, --per-call a call, on T threads
        if (cold) {
            const int ne = std::max(8, (int) (mb / expert_mb) / 8 * 8);
            std::vector<Expert> xs((size_t) ne);
            for (auto& ex : xs)
                for (int r = 0; r < 3; ++r) {
                    const int kin = r < 2 ? E : FF, nout = r < 2 ? FF : E;
                    ex.tr[r].resize((size_t) (kin / 16) * (nout / 16) * 4 * k2);
                    for (auto& w : ex.tr[r]) w = rnd();
                    ex.suh[r] = scales(kin);
                    ex.svh[r] = scales(nout);
                }
            std::vector<Rows> rows0((size_t) max_per * maxn);
            for (auto& r : rows0) r.init(g);
            std::vector<Rows> rows1;
            if (dual_ccd) {
                rows1.resize((size_t) max_per * maxn);
                for (auto& r : rows1) r.init(g);
            }
            for (int per : per_calls) {
                std::printf("COLD K%g: %d experts of %.2f MB (%.0f MB), %d a call\n", K, ne, expert_mb, ne * expert_mb,
                            per);
                for (int T : threads) {
                    if (dual_ccd && T < 2) {
                        std::printf("COLD K%g --dual-ccd skipped for T=%d (requires T >= 2)\n", K, T);
                        continue;
                    }
                    const int T0 = dual_ccd ? (T / 2) : T;
                    const int T1 = dual_ccd ? (T - T0) : 0;
                    const std::vector<int>& cpus0 = dual_ccd ? ccd0_cpus : default_cpus;
                    Pool pool0(T0, cpus0, dual_ccd ? true : pin);
                    std::unique_ptr<DualCoordinator> coord;
                    if (dual_ccd) coord.reset(new DualCoordinator(T1, ccd1_cpus, true));
                    const int per0 = dual_ccd ? ((per + 1) / 2) : per;
                    const int per1 = dual_ccd ? (per - per0) : 0;
                    for (int tier : tiers) {
                        std::atomic<bool> runs{true};
                        for (int n : tokens) {
                            const auto call = [&](int e0) {
                                if (!dual_ccd) {
                                    if (rows_mode)
                                        run_rows_batch(pool0, xs, rows0, xin, g, k2, tier, e0, per, n, use_split, runs);
                                    else
                                        run_band_batch(pool0, xs, rows0, xin, g, k2, tier, e0, per, n, runs);
                                    return;
                                }
                                auto fn0 = [&] {
                                    if (rows_mode)
                                        run_rows_batch(pool0, xs, rows0, xin, g, k2, tier, e0, per0, n, use_split,
                                                       runs);
                                    else
                                        run_band_batch(pool0, xs, rows0, xin, g, k2, tier, e0, per0, n, runs);
                                };
                                auto fn1 = [&](Pool& p1) {
                                    if (rows_mode)
                                        run_rows_batch(p1, xs, rows1, xin, g, k2, tier, e0 + per0, per1, n, use_split,
                                                       runs);
                                    else
                                        run_band_batch(p1, xs, rows1, xin, g, k2, tier, e0 + per0, per1, n, runs);
                                };
                                coord->run(fn0, fn1, per1 > 0);
                            };
                            call(0);   // tier check and warm-up
                            if (!runs.load(std::memory_order_relaxed)) break;
                            if (tier == 0 && n > 1) continue;
                            double best = 1e30;
                            const int passes = tier == 0 ? 1 : 3;
                            const int limit = tier == 0 ? std::min(ne, 16) : ne;
                            if (limit < per) {
                                std::printf("COLD K%g skipped for per=%d (only %d experts)\n", K, per, limit);
                                break;
                            }
                            for (int pass = 0; pass < passes; ++pass) {
                                const auto t0 = clk::now();
                                for (int e0 = 0; e0 + per <= limit; e0 += per) call(e0);
                                best = std::min(best, secs(t0, clk::now()));
                            }
                            const int done = limit / per * per;
                            std::string tlabel = tier_name(tier);
                            if (rows_mode && dual_ccd) tlabel = std::string("rows-dual-") + tier_name(tier);
                            else if (rows_mode) tlabel = std::string("rows-") + tier_name(tier);
                            else if (dual_ccd) tlabel = std::string("dual-") + tier_name(tier);
                            char tbuf[32];
                            if (dual_ccd) std::snprintf(tbuf, sizeof tbuf, "T%2d(%d+%d)", T, T0, T1);
                            else std::snprintf(tbuf, sizeof tbuf, "T%2d", T);
                            char pbuf[24] = "";
                            if (show_per) std::snprintf(pbuf, sizeof pbuf, " per%d", per);
                            std::printf("COLD K%g %-20s %s%s %d token%s: %7.1f experts/s, %.3f ms an expert (%.3f an "
                                        "expert-token), trellis %.1f GB/s\n",
                                        K, tlabel.c_str(), tbuf, pbuf, n, n > 1 ? "s" : " ", done / best,
                                        best / done * 1e3, best / done / n * 1e3, done * expert_mb / 1e3 / best);
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }
    }
    return 0;
}
