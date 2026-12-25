// tests/exl3_cpu_vbmi2_test.cpp - MAYA_EXL3_NO_VBMI2 follow-up test (#1422):
// verifies the AVX-512 VNNI + VBMI2 K2=8 (4 bpw) kernel against the generic AVX-512 VNNI path and against the
// scalar tier for N = 1..8 activations across whole-row and partial column-run ranges (bit-for-bit, no GPU).
//
//   exl3_cpu_vbmi2_test [--env]
//
// Exits 77 (ctest skipped) when the CPU lacks AVX-512 VBMI2 or exl3_cpu_tier() != 3.
// --env: run with MAYA_EXL3_NO_VBMI2=1 and assert the VBMI2 kernel starts off.
#include "maya/kernels/cpu/exl3_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace kc = maya::kernels::cpu;

namespace {

constexpr int kK = 512, kN = 384, kNB = kN / 128, kMaxN = kc::kExl3CpuMaxN;

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 32);
}

const char* tier_name(int t) { return t == 3 ? "avx512vnni" : t == 2 ? "avx512" : t == 1 ? "avx2" : "scalar"; }

constexpr uint32_t kPoison = 0x7fc0dead;
void poison(std::vector<float>& v) {
    for (float& f : v) std::memcpy(&f, &kPoison, 4);
}
size_t differ(const float* a, const float* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0;
    return d;
}

struct Counts {
    size_t rows = 0, cols_full = 0, cols_split = 0, scalar = 0, compared = 0;
    size_t all() const { return rows + cols_full + cols_split + scalar; }
};

void run_set(int k2, const std::vector<std::vector<float>>& xs, bool exact, Counts& c) {
    std::vector<uint32_t> tr((size_t) (kK / 16) * (kN / 16) * 4 * k2);
    for (uint32_t& w : tr) w = rnd();
    std::vector<uint16_t> suh(kK, 0x3c00), svh(kN, 0x3c00);
    kc::Exl3Part m;
    m.trellis = tr.data();
    m.suh = suh.data();
    m.svh = svh.data();
    m.k = kK;
    m.n = kN;
    m.k2 = k2;

    const float* xp[kMaxN];
    for (int i = 0; i < kMaxN; ++i) xp[i] = xs[(size_t) i].data();

    const int ranges[2][2] = {{0, kK / 16}, {3, kK / 16 - 1}};
    std::vector<float> ref((size_t) kMaxN * kN), out_vnni((size_t) kMaxN * kN), out_vbmi2((size_t) kMaxN * kN);
    std::vector<float> out_cols((size_t) kMaxN * kN), out_split((size_t) kMaxN * kN);
    float *rp[kMaxN], *vp[kMaxN], *bp[kMaxN], *cp[kMaxN], *sp[kMaxN];
    for (int i = 0; i < kMaxN; ++i) {
        rp[i] = ref.data() + (size_t) i * kN;
        vp[i] = out_vnni.data() + (size_t) i * kN;
        bp[i] = out_vbmi2.data() + (size_t) i * kN;
        cp[i] = out_cols.data() + (size_t) i * kN;
        sp[i] = out_split.data() + (size_t) i * kN;
    }

    for (const auto& rg : ranges) {
        const int ks0 = rg[0], ks1 = rg[1];
        if (exact) {
            poison(ref);
            for (int b = 0; b < kNB; ++b) {
                float* sbp[kMaxN];
                for (int i = 0; i < kMaxN; ++i) sbp[i] = rp[i] + b * 128;
                if (!kc::exl3_cpu_band_acc_on(0, m, xp, kMaxN, b * 128, ks0, ks1, sbp)) std::abort();
            }
        }
        for (int n = 1; n <= kMaxN; ++n) {
            const size_t len = (size_t) n * kN;

            // Whole rows via exl3_cpu_rows_acc / exl3_cpu_rows_acc_n: generic VNNI vs VBMI2
            kc::exl3_cpu_set_vbmi2_k8(false);
            poison(out_vnni);
            if (n == 1) kc::exl3_cpu_rows_acc(m, xp[0], ks0, ks1, vp[0]);
            else kc::exl3_cpu_rows_acc_n(m, xp, n, ks0, ks1, vp);

            kc::exl3_cpu_set_vbmi2_k8(true);
            poison(out_vbmi2);
            if (n == 1) kc::exl3_cpu_rows_acc(m, xp[0], ks0, ks1, bp[0]);
            else kc::exl3_cpu_rows_acc_n(m, xp, n, ks0, ks1, bp);

            // Column runs via exl3_cpu_rows_acc_cols_n: full span & asymmetric 2-split ([0,128) + [128,384))
            poison(out_cols);
            kc::exl3_cpu_rows_acc_cols_n(m, xp, n, ks0, ks1, 0, kN, cp);

            poison(out_split);
            kc::exl3_cpu_rows_acc_cols_n(m, xp, n, ks0, ks1, 0, 128, sp);
            kc::exl3_cpu_rows_acc_cols_n(m, xp, n, ks0, ks1, 128, kN, sp);

            for (int i = 0; i < n; ++i) {
                c.rows += differ(vp[i], bp[i], kN);
                c.cols_full += differ(bp[i], cp[i], kN);
                c.cols_split += differ(bp[i], sp[i], kN);
                if (exact) {
                    c.scalar += differ(vp[i], rp[i], kN) + differ(bp[i], rp[i], kN);
                }
            }
            c.compared += len;
        }
    }
    kc::exl3_cpu_set_vbmi2_k8(true);
}

bool run_int8_set(int k2) {
    std::vector<uint32_t> tr((size_t) (kK / 16) * (kN / 16) * 4 * k2);
    for (uint32_t& w : tr) w = rnd();
    std::vector<uint16_t> suh(kK, 0x3c00), svh(kN, 0x3c00);
    kc::Exl3Part m;
    m.trellis = tr.data();
    m.suh = suh.data();
    m.svh = svh.data();
    m.k = kK;
    m.n = kN;
    m.k2 = k2;

    // 1. Exact integer vectors (max |x| == 127 per 256-input chunk -> scale=1.0, bias=0.0, exact bit-parity vs scalar).
    std::vector<std::vector<float>> xi(kMaxN, std::vector<float>(kK));
    for (int i = 0; i < kMaxN; ++i) {
        for (int j = 0; j < kK; ++j) xi[i][j] = (float) (1 + (int) (rnd() % 8)) * ((rnd() & 1u) ? -1.0f : 1.0f);
        // Pin max |v| = 127 inside each 16-slice (256-element) chunk & inside [48..304), [304..496), [0..128).
        xi[i][5] = (i & 1) ? -127.0f : 127.0f;
        xi[i][256 + 7] = (i & 1) ? 127.0f : -127.0f;
        xi[i][48 + 3] = 127.0f;
        xi[i][304 + 9] = -127.0f;
    }
    // 2. Random F32 vectors (exercises scale + affine bias correction).
    std::vector<std::vector<float>> xf(kMaxN, std::vector<float>(kK));
    for (auto& x : xf)
        for (float& v : x) v = (float) ((int) (rnd() % 40001) - 20000) / 9973.0f;
    // 3. Outlier vector (>1/16 nonzero entries round to 0 -> must trigger exact F32 fallback).
    std::vector<std::vector<float>> xo(kMaxN, std::vector<float>(kK, 0.1f));
    for (int i = 0; i < kMaxN; ++i) {
        xo[i][11] = 100.0f;
        xo[i][256 + 13] = -100.0f;
        xo[i][48 + 11] = 100.0f;
        xo[i][304 + 13] = -100.0f;
    }
    // 4. All-zero vector.
    std::vector<std::vector<float>> xz(kMaxN, std::vector<float>(kK, 0.0f));

    const int ranges[4][2] = {{0, 16}, {0, 8}, {0, kK / 16}, {3, kK / 16 - 1}};
    std::vector<float> ref((size_t) kMaxN * kN), out_i8((size_t) kMaxN * kN), out_sp((size_t) kMaxN * kN);
    std::vector<float> out_f32((size_t) kMaxN * kN);
    float *rp[kMaxN], *ip[kMaxN], *sp[kMaxN], *fp[kMaxN];
    const float *xip[kMaxN], *xfp[kMaxN], *xop[kMaxN], *xzp[kMaxN];
    for (int i = 0; i < kMaxN; ++i) {
        rp[i] = ref.data() + (size_t) i * kN;
        ip[i] = out_i8.data() + (size_t) i * kN;
        sp[i] = out_sp.data() + (size_t) i * kN;
        fp[i] = out_f32.data() + (size_t) i * kN;
        xip[i] = xi[i].data();
        xfp[i] = xf[i].data();
        xop[i] = xo[i].data();
        xzp[i] = xz[i].data();
    }

    size_t int_diff = 0, split_diff = 0, wide_diff = 0, zero_bad = 0;
    double max_rel = 0.0;
    kc::exl3_cpu_set_vbmi2_k8(true);

    for (const auto& rg : ranges) {
        const int ks0 = rg[0], ks1 = rg[1];
        // Scalar exact reference for integer vectors
        poison(ref);
        for (int b = 0; b < kNB; ++b) {
            float* sbp[kMaxN];
            for (int i = 0; i < kMaxN; ++i) sbp[i] = rp[i] + b * 128;
            if (!kc::exl3_cpu_band_acc_on(0, m, xip, kMaxN, b * 128, ks0, ks1, sbp)) std::abort();
        }
        for (int n = 1; n <= kMaxN; ++n) {
            // Exact integer bit-parity
            kc::exl3_cpu_set_int8(true);
            poison(out_i8);
            if (n == 1) kc::exl3_cpu_rows_acc(m, xip[0], ks0, ks1, ip[0]);
            else kc::exl3_cpu_rows_acc_n(m, xip, n, ks0, ks1, ip);
            poison(out_sp);
            kc::exl3_cpu_rows_acc_cols_n(m, xip, n, ks0, ks1, 0, 128, sp);
            kc::exl3_cpu_rows_acc_cols_n(m, xip, n, ks0, ks1, 128, kN, sp);
            for (int i = 0; i < n; ++i) {
                int_diff += differ(rp[i], ip[i], kN);
                split_diff += differ(ip[i], sp[i], kN);
            }

            // Random F32 accuracy (band_out) + split-col bit-exactness
            kc::exl3_cpu_set_int8(false);
            poison(out_f32);
            if (n == 1) kc::exl3_cpu_rows_acc(m, xfp[0], ks0, ks1, fp[0]);
            else kc::exl3_cpu_rows_acc_n(m, xfp, n, ks0, ks1, fp);
            kc::exl3_cpu_set_int8(true);
            poison(out_i8);
            if (n == 1) kc::exl3_cpu_rows_acc(m, xfp[0], ks0, ks1, ip[0]);
            else kc::exl3_cpu_rows_acc_n(m, xfp, n, ks0, ks1, ip);
            poison(out_sp);
            kc::exl3_cpu_rows_acc_cols_n(m, xfp, n, ks0, ks1, 0, 128, sp);
            kc::exl3_cpu_rows_acc_cols_n(m, xfp, n, ks0, ks1, 128, kN, sp);
            for (int i = 0; i < n; ++i) {
                split_diff += differ(ip[i], sp[i], kN);
                double xsum = 0.0;
                for (int k = ks0 * 16; k < ks1 * 16; ++k) xsum += (double) xfp[i][k];
                double num = 0.0, den = 0.0;
                for (int b = 0; b < kNB; ++b) {
                    float yf[128], yi[128];
                    kc::exl3_cpu_band_out(m, fp[i] + b * 128, (float) xsum, b * 128, yf);
                    kc::exl3_cpu_band_out(m, ip[i] + b * 128, (float) xsum, b * 128, yi);
                    for (int c = 0; c < 128; ++c) {
                        const double d = (double) yi[c] - (double) yf[c];
                        num += d * d;
                        den += (double) yf[c] * (double) yf[c];
                    }
                }
                const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
                if (rel > max_rel) max_rel = rel;
            }

            // Wide-row outlier fallback (bit-exact vs F32 VBMI2 chunk-by-chunk across single & multi-chunk)
            kc::exl3_cpu_set_int8(false);
            poison(out_f32);
            if (ks1 - ks0 <= 16) {
                if (n == 1) kc::exl3_cpu_rows_acc(m, xop[0], ks0, ks1, fp[0]);
                else kc::exl3_cpu_rows_acc_n(m, xop, n, ks0, ks1, fp);
            } else {
                std::vector<float> tmp_c((size_t) n * kN);
                float* tp[kMaxN];
                for (int i = 0; i < n; ++i) {
                    tp[i] = tmp_c.data() + (size_t) i * kN;
                    std::memset(fp[i], 0, (size_t) kN * sizeof(float));
                }
                for (int kc0 = ks0; kc0 < ks1; kc0 += 16) {
                    const int kc1 = std::min(ks1, kc0 + 16);
                    if (n == 1) kc::exl3_cpu_rows_acc(m, xop[0], kc0, kc1, tp[0]);
                    else kc::exl3_cpu_rows_acc_n(m, xop, n, kc0, kc1, tp);
                    if (kc0 == ks0) {
                        for (int i = 0; i < n; ++i) std::memcpy(fp[i], tp[i], (size_t) kN * sizeof(float));
                    } else {
                        for (int i = 0; i < n; ++i)
                            for (int c = 0; c < kN; ++c) fp[i][c] += tp[i][c];
                    }
                }
            }
            kc::exl3_cpu_set_int8(true);
            poison(out_i8);
            if (n == 1) kc::exl3_cpu_rows_acc(m, xop[0], ks0, ks1, ip[0]);
            else kc::exl3_cpu_rows_acc_n(m, xop, n, ks0, ks1, ip);
            for (int i = 0; i < n; ++i) wide_diff += differ(fp[i], ip[i], kN);

            // All-zero input
            poison(out_i8);
            if (n == 1) kc::exl3_cpu_rows_acc(m, xzp[0], ks0, ks1, ip[0]);
            else kc::exl3_cpu_rows_acc_n(m, xzp, n, ks0, ks1, ip);
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < kN; ++c)
                    if (ip[i][c] != 0.0f || !std::isfinite(ip[i][c])) ++zero_bad;
        }
    }
    kc::exl3_cpu_set_int8(false);
    const bool ok = (int_diff == 0 && split_diff == 0 && wide_diff == 0 && zero_bad == 0 && max_rel < 0.015);
    std::printf("  int8 K2=%d N=1..%d  int_diff %zu split_diff %zu wide_diff %zu zero_bad %zu max_rel %.5f  %s\n",
                k2, kMaxN, int_diff, split_diff, wide_diff, zero_bad, max_rel, ok ? "ok" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool env_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--env") == 0) env_mode = true;
        else {
            std::fprintf(stderr, "usage: exl3_cpu_vbmi2_test [--env]\n");
            return 2;
        }
    }
    const int tier = kc::exl3_cpu_tier();
    const bool has_vbmi2 = kc::exl3_cpu_has_vbmi2();
    std::printf("exl3_cpu_vbmi2_test: tier %d (%s), has_vbmi2=%d\n", tier, tier_name(tier), has_vbmi2 ? 1 : 0);

    int fail = 0;
    const char* ev = std::getenv("MAYA_EXL3_NO_VBMI2");
    const bool at_start = kc::exl3_cpu_vbmi2_k8();
    if (env_mode) {
        if (at_start) {
            std::printf("  MAYA_EXL3_NO_VBMI2=%s: VBMI2 still on at start  FAIL\n", ev ? ev : "(unset)");
            ++fail;
        } else {
            std::printf("  switch at start: off (MAYA_EXL3_NO_VBMI2=%s)  ok\n", ev ? ev : "unset");
        }
    } else if (has_vbmi2 && tier == 3 && ev == nullptr) {
        if (!at_start) {
            std::printf("  MAYA_EXL3_NO_VBMI2 unset on VBMI2 CPU: VBMI2 off at start  FAIL (must default on)\n");
            ++fail;
        } else {
            std::printf("  switch at start: on (MAYA_EXL3_NO_VBMI2=unset)  ok\n");
        }
    }

    if (!has_vbmi2 || tier != 3) {
        std::printf("exl3_cpu_vbmi2_test: SKIPPED - requires tier 3 (avx512vnni) and AVX-512 VBMI2 (tier=%d, vbmi2=%d)\n",
                    tier, has_vbmi2 ? 1 : 0);
        return fail != 0 ? 1 : 77;
    }

    for (int s = 0; s <= 1; ++s) {
        kc::exl3_cpu_set_vbmi2_k8(s == 1);
        if (kc::exl3_cpu_vbmi2_k8() != (s == 1)) {
            std::printf("  exl3_cpu_set_vbmi2_k8(%d) not taken  FAIL\n", s);
            ++fail;
        }
    }

    std::vector<std::vector<float>> xi(kMaxN, std::vector<float>(kK)), xf(kMaxN, std::vector<float>(kK));
    for (auto& x : xi)
        for (float& v : x) v = (float) (1 + (int) (rnd() % 8)) * ((rnd() & 1u) ? -1.0f : 1.0f);
    for (auto& x : xf)
        for (float& v : x) v = (float) ((int) (rnd() % 40001) - 20000) / 9973.0f;

    size_t tot_cmp = 0, tot_diff = 0;
    for (int k2 : {4, 5, 6, 8}) {
        Counts ci, cf;
        run_set(k2, xi, true, ci);
        run_set(k2, xf, false, cf);
        if (ci.all() + cf.all() != 0) ++fail;
        tot_cmp += ci.compared + cf.compared;
        tot_diff += ci.all() + cf.all();
        std::printf("  K2=%d N=1..%d  integer x: rows %zu cols_full %zu cols_split %zu vs scalar %zu | "
                    "F32 x: rows %zu cols_full %zu cols_split %zu  (of %zu + %zu)  %s\n",
                    k2, kMaxN, ci.rows, ci.cols_full, ci.cols_split, ci.scalar, cf.rows, cf.cols_full, cf.cols_split,
                    ci.compared, cf.compared, (ci.all() + cf.all()) == 0 ? "ok" : "FAIL");
    }
    std::printf("exl3_cpu_vbmi2_test: %zu outputs compared, %zu differ: %s\n", tot_cmp, tot_diff,
                fail == 0 ? "ok" : "FAIL");
    if (kc::exl3_cpu_int8()) {
        std::printf("  exl3_cpu_int8() defaulted ON  FAIL (must default off)\n");
        ++fail;
    }
    for (int k2 : {4, 5, 6, 8}) {
        if (!run_int8_set(k2)) ++fail;
    }
    return fail == 0 ? 0 : 1;
}
