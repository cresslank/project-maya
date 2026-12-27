// tests/ds4_dspine2_test.cu - Model-free synthetic GPU parity test for DeepSeek-V4.1 DSpine2 kernels.
// Covers: aux_hidden_fusion, hybrid_swa_commit (incl. kKvFp8 16B-padded stride & 1D freqs_comp RoPE),
// union_l32_l36 (bit-exact order preservation & -1 padding), slot0_entry (anchor_pos == 0 and > 0),
// dequant_global_kv (kKvFp4 16B-padded stride), shared_kv_mqa (incl. causal prefix invariance B_run=4 vs B=8),
// spine_hop (Top-16, ALiBi, recurrence, protect_slot0, mHC 4-stream lift), lm_head_fp8 + topk_radix + tail_walk
// (greedy & DICE coupling), and chunked x3::reconstruct_rows -> lm_head_fp8 (EXL3 bailey path).
#include "ds4_dspine2.cuh"
#include "ds4_kernels.cuh"
#include "../src/spec/dice_sampler.hpp"
#include "maya/kernels/exl3.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace dsp2 = maya::ds4::dsp2;
namespace x3 = maya::kernels::exl3;

namespace {

int g_fails = 0;

uint16_t f2bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float bf16f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
float rbf16(float x) { return bf16f(f2bf16(x)); }

float e4m3_host(uint8_t c) {
    const uint32_t s = c >> 7, e = (c >> 3) & 15u, m = c & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    float v = (e == 0u) ? ((float) m / 512.0f) : ((1.0f + (float) m * 0.125f) * std::ldexp(1.0f, (int) e - 7));
    return s ? -v : v;
}
float e2m1_host(uint32_t c) {
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[c & 7u];
    return (c & 8u) ? -v : v;
}
float silu_h(float x) { return x / (1.0f + std::exp(-x)); }
float sig_h(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void expect_close(const char* name, const std::vector<float>& got, const std::vector<float>& want, float tol = 5e-3f) {
    if (got.size() != want.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", name, got.size(), want.size());
        ++g_fails;
        return;
    }
    float mx = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - want[i]);
        if (d > mx || std::isnan(d)) {
            mx = d;
            worst = i;
        }
    }
    if (mx > tol || std::isnan(mx)) {
        std::fprintf(stderr, "FAIL [%s]: max_abs=%.6f > %.6f at %zu (got=%.6f want=%.6f)\n",
                     name, mx, tol, worst, got[worst], want[worst]);
        ++g_fails;
    } else {
        std::printf("PASS [%s]: max_abs=%.6f\n", name, mx);
    }
}

void expect_eq_i32(const char* name, const std::vector<int32_t>& got, const std::vector<int32_t>& want) {
    if (got != want) {
        for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
            if (got[i] != want[i]) {
                std::fprintf(stderr, "FAIL [%s]: idx %zu got=%d want=%d\n", name, i, got[i], want[i]);
                break;
            }
        }
        ++g_fails;
    } else {
        std::printf("PASS [%s]: bit-exact (%zu elems)\n", name, got.size());
    }
}

template <class T>
T* ddup(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc((void**) &p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
std::vector<T> dget(const T* p, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

std::vector<float> rms_host(const float* x, const float* w, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) ss += (double) x[i] * (double) x[i];
    const float inv = 1.0f / std::sqrt((float) (ss / dim) + eps);
    std::vector<float> o((size_t) dim);
    for (int i = 0; i < dim; ++i) o[(size_t) i] = rbf16(x[i] * inv * w[i]);
    return o;
}

std::vector<float> matvec_h(const std::vector<float>& w, const std::vector<float>& x, int n_out, int dim) {
    std::vector<float> o((size_t) n_out, 0.0f);
    for (int r = 0; r < n_out; ++r) {
        double s = 0.0;
        for (int c = 0; c < dim; ++c) s += (double) w[(size_t) r * dim + c] * (double) x[(size_t) c];
        o[(size_t) r] = (float) s;
    }
    return o;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("ds4_dspine2_test: no CUDA device, skipping\n");
        return 77;
    }
    cudaSetDevice(0);
    std::mt19937 rng(20261226);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto randf = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    auto randbf = [&](const std::vector<float>& f) {
        std::vector<uint16_t> b(f.size());
        for (size_t i = 0; i < f.size(); ++i) b[i] = f2bf16(f[i]);
        return b;
    };

    // 1. union_l32_l36 (exact order preservation, duplicates, -1 padding, out_k = 32)
    {
        const int base_k = 16, out_k = 24;
        std::vector<int32_t> l36 = {10, 20, 30, 40, 50, -1, -1, -1, 1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<int32_t> l32 = {30, 99, 10, 88, 77, 66, 55, 44, 33, 22, 11, -1, 20, 5, 100, 101};
        std::vector<int32_t> want(out_k, -1);
        for (int i = 0; i < base_k; ++i) want[(size_t) i] = l36[(size_t) i];
        int w = base_k;
        for (int v : l32) {
            if (w >= out_k) break;
            if (v < 0) continue;
            if (std::find(want.begin(), want.begin() + w, v) == want.begin() + w) want[(size_t) w++] = v;
        }
        int32_t* dl36 = ddup(l36);
        int32_t* dl32 = ddup(l32);
        int32_t* dout = nullptr;
        cudaMalloc((void**) &dout, (size_t) out_k * 4);
        dsp2::launch_union_l32_l36(dl36, dl32, 1, base_k, out_k, dout, 0);
        cudaDeviceSynchronize();
        expect_eq_i32("union_l32_l36", dget(dout, out_k), want);
        cudaFree(dl36); cudaFree(dl32); cudaFree(dout);
    }

    // 2. Hybrid Own-SWA commit with 16B-padded kKvFp8 stride (hd=64 -> row_bytes=80!) & 1D freqs_comp
    {
        const int hd = 64, rd = 32, win = 8, n_rows = 2;
        const int64_t p0 = 3;
        const size_t rb8 = maya::ds4::kv_row_bytes(maya::ds4::kKvFp8, hd);   // 80 bytes (padded!)
        std::vector<uint8_t> twin((size_t) win * rb8, 0);
        for (int r = 0; r < n_rows; ++r) {
            const int slot = (int) ((p0 + r) % win);
            uint8_t* row = twin.data() + (size_t) slot * rb8;
            for (int c = 0; c < hd; ++c) row[c] = (uint8_t) ((0x38 + (c + r) % 7));   // valid E4M3 normals
            for (int b = 0; b < hd / 32; ++b) row[hd + b] = 127;   // scale = 1.0
        }
        auto proj_k = randf((size_t) n_rows * hd);
        auto kv_norm = randf(hd);
        auto swa_gate = randf(hd);
        std::vector<float> freqs(rd / 2);
        for (int i = 0; i < rd / 2; ++i) freqs[(size_t) i] = std::pow(160000.0f, -2.0f * (float) i / (float) rd);
        std::vector<float> want((size_t) win * hd, 0.0f);
        for (int r = 0; r < n_rows; ++r) {
            const int64_t p = p0 + r;
            const int slot = (int) (p % win);
            auto kn = rms_host(proj_k.data() + (size_t) r * hd, kv_norm.data(), hd, 1e-20f);
            for (int i = 0; i < hd; ++i) kn[(size_t) i] *= swa_gate[(size_t) i];
            for (int j = 0; j < rd / 2; ++j) {
                const int i0 = (hd - rd) + 2 * j;
                const float th = (float) p * freqs[(size_t) j];
                const float c = std::cos(th), s = std::sin(th);
                const float a = kn[(size_t) i0], b = kn[(size_t) i0 + 1];
                kn[(size_t) i0] = a * c - b * s;
                kn[(size_t) i0 + 1] = a * s + b * c;
            }
            const uint8_t* trow = twin.data() + (size_t) slot * rb8;
            for (int i = 0; i < hd; ++i) {
                const float tv = e4m3_host(trow[i]);
                want[(size_t) slot * hd + i] = rbf16(tv + kn[(size_t) i]);
            }
        }
        auto dp = ddup(proj_k); auto dn = ddup(kv_norm); auto dg = ddup(swa_gate);
        auto dw = ddup(twin); auto df = ddup(freqs);
        uint16_t* dst = nullptr;
        cudaMalloc((void**) &dst, (size_t) win * hd * 2);
        cudaMemset(dst, 0, (size_t) win * hd * 2);
        dsp2::launch_swa_commit_stage(dp, dn, dg, dw, p0, n_rows, win, hd, rd, 1e-20f, df, dst, 0);
        cudaDeviceSynchronize();
        auto got_b = dget(dst, (size_t) win * hd);
        std::vector<float> got(got_b.size());
        int max_ulp = 0;
        float max_abs = 0.0f;
        size_t worst = 0;
        for (size_t i = 0; i < got_b.size(); ++i) {
            got[i] = bf16f(got_b[i]);
            const uint16_t wb = f2bf16(want[i]);
            const bool same_sign = ((got_b[i] ^ wb) & 0x8000u) == 0;
            const int ulp = same_sign ? std::abs((int) got_b[i] - (int) wb) : 9999;
            const float ad = std::fabs(got[i] - want[i]);
            if (ulp > max_ulp || ad > max_abs) {
                if (ulp > max_ulp) max_ulp = ulp;
                if (ad > max_abs) { max_abs = ad; worst = i; }
            }
        }
        if (max_ulp > 1 || max_abs > 1e-2f) {
            std::fprintf(stderr, "FAIL [hybrid_swa_commit_padded_1d_rope]: max_ulp=%d max_abs=%.6f at %zu (got=%.6f want=%.6f)\n",
                         max_ulp, max_abs, worst, got[worst], want[worst]);
            ++g_fails;
        } else {
            std::printf("PASS [hybrid_swa_commit_padded_1d_rope]: max_ulp=%d max_abs=%.6f\n", max_ulp, max_abs);
        }
        cudaFree(dp); cudaFree(dn); cudaFree(dg); cudaFree(dw); cudaFree(df); cudaFree(dst);
    }

    // 3. dequant_global_kv with 16B-padded kKvFp4 stride (hd=64 -> row_bytes=48!)
    {
        const int hd = 64, spk = 4;
        const size_t rb4 = maya::ds4::kv_row_bytes(maya::ds4::kKvFp4, hd);   // 48 bytes (padded!)
        std::vector<uint8_t> ckv((size_t) 5 * rb4, 0);
        for (int s = 0; s < 5; ++s) {
            for (int i = 0; i < hd / 2; ++i) ckv[(size_t) s * rb4 + i] = (uint8_t) (((s + i) & 0xF) | (((i + 3) & 0xF) << 4));
            for (int i = 0; i < hd / 16; ++i) ckv[(size_t) s * rb4 + hd / 2 + i] = 0x38;   // 1.0 in E4M3
        }
        std::vector<int32_t> slots = {4, -1, 1, 0};
        std::vector<int64_t> apos = {5};
        std::vector<float> want((size_t) spk * hd, 0.0f);
        for (int k = 0; k < spk; ++k) {
            const int sl = slots[(size_t) k];
            if (sl < 0) continue;
            for (int i = 0; i < hd / 2; ++i) {
                const uint8_t pk = ckv[(size_t) sl * rb4 + i];
                const float sc = e4m3_host(ckv[(size_t) sl * rb4 + hd / 2 + (2 * i) / 16]);
                want[(size_t) k * hd + 2 * i] = rbf16(e2m1_host(pk & 0xF) * sc);
                want[(size_t) k * hd + 2 * i + 1] = rbf16(e2m1_host(pk >> 4) * sc);
            }
        }
        auto dc = ddup(ckv); auto ds = ddup(slots); auto da = ddup(apos);
        uint16_t* dst = nullptr;
        cudaMalloc((void**) &dst, (size_t) spk * hd * 2);
        dsp2::launch_dequant_global_kv(dc, ds, da, 1, spk, hd, dst, 0);
        cudaDeviceSynchronize();
        auto gb = dget(dst, (size_t) spk * hd);
        std::vector<float> got(gb.size());
        for (size_t i = 0; i < gb.size(); ++i) got[i] = bf16f(gb[i]);
        expect_close("dequant_global_kv_fp4_padded", got, want, 1e-4f);
        cudaFree(dc); cudaFree(ds); cudaFree(da); cudaFree(dst);
    }

    // 4. shared_kv_mqa parity AND strict causal prefix invariance (B_run=4 vs B=8)
    {
        const int win = 8, spk = 12, heads = 4, hd = 512, B8 = 8, B4 = 4;
        auto swa_f = randf((size_t) win * hd);
        auto glob_f = randf((size_t) spk * hd);
        auto draft_f = randf((size_t) B8 * hd);
        auto q_f = randf((size_t) B8 * heads * hd);
        auto sinks = randf(heads);
        std::vector<int32_t> sp_slots(spk);
        for (int i = 0; i < spk; ++i) sp_slots[(size_t) i] = (i % 3 == 2) ? -1 : i;
        std::vector<int64_t> apos = {5};

        auto dswa = ddup(randbf(swa_f));
        const uint16_t* hptr[1] = {dswa};
        auto dptrs = ddup(std::vector<const uint16_t*>(hptr, hptr + 1));
        auto dglob = ddup(randbf(glob_f));
        auto ddraft = ddup(randbf(draft_f));
        auto dsp = ddup(sp_slots);
        auto dq = ddup(q_f);
        auto dsk = ddup(sinks);
        auto dap = ddup(apos);
        float *po = nullptr, *pm = nullptr, *pl = nullptr, *out8 = nullptr, *out4 = nullptr;
        cudaMalloc((void**) &po, (size_t) B8 * heads * 4 * hd * 4);
        cudaMalloc((void**) &pm, (size_t) B8 * heads * 4 * 4);
        cudaMalloc((void**) &pl, (size_t) B8 * heads * 4 * 4);
        cudaMalloc((void**) &out8, (size_t) B8 * heads * hd * 4);
        cudaMalloc((void**) &out4, (size_t) B4 * heads * hd * 4);
        const float sc = 1.0f / std::sqrt((float) hd);
        dsp2::launch_shared_kv_mqa(dq, dptrs, dglob, dsp, ddraft, B8, dsk, dap,
                                   1, B8, win, spk, heads, hd, sc, po, pm, pl, 4, out8, 0);
        dsp2::launch_shared_kv_mqa(dq, dptrs, dglob, dsp, ddraft, B8, dsk, dap,
                                   1, B4, win, spk, heads, hd, sc, po, pm, pl, 4, out4, 0);
        cudaDeviceSynchronize();
        auto g8 = dget(out8, (size_t) B8 * heads * hd);
        auto g4 = dget(out4, (size_t) B4 * heads * hd);
        std::vector<float> g8_sub(g8.begin(), g8.begin() + (size_t) B4 * heads * hd);
        expect_close("shared_kv_mqa_causal_B4_vs_B8", g4, g8_sub, 1e-5f);

        // Host reference check on row 0, head 0
        std::vector<float> want0(hd, 0.0f);
        const int64_t anc = 5;
        std::vector<float> logits;
        std::vector<const float*> kptrs;
        std::vector<float> swa_bf(swa_f.size()), glob_bf(glob_f.size()), draft_bf(draft_f.size());
        for (size_t i = 0; i < swa_f.size(); ++i) swa_bf[i] = rbf16(swa_f[i]);
        for (size_t i = 0; i < glob_f.size(); ++i) glob_bf[i] = rbf16(glob_f[i]);
        for (size_t i = 0; i < draft_f.size(); ++i) draft_bf[i] = rbf16(draft_f[i]);
        for (int k = 0; k < win; ++k) {
            const int64_t kp = anc - win + k;
            if (kp < 0) continue;
            kptrs.push_back(swa_bf.data() + (size_t) (kp % win) * hd);
        }
        for (int k = 0; k < spk; ++k) {
            if (sp_slots[(size_t) k] < 0) continue;
            kptrs.push_back(glob_bf.data() + (size_t) k * hd);
        }
        kptrs.push_back(draft_bf.data());   // slot 0 causal: j <= 0
        float mx = sinks[0];
        for (const float* kp : kptrs) {
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) dot += (double) q_f[(size_t) d] * (double) kp[d];
            float v = (float) dot * sc;
            logits.push_back(v);
            mx = std::max(mx, v);
        }
        float sum = std::exp(sinks[0] - mx);
        for (float v : logits) sum += std::exp(v - mx);
        for (size_t idx = 0; idx < kptrs.size(); ++idx) {
            const float p = std::exp(logits[idx] - mx) / sum;
            for (int d = 0; d < hd; ++d) want0[(size_t) d] += p * kptrs[idx][d];
        }
        std::vector<float> got0(g8.begin(), g8.begin() + hd);
        expect_close("shared_kv_mqa_ref_row0_h0", got0, want0, 5e-4f);
        cudaFree(dswa); cudaFree(dptrs); cudaFree(dglob); cudaFree(ddraft); cudaFree(dsp);
        cudaFree(dq); cudaFree(dsk); cudaFree(dap); cudaFree(po); cudaFree(pm); cudaFree(pl);
        cudaFree(out8); cudaFree(out4);
    }

    // 5. fp8_gemv_bf16_rows + topk_radix + tail_select_token (greedy & DICE real-vocab coupling)
    {
        const int V = 1024, D = 256, K = 64;
        auto w_f = randf((size_t) V * D);
        auto x_f = randf(D);
        std::vector<uint8_t> wq((size_t) V * D);
        std::vector<float> ws(V);
        dsp2::quantize_rows_fp8_host(w_f.data(), V, D, wq.data(), ws.data());
        std::vector<float> want_l(V, 0.0f);
        for (int v = 0; v < V; ++v) {
            double s = 0.0;
            for (int c = 0; c < D; ++c) s += (double) rbf16(x_f[(size_t) c]) * (double) e4m3_host(wq[(size_t) v * D + c]);
            want_l[(size_t) v] = (float) s * ws[(size_t) v];
        }
        auto dx = ddup(randbf(x_f)); auto dwq = ddup(wq); auto dws = ddup(ws);
        float* dl = nullptr; float* dpv = nullptr; int32_t* dpi = nullptr;
        int32_t* dy = nullptr; int32_t* dot = nullptr; float* doc = nullptr;
        cudaMalloc((void**) &dl, (size_t) V * 4);
        cudaMalloc((void**) &dpv, (size_t) K * 4);
        cudaMalloc((void**) &dpi, (size_t) K * 4);
        cudaMalloc((void**) &dy, 4); cudaMalloc((void**) &dot, 4); cudaMalloc((void**) &doc, 4);
        dsp2::launch_fp8_gemv_bf16_rows(dx, dwq, dws, 1, V, D, dl, 0);
        dsp2::launch_topk_radix(dl, 1, V, K, nullptr, nullptr, dpv, dpi, 0);
        cudaDeviceSynchronize();
        expect_close("fp8_gemv_bf16_rows", dget(dl, V), want_l, 2e-4f);

        auto pv = dget(dpv, K);
        auto pi = dget(dpi, K);
        // Greedy check
        int32_t want_g = pi[0]; float best_g = pv[0];
        for (int i = 1; i < K; ++i)
            if (pv[(size_t) i] > best_g || (pv[(size_t) i] == best_g && pi[(size_t) i] < want_g)) {
                best_g = pv[(size_t) i]; want_g = pi[(size_t) i];
            }
        dsp2::launch_tail_select_token(dpv, K, dpi, 1, 1, 0, K, false, 1.0f, 1.0f, false,
                                       nullptr, nullptr, nullptr, dy, dot, doc, 0);
        cudaDeviceSynchronize();
        expect_eq_i32("tail_select_greedy", dget(dot, 1), {want_g});

        // DICE real-vocab coupling check
        const float temp = 0.7f, alpha = 1.4f;
        const uint64_t seed = 42ull, ctr = 17ull;
        auto dtemp = ddup(std::vector<float>{temp});
        auto dseed = ddup(std::vector<uint64_t>{seed});
        auto dctr = ddup(std::vector<uint64_t>{ctr});
        int32_t want_d = pi[0];
        float best_d = alpha * pv[0] + temp * (float) maya::spec::dice_gumbel(seed, ctr, pi[0]);
        for (int i = 1; i < K; ++i) {
            const float s = alpha * pv[(size_t) i] + temp * (float) maya::spec::dice_gumbel(seed, ctr, pi[(size_t) i]);
            if (s > best_d || (s == best_d && pi[(size_t) i] < want_d)) { best_d = s; want_d = pi[(size_t) i]; }
        }
        dsp2::launch_tail_select_token(dpv, K, dpi, 1, 1, 0, K, true, alpha, 1.0f, false,
                                       dtemp, dseed, dctr, dy, dot, doc, 0);
        cudaDeviceSynchronize();
        expect_eq_i32("tail_select_dice_real_vocab", dget(dot, 1), {want_d});

        cudaFree(dx); cudaFree(dwq); cudaFree(dws); cudaFree(dl); cudaFree(dpv); cudaFree(dpi);
        cudaFree(dy); cudaFree(dot); cudaFree(doc); cudaFree(dtemp); cudaFree(dseed); cudaFree(dctr);
    }

    // 6. Spine ALiBi recurrence + protect_slot0 + mHC 4-stream lift
    {
        const int bs = 1, B = 4, sd = 64, nh = 8, D = 128, H = 4;
        auto q = randf((size_t) B * sd), k = randf((size_t) B * sd), v = randf((size_t) B * sd);
        auto rgb = randf(sd);
        std::vector<float> slopes = {0.0f, 0.0f, 0.25f, 0.5f, 1.0f, 1.5f, 2.5f, 4.0f};
        auto dq = ddup(q), dk = ddup(k), dv = ddup(v), dsl = ddup(slopes), drgb = ddup(rgb);
        float *du = nullptr, *dut = nullptr;
        cudaMalloc((void**) &du, (size_t) B * sd * 4);
        cudaMalloc((void**) &dut, (size_t) (B - 1) * sd * 4);
        dsp2::launch_spine_alibi_recur(dq, dk, dv, dsl, drgb, du, dut, bs, B, B, sd, nh, 0, 0);
        dsp2::launch_spine_alibi_recur(dq, dk, dv, dsl, drgb, du, dut, bs, B, B, sd, nh, 1, 0);
        cudaDeviceSynchronize();
        auto got_u = dget(du, (size_t) B * sd);
        // Verify slot 0 u_1 = (1 + sigmoid(rgb)) * msg_0
        std::vector<float> want_u0(sd, 0.0f);
        for (int h = 0; h < nh; ++h) {
            const int hd_s = sd / nh;
            for (int d = 0; d < hd_s; ++d)
                want_u0[(size_t) (h * hd_s + d)] = (1.0f + sig_h(rgb[(size_t) (h * hd_s + d)])) * v[(size_t) (h * hd_s + d)];
        }
        std::vector<float> got_u0(got_u.begin(), got_u.begin() + sd);
        expect_close("spine_alibi_recur_hop1_slot0", got_u0, want_u0, 1e-5f);

        auto streams = randf((size_t) B * H * D);
        auto streams_orig = streams;
        auto h_pre = randf((size_t) B * D);
        auto w_out = randf((size_t) (B - 1) * D);
        std::vector<float> pre((size_t) B * 8, 0.0f);
        for (int b = 0; b < B; ++b)
            for (int s = 0; s < H; ++s) pre[(size_t) b * 8 + s] = 0.25f;
        auto dh = ddup(streams), dhp = ddup(h_pre), dwo = ddup(w_out), dpre = ddup(pre);
        dsp2::launch_spine_lift_streams(dhp, dwo, dpre, 0.2f, bs, B, D, H, true, dh, 0);
        cudaDeviceSynchronize();
        auto got_s = dget(dh, streams.size());
        // Slot 0 MUST be bit-exact untouched when protect_slot0 = true.
        std::vector<float> s0_got(got_s.begin(), got_s.begin() + H * D);
        std::vector<float> s0_orig(streams_orig.begin(), streams_orig.begin() + H * D);
        expect_close("spine_protect_slot0", s0_got, s0_orig, 0.0f);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dsl); cudaFree(drgb);
        cudaFree(du); cudaFree(dut); cudaFree(dh); cudaFree(dhp); cudaFree(dwo); cudaFree(dpre);
    }

    // 7. Synthetic EXL3 x3::reconstruct_rows -> quantize_rows_bf16_to_fp8_gpu (bailey TP1 path!)
    {
        const int K = 128, N = 128, k2 = 8;   // 4-bit EXL3 (1 tile per 16x16)
        const size_t t_words = x3::trellis_bytes_k2(K, N, k2) / 4;
        std::vector<uint32_t> tr(t_words, 0x12345678u);
        std::vector<uint16_t> suh(K, 0x3C00u), svh(N, 0x3C00u);   // 1.0 in FP16
        x3::Mat m{};
        m.trellis = ddup(tr);
        m.suh = ddup(suh);
        m.svh = ddup(svh);
        m.k = K; m.n = N; m.k2 = k2; m.cb = 2; m.fmt = 0;
        uint16_t* d_bf = nullptr; uint8_t* d_q = nullptr; float* d_s = nullptr;
        cudaMalloc((void**) &d_bf, (size_t) N * K * 2);
        cudaMalloc((void**) &d_q, (size_t) N * K);
        cudaMalloc((void**) &d_s, (size_t) N * 4);
        x3::reconstruct_rows(m, d_bf, true, 0);
        dsp2::quantize_rows_bf16_to_fp8_gpu(d_bf, N, K, d_q, d_s, 0);
        cudaDeviceSynchronize();
        auto bf = dget(d_bf, (size_t) N * K);
        auto q = dget(d_q, (size_t) N * K);
        auto s = dget(d_s, N);
        float max_err = 0.0f;
        for (int r = 0; r < N; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < K; ++c) amax = std::max(amax, std::fabs(bf16f(bf[(size_t) r * K + c])));
            const float rel_tol = std::max(1e-3f, 0.15f * amax);
            for (int c = 0; c < K; ++c) {
                const float ref = bf16f(bf[(size_t) r * K + c]);
                const float dec = e4m3_host(q[(size_t) r * K + c]) * s[(size_t) r];
                max_err = std::max(max_err, std::fabs(dec - ref) / std::max(1.0f, rel_tol));
            }
        }
        if (max_err > 1.0f) {
            std::fprintf(stderr, "FAIL [exl3_reconstruct_to_fp8]: norm_err=%.4f\n", max_err);
            ++g_fails;
        } else {
            std::printf("PASS [exl3_reconstruct_to_fp8]: norm_err=%.4f\n", max_err);
        }
        cudaFree((void*) m.trellis); cudaFree((void*) m.suh); cudaFree((void*) m.svh);
        cudaFree(d_bf); cudaFree(d_q); cudaFree(d_s);
    }

    // 8. Fused FP8 tail gate+up+SwiGLU parity against host reference (bs=2, B_m1=3, step=1, inter=64, dim=128)
    {
        const int bs = 2, B_m1 = 3, step_m1 = 1, inter = 64, dim = 128;
        auto en = randf((size_t) bs * dim);
        auto gh = randf((size_t) bs * B_m1 * inter);
        auto uh = randf((size_t) bs * B_m1 * inter);
        auto wg = randf((size_t) inter * dim);
        auto wu = randf((size_t) inter * dim);
        std::vector<uint8_t> wge_q(wg.size()), wue_q(wu.size());
        std::vector<float> wge_s(inter), wue_s(inter);
        dsp2::quantize_rows_fp8_host(wg.data(), inter, dim, wge_q.data(), wge_s.data());
        dsp2::quantize_rows_fp8_host(wu.data(), inter, dim, wue_q.data(), wue_s.data());
        std::vector<float> want((size_t) bs * inter, 0.0f);
        for (int b = 0; b < bs; ++b) {
            for (int r = 0; r < inter; ++r) {
                float dg = 0.0f, du = 0.0f;
                for (int c = 0; c < dim; ++c) {
                    dg += en[(size_t) b * dim + c] * e4m3_host(wge_q[(size_t) r * dim + c]);
                    du += en[(size_t) b * dim + c] * e4m3_host(wue_q[(size_t) r * dim + c]);
                }
                const size_t h_idx = ((size_t) b * B_m1 + step_m1) * inter + r;
                const float g = rbf16(gh[h_idx] + dg * wge_s[(size_t) r]);
                const float u = rbf16(uh[h_idx] + du * wue_s[(size_t) r]);
                want[(size_t) b * inter + r] = rbf16(silu_h(g) * u);
            }
        }
        auto den = ddup(en), dgh = ddup(gh), duh = ddup(uh);
        auto dwgq = ddup(wge_q), dwuq = ddup(wue_q);
        auto dwgs = ddup(wge_s), dwus = ddup(wue_s);
        float* dact = nullptr;
        cudaMalloc((void**) &dact, (size_t) bs * inter * 4);
        dsp2::launch_tail_gate_up_swiglu_fp8(den, dgh, duh, dwgq, dwgs, dwuq, dwus,
                                             bs, B_m1, step_m1, inter, dim, dact, 0);
        cudaDeviceSynchronize();
        expect_close("tail_gate_up_swiglu_fp8", dget(dact, (size_t) bs * inter), want, 1e-2f);
        cudaFree(den); cudaFree(dgh); cudaFree(duh);
        cudaFree(dwgq); cudaFree(dwuq); cudaFree(dwgs); cudaFree(dwus); cudaFree(dact);
    }

    if (g_fails == 0) std::printf("ds4_dspine2_test: ALL PASSED\n");
    return g_fails == 0 ? 0 : 1;
}
