// tests/ds4_route_count_test.cu - route_publish's count (issue #501): a host-free layer's routes (no request to the host)
// counted on the device, one per kept pick, while the picks, weights and plan stay bit for bit those of a routing
// without the count.  Random logits for windows of 1..kWin tokens, a layer of 256 or 384 experts, 6 picks, some
// experts off the device (plan 0); run it with MAYA_DS4_RESIDENT_SKIP_W set too (dropped picks: weight 0, not counted).
// Needs a GPU, no model.
#include "../src/ds4/ds4_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace maya::ds4;

namespace {

#define CK(x)                                                                                                        \
    do {                                                                                                             \
        const cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                                     \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                \
            std::exit(2);                                                                                            \
        }                                                                                                            \
    } while (0)

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return (T*) p;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("ds4_route_count_test: no GPU - skipped\n");
        return 77;
    }
    std::mt19937 rng(501);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    const int dim = 64, k = 6;
    int fails = 0, cases = 0;
    for (const int n : {256, 384})
        for (int T = 1; T <= kWin; T += (T < 4 ? 1 : 5)) {
            std::vector<float> lg((size_t) T * 1024, 0.0f), bias(n), x((size_t) T * dim);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < n; ++i) lg[(size_t) t * 1024 + i] = nd(rng);
            for (auto& b : bias) b = 0.1f * nd(rng);
            for (auto& v : x) v = nd(rng);
            std::vector<unsigned long long> vram(n);
            for (int i = 0; i < n; ++i) vram[i] = i % 7 == 3 ? 0ull : 0x10000ull + (unsigned long long) i * 256;
            float *d_lg = dev<float>(lg.size()), *d_b = dev<float>(n), *d_x = dev<float>(x.size());
            unsigned long long* d_v = dev<unsigned long long>(n);
            CK(cudaMemcpy(d_lg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_b, bias.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_v, vram.data(), (size_t) n * 8, cudaMemcpyHostToDevice));
            std::vector<int> idx[2];
            std::vector<float> w[2];
            std::vector<unsigned long long> plan[2];
            std::vector<unsigned> cnt(n);
            unsigned* d_cnt = dev<unsigned>(n);
            for (int run = 0; run < 2; ++run) {   // 0: no count (the engine before), 1: with the count, twice
                int* d_idx = dev<int>((size_t) T * kPicks);
                float* d_w = dev<float>((size_t) T * kPicks);
                unsigned long long* d_p = dev<unsigned long long>((size_t) T * kPicks);
                for (int rep = 0; rep < (run ? 2 : 1); ++rep)
                    route_publish(d_lg, d_b, n, k, T, 2.5f, d_v, d_x, dim, d_idx, d_w, d_p, nullptr, 0, s, nullptr, 0,
                                  0, 0, nullptr, nullptr, nullptr, run ? d_cnt : nullptr);
                CK(cudaStreamSynchronize(s));
                idx[run].resize((size_t) T * kPicks), w[run].resize(idx[run].size()), plan[run].resize(idx[run].size());
                CK(cudaMemcpy(idx[run].data(), d_idx, idx[run].size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(w[run].data(), d_w, w[run].size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(plan[run].data(), d_p, plan[run].size() * 8, cudaMemcpyDeviceToHost));
                CK(cudaFree(d_idx));
                CK(cudaFree(d_w));
                CK(cudaFree(d_p));
            }
            CK(cudaMemcpy(cnt.data(), d_cnt, (size_t) n * 4, cudaMemcpyDeviceToHost));
            ++cases;
            bool ok = std::memcmp(idx[0].data(), idx[1].data(), idx[0].size() * 4) == 0 &&
                      std::memcmp(w[0].data(), w[1].data(), w[0].size() * 4) == 0 &&
                      std::memcmp(plan[0].data(), plan[1].data(), plan[0].size() * 8) == 0;
            // the expected counts: each kept pick (weight > 0; a dropped one has 0) twice (two routings)
            std::vector<unsigned> want(n, 0u);
            size_t picks = 0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < k; ++r) {
                    const size_t o = (size_t) t * kPicks + r;
                    if (w[0][o] != 0.0f) want[(size_t) idx[0][o]] += 2u, ++picks;
                }
            size_t got = 0;
            for (int i = 0; i < n; ++i) {
                ok = ok && cnt[(size_t) i] == want[(size_t) i];
                got += cnt[(size_t) i];
            }
            if (!ok) {
                ++fails;
                std::printf("FAIL n %d T %d: picks/weights/plan equal %d, counts %zu (want %zu)\n", n, T,
                            (int) (std::memcmp(idx[0].data(), idx[1].data(), idx[0].size() * 4) == 0), got, 2 * picks);
            }
            CK(cudaFree(d_cnt));
            CK(cudaFree(d_lg));
            CK(cudaFree(d_b));
            CK(cudaFree(d_x));
            CK(cudaFree(d_v));
        }
    // DS4_ROUTER_EPS_TIE / DS4_ROUTE_PRIOR contract: prior=0 is bit-exact with no-prior, prior=eps>0 swaps
    // non-resident top-k picks for VRAM-resident experts within eps on sqrt(softplus(logit))+bias (both unfolded and
    // folded route_publish paths), and leaves picks outside eps untouched with weights renormalized over selected sc.
    {
        auto softplus_sqrt = [](float l) -> float {
            const float sp = l > 20.0f ? l : std::log1pf(std::expf(l));
            return std::sqrtf(sp);
        };
        auto inv_softplus_sq = [](float sc) -> float {
            const float sp = sc * sc;
            return sp > 20.0f ? sp : std::logf(std::expm1f(sp));
        };
        const int n = 256, T = 1;
        std::vector<float> lg(1024, -40.0f), bias(n, 0.0f), x(dim, 0.0f);
        // Set exact target selection scores (bias=0 so bs == sc) for a deterministic multi-swap scenario:
        //   0..3 resident: 1.00, 0.99, 0.98, 0.97
        //   4..5 non-resident (in baseline top-6): 0.96, 0.95
        //   6..7 resident (outside baseline top-6): 0.946 (gap 0.004 to #5, 0.014 to #4),
        //                                           0.942 (gap 0.008 to #5, 0.018 to #4)
        //   8    resident (outside eps=0.010):      0.930 (gap 0.020 to #5)
        const int ids_sc[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        const float target_sc[] = {1.00f, 0.99f, 0.98f, 0.97f, 0.96f, 0.95f, 0.946f, 0.942f, 0.930f};
        for (size_t i = 0; i < 9; ++i) lg[ids_sc[i]] = inv_softplus_sq(target_sc[i]);
        std::vector<unsigned long long> vram(n, 0ull);
        for (int i : {0, 1, 2, 3, 6, 7, 8}) vram[i] = 0x10000ull + (unsigned long long) i * 256;

        float* d_lg = dev<float>(lg.size());
        float* d_b = dev<float>(n);
        float* d_x = dev<float>(x.size());
        unsigned long long* d_v = dev<unsigned long long>(n);
        CK(cudaMemcpy(d_lg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b, bias.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, vram.data(), (size_t) n * 8, cudaMemcpyHostToDevice));
        Req* d_req = dev<Req>(1);
        Resp* d_resp = dev<Resp>(1);
        int* d_cpu_any = dev<int>(1);
        unsigned* d_hd = dev<unsigned>(1);
        unsigned* d_pub_cnt = dev<unsigned>(1);

        auto run_case = [&](float prior, bool folded, std::vector<int>& out_idx, std::vector<float>& out_w,
                            std::vector<unsigned long long>& out_p) {
            int* d_idx = dev<int>(kPicks);
            float* d_w = dev<float>(kPicks);
            unsigned long long* d_p = dev<unsigned long long>(kPicks);
            CK(cudaMemset(d_req, 0, sizeof(Req)));
            CK(cudaMemset(d_cpu_any, 0, sizeof(int)));
            CK(cudaMemset(d_pub_cnt, 0, sizeof(unsigned)));
            route_publish(d_lg, d_b, n, k, T, 2.5f, d_v, d_x, dim, d_idx, d_w, d_p,
                          folded ? d_req : nullptr, 1u, s, nullptr, 0, 0, 0,
                          folded ? d_resp : nullptr, folded ? d_cpu_any : nullptr, folded ? d_hd : nullptr,
                          nullptr, prior, folded ? d_pub_cnt : nullptr);
            CK(cudaStreamSynchronize(s));
            out_idx.resize(kPicks), out_w.resize(kPicks), out_p.resize(kPicks);
            CK(cudaMemcpy(out_idx.data(), d_idx, kPicks * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out_w.data(), d_w, kPicks * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out_p.data(), d_p, kPicks * 8, cudaMemcpyDeviceToHost));
            CK(cudaFree(d_idx));
            CK(cudaFree(d_w));
            CK(cudaFree(d_p));
        };

        auto check_set = [&](const char* name, float prior, const std::vector<int>& want_sorted, bool folded) {
            std::vector<int> idx;
            std::vector<float> w;
            std::vector<unsigned long long> p;
            run_case(prior, folded, idx, w, p);
            std::vector<int> got(idx.begin(), idx.begin() + k);
            std::sort(got.begin(), got.end());
            float wsum = 0.0f, scsum = 0.0f;
            for (int r = 0; r < k; ++r) {
                wsum += w[r];
                scsum += softplus_sqrt(lg[idx[r]]);
            }
            bool ok = (got == want_sorted) && std::fabs(wsum - 2.5f) < 1e-5f;
            for (int r = 0; r < k && ok; ++r) {
                const float exp_w = softplus_sqrt(lg[idx[r]]) / (scsum + 1e-20f) * 2.5f;
                ok = ok && std::fabs(w[r] - exp_w) < 1e-5f && p[r] == vram[idx[r]];
            }
            ++cases;
            if (!ok) {
                ++fails;
                std::printf("FAIL eps_tie %s (folded=%d prior=%g): got [%d,%d,%d,%d,%d,%d] wsum=%g\n",
                            name, (int) folded, prior, got[0], got[1], got[2], got[3], got[4], got[5], wsum);
            }
        };

        for (bool folded : {false, true}) {
            // eps=0 and eps=0.002 (< 0.004 gap): baseline {0,1,2,3,4,5}
            check_set("zero", 0.0f, {0, 1, 2, 3, 4, 5}, folded);
            check_set("below_gap", 0.002f, {0, 1, 2, 3, 4, 5}, folded);
            // eps=0.005: only #6 (0.946) beats #5 (0.950), #7 (0.942) stays out -> {0,1,2,3,4,6}
            check_set("single_swap", 0.005f, {0, 1, 2, 3, 4, 6}, folded);
            // eps=0.010: #6 (0.946) and #7 (0.942) beat #5 (0.950) -> wait: #6 replaces #5 (0.950),
            // leaving #4 (0.960) with gap 0.018 to #7 (0.942) > 0.010! So still {0,1,2,3,4,6}.
            check_set("one_not_two", 0.010f, {0, 1, 2, 3, 4, 6}, folded);
            // eps=0.020: #6 (0.946) and #7 (0.942) beat #4 (0.960) and #5 (0.950); #8 (0.930) gap 0.030 > 0.020
            check_set("two_swaps", 0.020f, {0, 1, 2, 3, 6, 7}, folded);
            // Bit-exact check: prior=0.0f matches prior=-1.0f (disabled) identically
            std::vector<int> i0, im;
            std::vector<float> w0, wm;
            std::vector<unsigned long long> p0, pm;
            run_case(0.0f, folded, i0, w0, p0);
            run_case(-1.0f, folded, im, wm, pm);
            ++cases;
            if (i0 != im || std::memcmp(w0.data(), wm.data(), w0.size() * 4) != 0 || p0 != pm) {
                ++fails;
                std::printf("FAIL eps_tie zero_vs_neg folded=%d\n", (int) folded);
            }
        }
        CK(cudaFree(d_pub_cnt));
        CK(cudaFree(d_hd));
        CK(cudaFree(d_cpu_any));
        CK(cudaFree(d_resp));
        CK(cudaFree(d_req));
        CK(cudaFree(d_v));
        CK(cudaFree(d_x));
        CK(cudaFree(d_b));
        CK(cudaFree(d_lg));
    }
    CK(cudaStreamDestroy(s));
    std::printf("ds4_route_count_test: %d of %d cases %s\n", cases - fails, cases, fails ? "FAILED" : "pass");
    return fails ? 1 : 0;
}
