// tests/ds4_dice_gpu_test.cu - GPU/CPU exact parity test for ds4_kernels' DICE draft/verify CUDA kernels.
#include "ds4_kernels.cuh"
#include "ds4_fitq_format.hpp"
#include "ds4_gguf.cuh"
#include "../spec/dice_sampler.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static_assert(maya::ds4::fitq::kFmtFITQ == 5, "kFmtFITQ enum preserved");
static_assert(maya::ds4::gguf::kFmtFP8 == 6, "kFmtFP8 enum preserved");
static_assert(maya::ds4::gguf::kFmtMXFP4P2 == 7, "kFmtMXFP4P2 enum preserved");

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#define CHECK(cond, ...)                                                                \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                 \
            std::fprintf(stderr, __VA_ARGS__);                                          \
            std::fprintf(stderr, "\n");                                                 \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

int test_case(const char* name, int V, int T, const std::vector<float>& logits, const std::vector<float>& bias,
              const std::vector<int>& hist, int hist_len, const maya::kernels::SamplerParams& sp, float alpha,
              float sigma) {
    float* d_logits = nullptr;
    float* d_bias = nullptr;
    int* d_hist = nullptr;
    int* d_out_v = nullptr;
    int* d_out_d = nullptr;
    float* d_rhat = nullptr;

    ck(cudaMalloc(&d_logits, logits.size() * sizeof(float)), "malloc logits");
    ck(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d logits");
    if (!bias.empty()) {
        ck(cudaMalloc(&d_bias, bias.size() * sizeof(float)), "malloc bias");
        ck(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bias");
    }
    if (hist_len > 0 && !hist.empty()) {
        ck(cudaMalloc(&d_hist, hist.size() * sizeof(int)), "malloc hist");
        ck(cudaMemcpy(d_hist, hist.data(), hist.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d hist");
    }
    ck(cudaMalloc(&d_out_v, (size_t) T * sizeof(int)), "malloc out_v");
    ck(cudaMalloc(&d_out_d, (size_t) T * sizeof(int)), "malloc out_d");
    ck(cudaMalloc(&d_rhat, (size_t) T * sizeof(float)), "malloc rhat");

    maya::kernels::SamplerParams gpu_sp = sp;
    gpu_sp.logit_bias = d_bias;

    maya::ds4::dice_sample_verify(d_logits, T, V, d_hist, hist_len, gpu_sp, d_out_v, nullptr);
    maya::ds4::dice_sample_draft(d_logits, T, V, gpu_sp, alpha, sigma, d_out_d, d_rhat, nullptr);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<int> gpu_v((size_t) T), gpu_d((size_t) T);
    std::vector<float> gpu_rh((size_t) T);
    ck(cudaMemcpy(gpu_v.data(), d_out_v, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "d2h out_v");
    ck(cudaMemcpy(gpu_d.data(), d_out_d, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "d2h out_d");
    ck(cudaMemcpy(gpu_rh.data(), d_rhat, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost), "d2h rhat");

    for (int t = 0; t < T; ++t) {
        maya::spec::DiceFilterParams fp;
        fp.temperature = sp.greedy ? 0.0f : sp.temperature;
        fp.top_p = sp.top_p;
        fp.top_k = sp.top_k;
        fp.min_p = sp.min_p;
        fp.min_keep = sp.min_keep;
        fp.kmax = 64;
        fp.penalty_last_n = sp.penalty_last_n;
        fp.penalty_repeat = sp.penalty_repeat;
        fp.penalty_freq = sp.penalty_freq;
        fp.penalty_present = sp.penalty_present;
        fp.logit_bias = bias.empty() ? nullptr : bias.data();
        fp.history = (hist_len > 0 && !hist.empty()) ? (hist.data() + (size_t) t * hist_len) : nullptr;
        fp.history_len = hist_len;

        const float* row = logits.data() + (size_t) t * V;
        const int cpu_v = maya::spec::dice_target_sample_host(row, V, fp, sp.seed, sp.counter + (uint64_t) t);
        float cpu_rh = 0.0f;
        const int cpu_d =
            maya::spec::dice_draft_select_host(row, V, fp, alpha, sigma, sp.seed, sp.counter + (uint64_t) t, &cpu_rh);

        CHECK(gpu_v[(size_t) t] == cpu_v, "%s row %d verify mismatch: gpu=%d cpu=%d", name, t, gpu_v[(size_t) t],
              cpu_v);
        CHECK(gpu_d[(size_t) t] == cpu_d, "%s row %d draft mismatch: gpu=%d cpu=%d", name, t, gpu_d[(size_t) t], cpu_d);
        CHECK(std::fabs(gpu_rh[(size_t) t] - cpu_rh) < 1e-5f, "%s row %d r_hat mismatch: gpu=%g cpu=%g", name, t,
              gpu_rh[(size_t) t], cpu_rh);
    }

    cudaFree(d_logits);
    if (d_bias) cudaFree(d_bias);
    if (d_hist) cudaFree(d_hist);
    cudaFree(d_out_v);
    cudaFree(d_out_d);
    cudaFree(d_rhat);
    std::printf("[PASS] GPU/CPU parity: %-30s (V=%d, T=%d)\n", name, V, T);
    return 0;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("ds4_dice_gpu_test: no CUDA device available, skipping\n");
        return 77;
    }

    // 1. DeepSeek-scale vocab (V = 248,320), T = 1.0, top_p = 1.0, top_k = 64, batch T = 6.
    {
        const int V = 248320, T = 6;
        std::vector<float> logits((size_t) T * V);
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < V; ++v) {
                logits[(size_t) t * V + v] = -8.0f + 0.0001f * (float) ((v * 17 + t * 31) % 500);
            }
            for (int r = 0; r < 64; ++r) {
                const int idx = (r * 3793 + t * 101) % V;
                logits[(size_t) t * V + idx] = 5.0f - 0.12f * (float) r;
            }
        }
        maya::kernels::SamplerParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 64;
        sp.min_p = 0.0f;
        sp.seed = 0x123456789ABCDEF0ull;
        sp.counter = 1000ull;
        if (test_case("deepseek_248k_T1_topp1", V, T, logits, {}, {}, 0, sp, 1.0f, 1.0f) != 0) return 1;

        // 2. Same 248k logits with penalties + logit_bias (-inf ban) + top_p + top_k + min_p + non-unit alpha/sigma.
        std::vector<float> bias((size_t) V, 0.0f);
        bias[0] = -INFINITY;
        bias[3793] = -INFINITY;
        const int hlen = 8;
        std::vector<int> hist((size_t) T * hlen, -1);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < hlen; ++j) hist[(size_t) t * hlen + j] = (j * 3793 + t * 101) % V;
        }
        sp.temperature = 0.8f;
        sp.top_p = 0.90f;
        sp.top_k = 20;
        sp.min_p = 0.05f;
        sp.penalty_last_n = hlen;
        sp.penalty_repeat = 1.3f;
        sp.penalty_freq = 0.2f;
        sp.penalty_present = 0.3f;
        if (test_case("deepseek_248k_pen_bias_topp", V, T, logits, bias, hist, hlen, sp, 1.35f, 0.75f) != 0) return 1;

        // 3. T=0 greedy parity with penalties + bias on 248k vocab.
        sp.temperature = 0.0f;
        sp.greedy = true;
        if (test_case("deepseek_248k_T0_greedy", V, T, logits, bias, hist, hlen, sp, 1.0f, 1.0f) != 0) return 1;
    }

    // 4. Flat tie-heavy distribution (V = 2048 all identical logits) -> forces 4-pass radix-select fallback!
    {
        const int V = 2048, T = 4;
        std::vector<float> logits((size_t) T * V, 1.25f);
        logits[77] = 1.25f;
        maya::kernels::SamplerParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 64;
        sp.seed = 99999ull;
        sp.counter = 42ull;
        if (test_case("flat_ties_radix_fallback", V, T, logits, {}, {}, 0, sp, 1.0f, 1.0f) != 0) return 1;
    }

    std::printf("ALL ds4_dice_gpu_test CHECKS PASSED.\n");
    return 0;
}
