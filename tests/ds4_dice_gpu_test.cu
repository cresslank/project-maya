// tests/ds4_dice_gpu_test.cu - GPU/CPU exact parity test for ds4_kernels' DICE draft/verify CUDA kernels.
#include "ds4_kernels.cuh"
#include "../spec/dice_sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

int test_tree_verify_gpu(const char* name, int V, int T, const std::vector<float>& logits,
                         const std::vector<float>& bias, const std::vector<int>& hist, int hist_len,
                         const maya::kernels::SamplerParams& sp, const std::vector<int>& depths) {
    float* d_logits = nullptr;
    float* d_bias = nullptr;
    int* d_hist = nullptr;
    int* d_out = nullptr;

    ck(cudaMalloc(&d_logits, logits.size() * sizeof(float)), "malloc tree logits");
    ck(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d tree logits");
    if (!bias.empty()) {
        ck(cudaMalloc(&d_bias, bias.size() * sizeof(float)), "malloc tree bias");
        ck(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d tree bias");
    }
    if (hist_len > 0 && !hist.empty()) {
        ck(cudaMalloc(&d_hist, hist.size() * sizeof(int)), "malloc tree hist");
        ck(cudaMemcpy(d_hist, hist.data(), hist.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d tree hist");
    }
    ck(cudaMalloc(&d_out, (size_t) T * sizeof(int)), "malloc tree out");

    maya::kernels::SamplerParams gpu_sp = sp;
    gpu_sp.logit_bias = d_bias;
    maya::ds4::DiceTreeDepths td{};
    for (int t = 0; t < T; ++t) td.depth[t] = depths[(size_t) t];

    maya::ds4::dice_sample_verify_tree(d_logits, T, V, d_hist, hist_len, gpu_sp, td, d_out, nullptr);
    ck(cudaDeviceSynchronize(), "sync tree verify");

    std::vector<int> gpu_out((size_t) T);
    ck(cudaMemcpy(gpu_out.data(), d_out, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "d2h tree out");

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
        const int cpu_v =
            maya::spec::dice_target_sample_host(row, V, fp, sp.seed, sp.counter + (uint64_t) depths[(size_t) t]);
        CHECK(gpu_out[(size_t) t] == cpu_v, "%s node %d (depth=%d) mismatch: gpu=%d cpu=%d", name, t,
              depths[(size_t) t], gpu_out[(size_t) t], cpu_v);
    }

    cudaFree(d_logits);
    if (d_bias) cudaFree(d_bias);
    if (d_hist) cudaFree(d_hist);
    cudaFree(d_out);
    std::printf("[PASS] GPU/CPU tree verify: %-26s (V=%d, T=%d)\n", name, V, T);
    return 0;
}

int test_draft_topk_gpu(const char* name, int V, int lanes, const std::vector<float>& logits,
                        const maya::kernels::SamplerParams& sp, float alpha, float sigma,
                        const std::vector<int>& parent_vals) {
    float* d_logits = nullptr;
    int* d_out_ids = nullptr;
    float* d_out_rhat = nullptr;
    int* d_main_tok = nullptr;
    float* d_main_rhat = nullptr;
    int* d_ref_tok = nullptr;
    float* d_ref_rhat = nullptr;

    constexpr int kSlots = 8;
    std::vector<int> init_ids((size_t) kSlots * 4, -1);
    std::vector<float> init_rh((size_t) kSlots * 4, -99.0f);
    for (int b = 0; b < lanes; ++b) init_ids[(size_t) (4 + b) * 4] = parent_vals[(size_t) b];

    ck(cudaMalloc(&d_logits, logits.size() * sizeof(float)), "malloc topk logits");
    ck(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d topk logits");
    ck(cudaMalloc(&d_out_ids, init_ids.size() * sizeof(int)), "malloc topk ids");
    ck(cudaMemcpy(d_out_ids, init_ids.data(), init_ids.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d topk ids");
    ck(cudaMalloc(&d_out_rhat, init_rh.size() * sizeof(float)), "malloc topk rhat");
    ck(cudaMemcpy(d_out_rhat, init_rh.data(), init_rh.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d topk rhat");
    ck(cudaMalloc(&d_main_tok, sizeof(int)), "malloc main_tok");
    ck(cudaMalloc(&d_main_rhat, sizeof(float)), "malloc main_rhat");
    ck(cudaMalloc(&d_ref_tok, sizeof(int)), "malloc ref_tok");
    ck(cudaMalloc(&d_ref_rhat, sizeof(float)), "malloc ref_rhat");

    maya::ds4::DiceDraftTopkCfg cfg{};
    cfg.n = lanes;
    for (int b = 0; b < lanes; ++b) {
        cfg.slot[b] = b;
        cfg.parent_off[b] = (4 + b) * 4;
    }

    maya::ds4::dice_sample_draft_topk(d_logits, V, sp, alpha, sigma, cfg, d_out_ids, d_out_rhat, d_main_tok,
                                      d_main_rhat, nullptr);
    maya::ds4::dice_sample_draft(d_logits, 1, V, sp, alpha, sigma, d_ref_tok, d_ref_rhat, nullptr);
    ck(cudaDeviceSynchronize(), "sync draft topk");

    std::vector<int> gpu_ids(init_ids.size());
    std::vector<float> gpu_rh(init_rh.size());
    int gpu_mt = -99, gpu_rt = -99;
    float gpu_mr = -99.0f, gpu_rr = -99.0f;
    ck(cudaMemcpy(gpu_ids.data(), d_out_ids, gpu_ids.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h topk ids");
    ck(cudaMemcpy(gpu_rh.data(), d_out_rhat, gpu_rh.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h topk rhat");
    ck(cudaMemcpy(&gpu_mt, d_main_tok, sizeof(int), cudaMemcpyDeviceToHost), "d2h main_tok");
    ck(cudaMemcpy(&gpu_mr, d_main_rhat, sizeof(float), cudaMemcpyDeviceToHost), "d2h main_rhat");
    ck(cudaMemcpy(&gpu_rt, d_ref_tok, sizeof(int), cudaMemcpyDeviceToHost), "d2h ref_tok");
    ck(cudaMemcpy(&gpu_rr, d_ref_rhat, sizeof(float), cudaMemcpyDeviceToHost), "d2h ref_rhat");

    maya::spec::DiceFilterParams fp;
    fp.temperature = sp.greedy ? 0.0f : sp.temperature;
    fp.top_p = sp.top_p;
    fp.top_k = sp.top_k;
    fp.min_p = sp.min_p;
    fp.min_keep = sp.min_keep;
    fp.kmax = 64;

    for (int b = 0; b < lanes; ++b) {
        if (parent_vals[(size_t) b] < 0) {
            for (int r = 0; r < 4; ++r) {
                CHECK(gpu_ids[(size_t) b * 4 + r] == -1 && gpu_rh[(size_t) b * 4 + r] == 0.0f,
                      "%s inactive lane %d slot %d not cleared", name, b, r);
            }
            continue;
        }
        int cpu_ids[4];
        float cpu_rh[4];
        maya::spec::dice_draft_select_topk_host(logits.data() + (size_t) b * V, V, fp, alpha, sigma, sp.seed,
                                                sp.counter, 4, cpu_ids, cpu_rh);
        for (int r = 0; r < 4; ++r) {
            CHECK(gpu_ids[(size_t) b * 4 + r] == cpu_ids[r], "%s lane %d rank %d id mismatch: gpu=%d cpu=%d", name, b,
                  r, gpu_ids[(size_t) b * 4 + r], cpu_ids[r]);
            CHECK(std::fabs(gpu_rh[(size_t) b * 4 + r] - cpu_rh[r]) < 1e-5f,
                  "%s lane %d rank %d r_hat mismatch: gpu=%g cpu=%g", name, b, r, gpu_rh[(size_t) b * 4 + r],
                  cpu_rh[r]);
        }
        if (b == 0) {
            CHECK(gpu_mt == gpu_ids[0] && gpu_mt == gpu_rt, "%s lane 0 main_tok mismatch: %d vs %d vs %d", name,
                  gpu_mt, gpu_ids[0], gpu_rt);
            CHECK(std::fabs(gpu_mr - gpu_rh[0]) < 1e-6f && std::fabs(gpu_mr - gpu_rr) < 1e-6f,
                  "%s lane 0 main_rhat mismatch: %g vs %g vs %g", name, gpu_mr, gpu_rh[0], gpu_rr);
        }
    }

    cudaFree(d_logits);
    cudaFree(d_out_ids);
    cudaFree(d_out_rhat);
    cudaFree(d_main_tok);
    cudaFree(d_main_rhat);
    cudaFree(d_ref_tok);
    cudaFree(d_ref_rhat);
    std::printf("[PASS] GPU/CPU draft topk: %-27s (V=%d, lanes=%d)\n", name, V, lanes);
    return 0;
}

int test_markov_batch_out_parity() {
    const int V = 4096, R = 512;
    std::vector<float> base((size_t) V);
    for (int v = 0; v < V; ++v) base[(size_t) v] = -3.0f + 0.002f * (float) ((v * 29) % 3000);
    // BF16 E[V][R] (stored as uint16_t raw BF16 bits)
    std::vector<uint16_t> hE((size_t) V * R);
    for (size_t i = 0; i < hE.size(); ++i) {
        const float x = 0.05f * std::sin((float) (i % 997));
        uint32_t bits = 0;
        std::memcpy(&bits, &x, 4);
        hE[i] = (uint16_t) (bits >> 16);
    }
    // F16 H[V][R] and Q8_0 Hq[V][R/32 * 34]
    std::vector<uint16_t> hH((size_t) V * R);
    std::vector<uint8_t> hHq((size_t) V * (size_t) (R / 32) * 34);
    for (int v = 0; v < V; ++v) {
        for (int b = 0; b < R / 32; ++b) {
            uint8_t* blk = hHq.data() + ((size_t) v * (R / 32) + b) * 34;
            const uint16_t scale_f16 = 0x2c00u;  // 0.0625 in FP16
            std::memcpy(blk, &scale_f16, 2);
            for (int j = 0; j < 32; ++j) {
                const int c = b * 32 + j;
                const int8_t qv = (int8_t) (((v * 7 + c * 13) % 21) - 10);
                blk[2 + j] = (uint8_t) qv;
                // Simple exact FP16 values for F16 H: 0x3800 = 0.5, 0xb800 = -0.5, 0x3400 = 0.25
                const uint16_t f16_vals[4] = {0x3800u, 0xb800u, 0x3400u, 0xb400u};
                hH[(size_t) v * R + c] = f16_vals[(v + c) & 3];
            }
        }
    }

    const int pool_h[8] = {17, 1023, -1, 4095, 0, 0, 0, 0};
    float *d_base = nullptr, *d_dst = nullptr, *d_ref = nullptr;
    uint16_t *d_E = nullptr, *d_H = nullptr;
    uint8_t* d_Hq = nullptr;
    int* d_pool = nullptr;

    ck(cudaMalloc(&d_base, (size_t) V * sizeof(float)), "malloc mk base");
    ck(cudaMalloc(&d_dst, (size_t) 4 * V * sizeof(float)), "malloc mk dst");
    ck(cudaMalloc(&d_ref, (size_t) V * sizeof(float)), "malloc mk ref");
    ck(cudaMalloc(&d_E, hE.size() * sizeof(uint16_t)), "malloc mk E");
    ck(cudaMalloc(&d_H, hH.size() * sizeof(uint16_t)), "malloc mk H");
    ck(cudaMalloc(&d_Hq, hHq.size()), "malloc mk Hq");
    ck(cudaMalloc(&d_pool, sizeof(pool_h)), "malloc mk pool");

    ck(cudaMemcpy(d_base, base.data(), (size_t) V * sizeof(float), cudaMemcpyHostToDevice), "h2d base");
    ck(cudaMemcpy(d_E, hE.data(), hE.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d E");
    ck(cudaMemcpy(d_H, hH.data(), hH.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d H");
    ck(cudaMemcpy(d_Hq, hHq.data(), hHq.size(), cudaMemcpyHostToDevice), "h2d Hq");
    ck(cudaMemcpy(d_pool, pool_h, sizeof(pool_h), cudaMemcpyHostToDevice), "h2d pool");

    maya::ds4::MarkovBatchOff cfg{};
    cfg.n = 4;
    cfg.off[0] = 0;
    cfg.off[1] = 1;
    cfg.off[2] = 2;  // tok = -1 (inactive)
    cfg.off[3] = 3;

    // 1. F16 markov_add_batch_out bit-for-bit parity vs markov_add
    maya::ds4::markov_add_batch_out(d_base, d_dst, d_E, d_H, d_pool, cfg, V, R, nullptr);
    ck(cudaDeviceSynchronize(), "sync mk batch f16");
    std::vector<float> base_after((size_t) V), got((size_t) 4 * V), ref((size_t) V);
    ck(cudaMemcpy(base_after.data(), d_base, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost), "d2h base");
    CHECK(base_after == base, "markov_add_batch_out mutated base_logits!");
    ck(cudaMemcpy(got.data(), d_dst, (size_t) 4 * V * sizeof(float), cudaMemcpyDeviceToHost), "d2h mk dst f16");
    for (int b : {0, 1, 3}) {
        ck(cudaMemcpy(d_ref, d_base, (size_t) V * sizeof(float), cudaMemcpyDeviceToDevice), "d2d ref f16");
        maya::ds4::markov_add(d_ref, d_E, d_H, d_pool + b, V, R, nullptr);
        ck(cudaDeviceSynchronize(), "sync mk ref f16");
        ck(cudaMemcpy(ref.data(), d_ref, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref f16");
        for (int v = 0; v < V; ++v) {
            CHECK(got[(size_t) b * V + v] == ref[(size_t) v], "F16 markov batch lane %d v=%d mismatch: %g vs %g", b,
                  v, got[(size_t) b * V + v], ref[(size_t) v]);
        }
    }

    // 2. Q8_0 markov_add_q8_batch_out bit-for-bit parity vs markov_add_q8
    maya::ds4::markov_add_q8_batch_out(d_base, d_dst, d_E, d_Hq, d_pool, cfg, V, R, nullptr);
    ck(cudaDeviceSynchronize(), "sync mk batch q8");
    ck(cudaMemcpy(got.data(), d_dst, (size_t) 4 * V * sizeof(float), cudaMemcpyDeviceToHost), "d2h mk dst q8");
    for (int b : {0, 1, 3}) {
        ck(cudaMemcpy(d_ref, d_base, (size_t) V * sizeof(float), cudaMemcpyDeviceToDevice), "d2d ref q8");
        maya::ds4::markov_add_q8(d_ref, d_E, d_Hq, d_pool + b, V, R, nullptr);
        ck(cudaDeviceSynchronize(), "sync mk ref q8");
        ck(cudaMemcpy(ref.data(), d_ref, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref q8");
        for (int v = 0; v < V; ++v) {
            CHECK(got[(size_t) b * V + v] == ref[(size_t) v], "Q8 markov batch lane %d v=%d mismatch: %g vs %g", b, v,
                  got[(size_t) b * V + v], ref[(size_t) v]);
        }
    }

    cudaFree(d_base);
    cudaFree(d_dst);
    cudaFree(d_ref);
    cudaFree(d_E);
    cudaFree(d_H);
    cudaFree(d_Hq);
    cudaFree(d_pool);
    std::printf("[PASS] GPU bit-exact parity: markov_add_batch_out (F16 + Q8_0)\n");
    return 0;
}

// End-to-end GPU tree-vs-linear autoregressive equivalence: verifies sequential single-row
// dice_sample_verify produces the EXACT same token sequence as multi-branch dice_sample_verify_tree
// + dice_walk_tree_picks over 24 steps with active penalties + logit_bias + T>0.
int test_gpu_end_to_end_tree_vs_linear() {
    const int V = 2048;
    const int kSteps = 24;
    const int hlen = 8;

    auto make_logits = [&](const std::vector<int>& hist) {
        const int a = hist.empty() ? 0 : hist.back();
        const int b = hist.size() >= 2 ? hist[hist.size() - 2] : 0;
        std::vector<float> z((size_t) V, -6.0f);
        for (int r = 0; r < 32; ++r) {
            const int idx = (r * 59 + a * 11 + b * 7) % V;
            z[(size_t) idx] = 4.0f - 0.12f * (float) r;
        }
        return z;
    };

    std::vector<float> bias((size_t) V, 0.0f);
    bias[0] = -INFINITY;
    bias[59] = -INFINITY;

    maya::kernels::SamplerParams sp;
    sp.temperature = 0.9f;
    sp.top_p = 0.92f;
    sp.top_k = 32;
    sp.min_p = 0.02f;
    sp.seed = 0x55AA77BB11223344ull;
    sp.penalty_last_n = hlen;
    sp.penalty_repeat = 1.25f;
    sp.penalty_freq = 0.1f;
    sp.penalty_present = 0.2f;

    float *d_logits = nullptr, *d_bias = nullptr;
    int *d_hist = nullptr, *d_out = nullptr;
    ck(cudaMalloc(&d_logits, (size_t) 16 * V * sizeof(float)), "malloc e2e logits");
    ck(cudaMalloc(&d_bias, (size_t) V * sizeof(float)), "malloc e2e bias");
    ck(cudaMemcpy(d_bias, bias.data(), (size_t) V * sizeof(float), cudaMemcpyHostToDevice), "h2d e2e bias");
    ck(cudaMalloc(&d_hist, (size_t) 16 * hlen * sizeof(int)), "malloc e2e hist");
    ck(cudaMalloc(&d_out, (size_t) 16 * sizeof(int)), "malloc e2e out");
    sp.logit_bias = d_bias;

    auto fill_hist_row = [&](const std::vector<int>& h, int* dst) {
        const int take = std::min(hlen, (int) h.size());
        std::fill(dst, dst + (hlen - take), -1);
        std::copy(h.end() - take, h.end(), dst + (hlen - take));
    };

    // 1. Sequential linear GPU target picks
    std::vector<int> prompt = {11, 23, 5};
    std::vector<int> lin_seq;
    {
        std::vector<int> h = prompt;
        for (int t = 0; t < kSteps; ++t) {
            const auto z = make_logits(h);
            int hrow[hlen];
            fill_hist_row(h, hrow);
            ck(cudaMemcpy(d_logits, z.data(), (size_t) V * sizeof(float), cudaMemcpyHostToDevice), "h2d lin z");
            ck(cudaMemcpy(d_hist, hrow, (size_t) hlen * sizeof(int), cudaMemcpyHostToDevice), "h2d lin h");
            sp.counter = (uint64_t) t;
            maya::ds4::dice_sample_verify(d_logits, 1, V, d_hist, hlen, sp, d_out, nullptr);
            ck(cudaDeviceSynchronize(), "sync lin");
            int tok = -1;
            ck(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost), "d2h lin");
            lin_seq.push_back(tok);
            h.push_back(tok);
        }
    }

    // 2. Multi-branch GPU tree verification (mixing alt-branch wins, mid-branch stops, and adversarial rounds)
    std::vector<int> tree_seq;
    {
        std::vector<int> committed = prompt;
        int root_tok = committed.back();
        committed.pop_back();
        uint64_t ctr = 0;
        int rnd = 0;
        while ((int) tree_seq.size() < kSteps) {
            // Build a 9-node 3-branch tree: root -> {wrong0, lin_seq[ctr] (on even rounds) or wrong, wrong2} + depth-2 children
            int parents[9] = {-1, 0, 0, 0, 1, 2, 2, 3, 5};
            int depths[9] = {0, 1, 1, 1, 2, 2, 2, 2, 3};
            int tokens[9] = {
                root_tok,
                (lin_seq[ctr] + 7) % V,
                (rnd % 3 == 2) ? ((lin_seq[ctr] + 13) % V) : lin_seq[ctr],  // alt branch matches on 2/3 of rounds, all-reject on 1/3
                (lin_seq[ctr] + 19) % V,
                (lin_seq[ctr] + 29) % V,
                (ctr + 1 < (uint64_t) kSteps && rnd % 2 == 0) ? lin_seq[ctr + 1] : ((lin_seq[ctr] + 31) % V),
                (lin_seq[ctr] + 37) % V,
                (lin_seq[ctr] + 41) % V,
                (ctr + 2 < (uint64_t) kSteps) ? lin_seq[ctr + 2] : 1,
            };
            const int N = 9;
            std::vector<float> h_logits((size_t) N * V);
            std::vector<int> h_hist((size_t) N * hlen);
            maya::ds4::DiceTreeDepths td{};
            for (int u = 0; u < N; ++u) {
                td.depth[u] = depths[u];
                std::vector<int> nh = committed;
                std::vector<int> anc;
                for (int c = u; c >= 0; c = parents[c]) anc.push_back(tokens[c]);
                std::reverse(anc.begin(), anc.end());
                nh.insert(nh.end(), anc.begin(), anc.end());
                const auto z = make_logits(nh);
                std::memcpy(h_logits.data() + (size_t) u * V, z.data(), (size_t) V * sizeof(float));
                fill_hist_row(nh, h_hist.data() + (size_t) u * hlen);
            }
            ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice),
               "h2d e2e z");
            ck(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d e2e h");
            sp.counter = ctr;
            maya::ds4::dice_sample_verify_tree(d_logits, N, V, d_hist, hlen, sp, td, d_out, nullptr);
            ck(cudaDeviceSynchronize(), "sync e2e tree");
            int picks[9];
            ck(cudaMemcpy(picks, d_out, (size_t) N * sizeof(int), cudaMemcpyDeviceToHost), "d2h e2e picks");

            int pnodes[9];
            int next_tok = -1;
            const int rem = kSteps - (int) tree_seq.size();
            const int plen = maya::spec::dice_walk_tree_picks(parents, tokens, N, picks, std::min(3, rem - 1), pnodes,
                                                              next_tok);
            committed.push_back(root_tok);
            for (int i = 1; i < plen; ++i) {
                const int tk = tokens[pnodes[i]];
                CHECK(tk == lin_seq[ctr], "GPU e2e accepted mismatch at %llu: got %d want %d",
                      (unsigned long long) ctr, tk, lin_seq[ctr]);
                tree_seq.push_back(tk);
                committed.push_back(tk);
                ++ctr;
            }
            CHECK(next_tok == lin_seq[ctr], "GPU e2e bonus mismatch at %llu: got %d want %d",
                  (unsigned long long) ctr, next_tok, lin_seq[ctr]);
            tree_seq.push_back(next_tok);
            root_tok = next_tok;
            ++ctr;
            ++rnd;
        }
    }
    CHECK(tree_seq == lin_seq, "GPU e2e tree sequence diverged from linear");

    cudaFree(d_logits);
    cudaFree(d_bias);
    cudaFree(d_hist);
    cudaFree(d_out);
    std::printf("[PASS] GPU end-to-end 24-step tree vs linear exact equivalence (penalties + logit_bias)\n");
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

        // 1b. Depth-indexed tree verify (shared sibling depths [0, 1, 1, 1, 2, 2]) at V = 248,320.
        const std::vector<int> depths = {0, 1, 1, 1, 2, 2};
        if (test_tree_verify_gpu("deepseek_248k_tree_T1", V, T, logits, {}, {}, 0, sp, depths) != 0) return 1;

        // 1c. Batched top-4 draft kernel parity (3 active + 1 inactive lane) at V = 248,320.
        std::vector<float> logits4(logits.begin(), logits.begin() + (size_t) 4 * V);
        if (test_draft_topk_gpu("deepseek_248k_topk_T1", V, 4, logits4, sp, 1.40f, 1.0f, {10, 20, -1, 40}) != 0)
            return 1;
        maya::kernels::SamplerParams sp_k1 = sp;
        sp_k1.top_k = 1;
        if (test_draft_topk_gpu("deepseek_248k_topk_k1", V, 2, std::vector<float>(logits.begin(), logits.begin() + (size_t) 2 * V),
                                sp_k1, 1.40f, 1.0f, {10, 20}) != 0)
            return 1;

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
        if (test_tree_verify_gpu("deepseek_248k_tree_pen_bias", V, T, logits, bias, hist, hlen, sp, depths) != 0)
            return 1;
        if (test_draft_topk_gpu("deepseek_248k_topk_topp", V, 4, logits4, sp, 1.35f, 0.75f, {5, 6, 7, 8}) != 0)
            return 1;

        // 3. T=0 greedy parity with penalties + bias on 248k vocab.
        sp.temperature = 0.0f;
        sp.greedy = true;
        if (test_case("deepseek_248k_T0_greedy", V, T, logits, bias, hist, hlen, sp, 1.0f, 1.0f) != 0) return 1;
        if (test_tree_verify_gpu("deepseek_248k_tree_T0", V, T, logits, bias, hist, hlen, sp, depths) != 0) return 1;
        if (test_draft_topk_gpu("deepseek_248k_topk_T0", V, 4, logits4, sp, 1.0f, 1.0f, {1, 2, 3, -1}) != 0) return 1;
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
        if (test_tree_verify_gpu("flat_ties_tree_radix", V, T, logits, {}, {}, 0, sp, {0, 1, 1, 2}) != 0) return 1;
    }

    // 5. Batched non-destructive Markov bias (F16 + Q8_0) bit-exact parity.
    if (test_markov_batch_out_parity() != 0) return 1;

    // 6. End-to-end multi-step GPU tree vs linear exact equivalence.
    if (test_gpu_end_to_end_tree_vs_linear() != 0) return 1;

    std::printf("ALL ds4_dice_gpu_test CHECKS PASSED.\n");
    return 0;
}
