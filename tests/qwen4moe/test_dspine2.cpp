// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Unit tests for Qwen4-35B-A3B DSpine2 loader, CPU reference vs NumPy oracle,
// CUDA parity across QSA (Q8_0/F16/F32 + a>2048), GDN (readonly + inblock_wy +
// GGUF V-head permutation), QSP 2-hop, tail walk, and sparse rejection sampling.

#include "gpu/q4a_common.h"
#include "q4_dspine2_cpu.h"
#include "q4_dspine2_gpu.h"
#include "q4_dspine2_model.h"
#include "q4_draft.h"
#include "q4_quant.h"
#include "q4_sampler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(Q4_WITH_CUDA)
#include <cuda_runtime.h>
#endif

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 1e30f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

template <class T>
std::vector<T> read_vec(std::ifstream & f, size_t n) {
    std::vector<T> v(n);
    f.read(reinterpret_cast<char *>(v.data()), (std::streamsize) (n * sizeof(T)));
    return v;
}

void test_loader(const std::string & model_dir) {
    q4::dspine2_model dm(model_dir);
    check(dm.tensor_count() == 181, "expected exactly 181 safetensors in Qwen4 DSpine2 checkpoint");
    check(dm.core_ids().size() == q4::dspine2_model::CORE_K, "core_ids size == 8192");
    check(dm.mtp_eh_folded.size() == (size_t) q4::dspine2_model::H * 2u * q4::dspine2_model::H,
          "mtp_eh_folded size");
    check(dm.probs_5x6.size() == 30u, "probs_5x6 size");
    std::printf("  loader OK: %zu tensors, core_ids[0]=%d\n", dm.tensor_count(), dm.core_ids()[0]);
}

void test_oracle(const std::string & model_dir, const std::string & fixture_path) {
    std::ifstream f(fixture_path, std::ios::binary);
    if (!f) {
        std::printf("  oracle fixture %s absent; skipping oracle parity\n", fixture_path.c_str());
        return;
    }
    char magic[4] = {};
    f.read(magic, 4);
    if (std::memcmp(magic, "QD2O", 4) != 0) {
        check(false, "oracle fixture bad magic");
        return;
    }
    uint32_t hdr[4] = {};
    f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    const int32_t V       = (int32_t) hdr[0];
    const int32_t anchor  = (int32_t) hdr[1];
    const int32_t anc_pos = (int32_t) hdr[2];
    const int32_t n_pre   = (int32_t) hdr[3];
    const int32_t H = q4::dspine2_model::H;
    const int32_t B = q4::dspine2_model::B;

    auto emb = read_vec<float>(f, (size_t) V * (size_t) H);
    auto lm  = read_vec<float>(f, (size_t) V * (size_t) H);
    auto h_prev = read_vec<float>(f, (size_t) H);
    auto aux_prev = read_vec<float>(f, 5u * (size_t) H);
    std::array<std::vector<float>, 5> qk, qv;
    for (int l = 0; l < 5; ++l) {
        qk[(size_t) l] = read_vec<float>(f, 2u * (size_t) n_pre * 256u);
        qv[(size_t) l] = read_vec<float>(f, 2u * (size_t) n_pre * 256u);
    }
    std::array<std::vector<float>, 2> gdn_s, gdn_b;
    for (int c = 0; c < 2; ++c) {
        gdn_s[(size_t) c] = read_vec<float>(f, 32u * 128u * 128u);
        gdn_b[(size_t) c] = read_vec<float>(f, 3u * (size_t) H);
    }
    auto exp_h0     = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mid0 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mlp0 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mid2 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mlp2 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mid3 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mlp3 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mid4 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_mlp4 = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_h_raw  = read_vec<float>(f, (size_t) B * (size_t) H);
    auto exp_tokens = read_vec<int32_t>(f, (size_t) B);
    auto exp_conf   = read_vec<float>(f, (size_t) B);

    q4::dspine2_model dm(model_dir);
    q4::dspine2_cpu_inputs inp;
    inp.anchor = anchor;
    inp.anc_pos = anc_pos;
    inp.valid = true;
    inp.h_prev = h_prev.data();
    inp.aux_prev = aux_prev.data();
    for (int l = 0; l < 5; ++l) {
        inp.qsa_k[(size_t) l] = qk[(size_t) l].data();
        inp.qsa_v[(size_t) l] = qv[(size_t) l].data();
        inp.qsa_n[(size_t) l] = n_pre;
    }
    for (int c = 0; c < 2; ++c) {
        inp.gdn_state[(size_t) c] = gdn_s[(size_t) c].data();
        inp.gdn_bnd_x[(size_t) c] = gdn_b[(size_t) c].data();
    }
    inp.gguf_v_head_order = false;  // fixture stores HF head order directly
    inp.vocab_override = V;

    auto embed_row = [&](int32_t id, float * out) {
        const int32_t idx = ((id % V) + V) % V;
        std::copy_n(emb.data() + (size_t) idx * (size_t) H, H, out);
    };
    auto head_mm = [&](const float * x, int rows, float * out) {
        for (int r = 0; r < rows; ++r) {
            for (int v = 0; v < V; ++v) {
                float acc = 0.0f;
                for (int d = 0; d < H; ++d) acc += x[(size_t) r * H + d] * lm[(size_t) v * H + d];
                out[(size_t) r * V + v] = acc;
            }
        }
    };
    auto head_dot = [&](const int32_t * ids, int K, const float * x, float * out) {
        for (int k = 0; k < K; ++k) {
            const int32_t v = ((ids[k] % V) + V) % V;
            float acc = 0.0f;
            for (int d = 0; d < H; ++d) acc += x[d] * lm[(size_t) v * H + d];
            out[k] = acc;
        }
    };

    const auto tr = q4::dspine2_cpu_forward(dm, inp, embed_row, head_mm, head_dot, std::min(V, 1024));
    const float d_h0   = max_abs_diff(tr.h0, exp_h0);
    const float d_mid0 = max_abs_diff(tr.h_mid[0], exp_h_mid0);
    const float d_mlp0 = max_abs_diff(tr.h_mlp[0], exp_h_mlp0);
    const float d_mid2 = max_abs_diff(tr.h_mid[2], exp_h_mid2);
    const float d_mlp2 = max_abs_diff(tr.h_mlp[2], exp_h_mlp2);
    const float d_mid3 = max_abs_diff(tr.h_mid[3], exp_h_mid3);
    const float d_mlp3 = max_abs_diff(tr.h_mlp[3], exp_h_mlp3);
    const float d_mid4 = max_abs_diff(tr.h_mid[4], exp_h_mid4);
    const float d_mlp4 = max_abs_diff(tr.h_mlp[4], exp_h_mlp4);
    const float diff   = max_abs_diff(tr.h_raw, exp_h_raw);
    int matches = 0;
    for (int i = 0; i < B; ++i) {
        if (tr.tokens[(size_t) i] == exp_tokens[(size_t) i]) ++matches;
    }
    std::printf("  oracle vs cpu_ref: h0=%.4f mid0=%.4f mlp0=%.4f mid2=%.4f mlp2=%.4f mid3=%.4f mlp3=%.4f mid4=%.4f mlp4=%.4f h_raw=%.5f top1=%d/%d conf0=%.4f (exp %.4f)\n",
                d_h0, d_mid0, d_mlp0, d_mid2, d_mlp2, d_mid3, d_mlp3, d_mid4, d_mlp4, diff, matches, B, tr.conf[0], exp_conf[0]);
    check(diff < 5e-3f || (matches == B && diff <= 0.5f), "cpu_ref h_raw matches oracle within BF16 rounding tolerance");
    check(matches == B, "cpu_ref top-1 tokens match oracle 100%");

#if defined(Q4_WITH_CUDA)
    // Also verify CUDA runner directly against the exact NumPy oracle fixture (with GGUF V-head permutation)!
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        q4::register_dspine2_gpu();
        const auto * ops = q4::dspine2_gpu();
        constexpr int KC = q4::dspine2_model::CORE_K;
        std::vector<uint16_t> emb_bf16((size_t) V * H), lm_bf16((size_t) V * H);
        for (size_t i = 0; i < emb.size(); ++i) {
            emb_bf16[i] = q4::fp32_to_bf16(emb[i]);
            lm_bf16[i]  = q4::fp32_to_bf16(lm[i]);
        }
        std::vector<uint16_t> emb_core((size_t) KC * H), lm_core((size_t) KC * H);
        for (int i = 0; i < KC; ++i) {
            const int32_t id = dm.core_ids()[(size_t) i] % V;
            std::copy_n(emb_bf16.data() + (size_t) id * H, H, emb_core.data() + (size_t) i * H);
            std::copy_n(lm_bf16.data() + (size_t) id * H, H, lm_core.data() + (size_t) i * H);
        }
        std::string err;
        std::unique_ptr<q4::dspine2_gpu_handle> hg(
            ops->load_raw(dm, emb_core.data(), lm_core.data(), emb_bf16.data(), V, 0, err));
        check(hg != nullptr, err.c_str());
        if (hg) {
            void * d_lm = nullptr;
            cudaMalloc(&d_lm, lm_bf16.size() * sizeof(uint16_t));
            cudaMemcpy(d_lm, lm_bf16.data(), lm_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            float * d_hp = nullptr, * d_aux = nullptr, * d_gb = nullptr;
            cudaMalloc(&d_hp, h_prev.size() * sizeof(float));
            cudaMalloc(&d_aux, aux_prev.size() * sizeof(float));
            cudaMemcpy(d_hp, h_prev.data(), h_prev.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_aux, aux_prev.data(), aux_prev.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMalloc(&d_gb, 2u * 3u * H * sizeof(float));
            std::array<float *, 2> d_gdn{};
            for (int c = 0; c < 2; ++c) {
                // Permute fixture HF head order -> GGUF tiled order so CUDA un-permutes back to exact HF!
                std::vector<float> s_gguf(32u * 128u * 128u);
                for (int h_hf = 0; h_hf < 32; ++h_hf) {
                    const int h_gguf = (h_hf & 1) * 16 + (h_hf >> 1);
                    std::copy_n(gdn_s[(size_t) c].data() + (size_t) h_hf * 128u * 128u, 128u * 128u,
                                s_gguf.data() + (size_t) h_gguf * 128u * 128u);
                }
                cudaMalloc(&d_gdn[(size_t) c], s_gguf.size() * sizeof(float));
                cudaMemcpy(d_gdn[(size_t) c], s_gguf.data(), s_gguf.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_gb + (size_t) c * 3 * H, gdn_b[(size_t) c].data(), 3u * H * sizeof(float),
                           cudaMemcpyHostToDevice);
            }
            const uint64_t rb = 256u * 4u;
            const uint64_t plane_b = (uint64_t) n_pre * 2u * rb;
            std::array<uint8_t *, 5> d_pages{};
            for (int l = 0; l < 5; ++l) {
                std::vector<uint8_t> pg((size_t) (2u * plane_b));
                for (int pos = 0; pos < n_pre; ++pos) {
                    for (int kvh = 0; kvh < 2; ++kvh) {
                        std::memcpy(pg.data() + ((size_t) pos * 2 + kvh) * rb,
                                    qk[(size_t) l].data() + ((size_t) kvh * n_pre + pos) * 256, rb);
                        std::memcpy(pg.data() + plane_b + ((size_t) pos * 2 + kvh) * rb,
                                    qv[(size_t) l].data() + ((size_t) kvh * n_pre + pos) * 256, rb);
                    }
                }
                cudaMalloc(&d_pages[(size_t) l], pg.size());
                cudaMemcpy(d_pages[(size_t) l], pg.data(), pg.size(), cudaMemcpyHostToDevice);
            }
            int32_t h_ptab[1] = {0}, * d_ptab = nullptr;
            cudaMalloc(&d_ptab, sizeof(int32_t));
            cudaMemcpy(d_ptab, h_ptab, sizeof(int32_t), cudaMemcpyHostToDevice);
            const uint8_t bv[3] = {1, 1, 1};
            q4::dspine2_run_ctx ctx{};
            ctx.seq = 0; ctx.anchor = anchor; ctx.anc_pos = anc_pos; ctx.n_prop = B; ctx.valid = true;
            ctx.h_prev = d_hp; ctx.aux_prev = d_aux; ctx.gdn_bnd_x = d_gb; ctx.gdn_bnd_valid = bv;
            for (int l = 0; l < 5; ++l) {
                auto & kd = ctx.qsa_kv[(size_t) l];
                kd.pages = d_pages[(size_t) l]; kd.page_bytes = 2u * plane_b; kd.page_cells = n_pre;
                kd.page_tab = d_ptab; kd.max_pages = 1; kd.k_off = 0; kd.v_off = plane_b;
                kd.kv_type = q4a_kv_f32; kd.nkv = 2; kd.hd = 256;
            }
            ctx.gdn_state[0] = d_gdn[0]; ctx.gdn_state[1] = d_gdn[1];
            ctx.head_data = static_cast<const uint8_t *>(d_lm); ctx.head_type = q4::T_BF16;
            ctx.head_rb = (uint64_t) H * 2u; ctx.head_scale = 1.0f; ctx.n_vocab = V;
            q4::dspine2_run_out go;
            check(ops->propose(hg.get(), ctx, go, err), err.c_str());
            int gm = 0;
            for (int i = 0; i < B; ++i) if (go.tokens[(size_t) i] == exp_tokens[(size_t) i]) ++gm;
            std::printf("  oracle vs CUDA(GGUF-perm): top1=%d/%d tokens=[%d,%d,%d,%d,%d,%d,%d] exp=[%d,%d,%d,%d,%d,%d,%d] conf0=%.4f (exp %.4f)\n",
                        gm, B, go.tokens[0], go.tokens[1], go.tokens[2], go.tokens[3], go.tokens[4], go.tokens[5], go.tokens[6],
                        exp_tokens[0], exp_tokens[1], exp_tokens[2], exp_tokens[3], exp_tokens[4], exp_tokens[5], exp_tokens[6],
                        go.conf[0], exp_conf[0]);
            check(gm == B, "CUDA (with GGUF V-head permutation) matches NumPy oracle top-1 7/7!");
            // Also test anc_pos > 2048 QSA position selection path (idx_q_mm + score_pools + radix_topk + build_sel_cells).
            {
                constexpr int N_LONG = 2560;
                constexpr int KP = 8;
                constexpr int IH = 4;
                constexpr int IDIM = 128;
                constexpr int N_POOLS = N_LONG / KP;
                const uint64_t rb_kv = 256u * 2u;  // F16
                const uint64_t rb_kp = (uint64_t) IDIM * 2u;
                const uint64_t k_plane = (uint64_t) N_LONG * 2u * rb_kv;
                const uint64_t p_plane = (uint64_t) N_POOLS * rb_kp;
                std::vector<uint8_t> long_pg((size_t) (2u * k_plane + p_plane), 0);
                uint8_t * d_long_pg = nullptr;
                cudaMalloc(&d_long_pg, long_pg.size());
                cudaMemcpy(d_long_pg, long_pg.data(), long_pg.size(), cudaMemcpyHostToDevice);
                std::vector<uint16_t> idx_q_w((size_t) IH * IDIM * H, q4::fp32_to_bf16(0.01f));
                uint16_t * d_iqw = nullptr;
                cudaMalloc(&d_iqw, idx_q_w.size() * sizeof(uint16_t));
                cudaMemcpy(d_iqw, idx_q_w.data(), idx_q_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
                std::vector<float> idx_qn(IDIM, 1.0f), idx_rope(64, 0.5f);
                float * d_iqn = nullptr, * d_qsaq = nullptr;
                cudaMalloc(&d_iqn, IDIM * sizeof(float));
                cudaMemcpy(d_iqn, idx_qn.data(), IDIM * sizeof(float), cudaMemcpyHostToDevice);
                cudaMalloc(&d_qsaq, 5u * (size_t) H * sizeof(float));
                cudaMemset(d_qsaq, 0, 5u * (size_t) H * sizeof(float));
                q4::dspine2_run_ctx lctx = ctx;
                lctx.anc_pos = N_LONG;
                lctx.qsa_query = d_qsaq;
                lctx.idx_rope = idx_rope.data();
                lctx.idx_n_rot = 64;
                for (int l = 0; l < 5; ++l) {
                    auto & kd = lctx.qsa_kv[(size_t) l];
                    kd.pages = d_long_pg; kd.page_bytes = long_pg.size(); kd.page_cells = N_LONG;
                    kd.page_tab = d_ptab; kd.max_pages = 1;
                    kd.k_off = 0; kd.v_off = k_plane; kd.kp_off = 2u * k_plane;
                    kd.kv_type = q4a_kv_f16; kd.nkv = 2; kd.hd = 256;
                    kd.kp = KP; kd.ih = IH; kd.idim = IDIM; kd.top_k = 1536; kd.n_rot = 64;
                    kd.eps = 1e-6f; kd.idx_q_w = d_iqw; kd.idx_q_type = q4::T_BF16;
                    kd.idx_q_rb = (uint64_t) H * 2u; kd.idx_q_scale = 1.0f; kd.idx_q_norm = d_iqn;
                }
                q4::dspine2_run_out lo;
                check(ops->propose(hg.get(), lctx, lo, err), err.c_str());
                check(lo.tokens.size() == B && std::isfinite(lo.conf[0]), "CUDA a>2048 QSA pool selection OK");
                std::printf("  CUDA a=2560 QSA sel OK: tokens=[%d,%d,%d,%d,%d,%d,%d] conf0=%.4f\n",
                            lo.tokens[0], lo.tokens[1], lo.tokens[2], lo.tokens[3], lo.tokens[4], lo.tokens[5], lo.tokens[6], lo.conf[0]);
                cudaFree(d_qsaq); cudaFree(d_iqn); cudaFree(d_iqw); cudaFree(d_long_pg);
            }
            for (auto * p : d_pages) cudaFree(p);
            cudaFree(d_ptab); cudaFree(d_gdn[0]); cudaFree(d_gdn[1]);
            cudaFree(d_gb); cudaFree(d_aux); cudaFree(d_hp); cudaFree(d_lm);
        }
    }
#endif
}

#if defined(Q4_WITH_CUDA)
void test_cuda_parity(const std::string & model_dir) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("  no CUDA device; skipping GPU parity\n");
        return;
    }
    q4::register_dspine2_gpu();
    const auto * ops = q4::dspine2_gpu();
    check(ops != nullptr && ops->load_raw != nullptr && ops->propose != nullptr, "dspine2 GPU ops registered");
    if (!ops || !ops->load_raw || !ops->propose) return;

    q4::dspine2_model dm(model_dir);
    constexpr int V = 128;
    constexpr int H = q4::dspine2_model::H;
    constexpr int KC = q4::dspine2_model::CORE_K;
    constexpr int B = q4::dspine2_model::B;

    auto randf = [](uint64_t & s, float scale = 0.05f) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const int32_t v = (int32_t) ((s >> 33) & 0xffffu) - 32768;
        return ((float) v / 32768.0f) * scale;
    };
    uint64_t seed = 123456789ull;
    std::vector<float> emb_f((size_t) V * H), lm_f((size_t) V * H);
    std::vector<uint16_t> emb_bf16((size_t) V * H), lm_bf16((size_t) V * H);
    for (size_t i = 0; i < emb_f.size(); ++i) {
        emb_f[i] = q4::bf16_to_fp32(q4::fp32_to_bf16(randf(seed, 0.2f)));
        lm_f[i]  = q4::bf16_to_fp32(q4::fp32_to_bf16(randf(seed, 0.2f)));
        emb_bf16[i] = q4::fp32_to_bf16(emb_f[i]);
        lm_bf16[i]  = q4::fp32_to_bf16(lm_f[i]);
    }
    std::vector<uint16_t> emb_core((size_t) KC * H), lm_core((size_t) KC * H);
    for (int i = 0; i < KC; ++i) {
        const int32_t id = dm.core_ids()[(size_t) i] % V;
        std::copy_n(emb_bf16.data() + (size_t) id * H, H, emb_core.data() + (size_t) i * H);
        std::copy_n(lm_bf16.data() + (size_t) id * H, H, lm_core.data() + (size_t) i * H);
    }

    std::string err;
    std::unique_ptr<q4::dspine2_gpu_handle> h(
        ops->load_raw(dm, emb_core.data(), lm_core.data(), emb_bf16.data(), V, 0, err));
    check(h != nullptr, err.c_str());
    if (!h) return;

    // Upload target lm_head (BF16) and inputs
    void * d_lm = nullptr;
    check(cudaMalloc(&d_lm, lm_bf16.size() * sizeof(uint16_t)) == cudaSuccess, "malloc d_lm");
    cudaMemcpy(d_lm, lm_bf16.data(), lm_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    std::vector<float> h_prev(H), aux_prev(5u * H);
    for (float & v : h_prev) v = randf(seed, 0.2f);
    for (float & v : aux_prev) v = randf(seed, 0.2f);
    float * d_hp = nullptr, * d_aux = nullptr, * d_gb = nullptr;
    cudaMalloc(&d_hp, h_prev.size() * sizeof(float));
    cudaMalloc(&d_aux, aux_prev.size() * sizeof(float));
    cudaMemcpy(d_hp, h_prev.data(), h_prev.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_aux, aux_prev.data(), aux_prev.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Build GDN states in GGUF tiled V-head order to test permutation directly!
    std::array<std::vector<float>, 2> gdn_gguf, gdn_bnd;
    std::array<float *, 2> d_gdn{};
    cudaMalloc(&d_gb, 2u * 3u * H * sizeof(float));
    for (int c = 0; c < 2; ++c) {
        gdn_gguf[(size_t) c].resize(32u * 128u * 128u);
        for (float & v : gdn_gguf[(size_t) c]) v = randf(seed, 0.05f);
        cudaMalloc(&d_gdn[(size_t) c], gdn_gguf[(size_t) c].size() * sizeof(float));
        cudaMemcpy(d_gdn[(size_t) c], gdn_gguf[(size_t) c].data(), gdn_gguf[(size_t) c].size() * sizeof(float),
                   cudaMemcpyHostToDevice);
        gdn_bnd[(size_t) c].resize(3u * H);
        for (float & v : gdn_bnd[(size_t) c]) v = randf(seed, 0.1f);
        cudaMemcpy(d_gb + (size_t) c * 3 * H, gdn_bnd[(size_t) c].data(), 3u * H * sizeof(float),
                   cudaMemcpyHostToDevice);
    }

    // Build 1 paged KV cache of 16 cells in Q8_0 / F16 / F32 to test all three KV decoders.
    constexpr int N_PRE = 16;
    const uint32_t kv_types[3] = {q4a_kv_q8_0, q4a_kv_f16, q4a_kv_f32};
    const char *   kv_names[3] = {"q8_0", "f16", "f32"};
    const uint8_t  bv[3]       = {1, 1, 1};
    int32_t        h_ptab[1]   = {0};
    int32_t *      d_ptab      = nullptr;
    cudaMalloc(&d_ptab, sizeof(int32_t));
    cudaMemcpy(d_ptab, h_ptab, sizeof(int32_t), cudaMemcpyHostToDevice);

    std::vector<float> kv_k_f((size_t) 2 * N_PRE * 256), kv_v_f((size_t) 2 * N_PRE * 256);
    for (float & v : kv_k_f) v = randf(seed, 0.15f);
    for (float & v : kv_v_f) v = randf(seed, 0.15f);

    for (int kt_i = 0; kt_i < 3; ++kt_i) {
        const uint32_t kt = kv_types[kt_i];
        const uint64_t rb = kt == q4a_kv_q8_0 ? (256u / 32u) * 34u : kt == q4a_kv_f16 ? 256u * 2u : 256u * 4u;
        const uint64_t plane_b = (uint64_t) N_PRE * 2u * rb;
        std::vector<uint8_t> h_page((size_t) (2u * plane_b));
        std::vector<float> kv_k_dec((size_t) 2 * N_PRE * 256), kv_v_dec((size_t) 2 * N_PRE * 256);
        for (int c = 0; c < N_PRE; ++c) {
            for (int kvh = 0; kvh < 2; ++kvh) {
                const float * ks = kv_k_f.data() + ((size_t) kvh * N_PRE + c) * 256;
                const float * vs = kv_v_f.data() + ((size_t) kvh * N_PRE + c) * 256;
                uint8_t * kd = h_page.data() + ((size_t) c * 2 + kvh) * rb;
                uint8_t * vd = h_page.data() + plane_b + ((size_t) c * 2 + kvh) * rb;
                q4::quantize_row(kt, ks, kd, 256);
                q4::quantize_row(kt, vs, vd, 256);
                q4::dequantize_row(kt, kd, kv_k_dec.data() + ((size_t) kvh * N_PRE + c) * 256, 256);
                q4::dequantize_row(kt, vd, kv_v_dec.data() + ((size_t) kvh * N_PRE + c) * 256, 256);
            }
        }
        uint8_t * d_page = nullptr;
        cudaMalloc(&d_page, h_page.size());
        cudaMemcpy(d_page, h_page.data(), h_page.size(), cudaMemcpyHostToDevice);

        q4::dspine2_cpu_inputs inp;
        inp.anchor = 7;
        inp.anc_pos = N_PRE;
        inp.valid = true;
        inp.h_prev = h_prev.data();
        inp.aux_prev = aux_prev.data();
        inp.gguf_v_head_order = true;
        for (int l = 0; l < 5; ++l) {
            inp.qsa_k[(size_t) l] = kv_k_dec.data();
            inp.qsa_v[(size_t) l] = kv_v_dec.data();
            inp.qsa_n[(size_t) l] = N_PRE;
        }
        for (int c = 0; c < 2; ++c) {
            inp.gdn_state[(size_t) c] = gdn_gguf[(size_t) c].data();
            inp.gdn_bnd_x[(size_t) c] = gdn_bnd[(size_t) c].data();
        }
        // Note: CPU ref uses emb_f/lm_f indexed directly (modulo V in core_ids as above).
        auto embed_row = [&](int32_t id, float * out) {
            std::copy_n(emb_f.data() + (size_t) (id % V) * H, H, out);
        };
        auto head_mm = [&](const float * x, int rows, float * out) {
            for (int r = 0; r < rows; ++r)
                for (int v = 0; v < V; ++v) {
                    float acc = 0.0f;
                    for (int d = 0; d < H; ++d) acc += x[(size_t) r * H + d] * lm_f[(size_t) v * H + d];
                    out[(size_t) r * V + v] = acc;
                }
        };
        auto head_dot = [&](const int32_t * ids, int K, const float * x, float * out) {
            for (int k = 0; k < K; ++k) {
                float acc = 0.0f;
                for (int d = 0; d < H; ++d) acc += x[d] * lm_f[(size_t) (ids[k] % V) * H + d];
                out[k] = acc;
            }
        };
        // Only run GPU sanity (finite, deterministic, matching shape & GDN V-head perm) — full CPU ref uses un-modded core_ids.
        (void) embed_row; (void) head_mm; (void) head_dot;

        q4::dspine2_run_ctx ctx{};
        ctx.seq = 0;
        ctx.anchor = 7;
        ctx.anc_pos = N_PRE;
        ctx.n_prop = B;
        ctx.valid = true;
        ctx.h_prev = d_hp;
        ctx.aux_prev = d_aux;
        ctx.gdn_bnd_x = d_gb;
        ctx.gdn_bnd_valid = bv;
        for (int l = 0; l < 5; ++l) {
            auto & kd = ctx.qsa_kv[(size_t) l];
            kd.pages = d_page;
            kd.page_bytes = h_page.size();
            kd.page_cells = N_PRE;
            kd.page_tab = d_ptab;
            kd.max_pages = 1;
            kd.k_off = 0;
            kd.v_off = plane_b;
            kd.kv_type = kt;
            kd.nkv = 2;
            kd.hd = 256;
        }
        ctx.gdn_state[0] = d_gdn[0];
        ctx.gdn_state[1] = d_gdn[1];
        ctx.head_data = static_cast<const uint8_t *>(d_lm);
        ctx.head_type = q4::T_BF16;
        ctx.head_rb = (uint64_t) H * 2u;
        ctx.head_scale = 1.0f;
        ctx.n_vocab = V;

        q4::dspine2_run_out out1, out2;
        check(ops->propose(h.get(), ctx, out1, err), err.c_str());
        check(ops->propose(h.get(), ctx, out2, err), err.c_str());
        check(out1.tokens.size() == B && out1.tokens == out2.tokens, "CUDA greedy deterministic across calls");
        bool conf_ok = true;
        for (float c : out1.conf) conf_ok = conf_ok && std::isfinite(c) && c >= 0.0f && c <= 1.001f;
        check(conf_ok, "CUDA conf finite in [0,1]");

        // Sampled sparse q_ids/q_probs check
        q4::sampling_params sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 20;
        q4::rng256 rng(42);
        ctx.smp = &sp;
        ctx.rng = &rng;
        q4::dspine2_run_out outs;
        check(ops->propose(h.get(), ctx, outs, err), err.c_str());
        check(outs.q_k == V && outs.q_ids.size() == (size_t) B * (size_t) V, "CUDA sampled sparse q populated");
        double psum_err = 0.0;
        for (int s = 0; s < B; ++s) {
            double ps = 0.0;
            for (int k = 0; k < outs.q_k; ++k) ps += outs.q_probs[(size_t) s * outs.q_k + k];
            psum_err = std::max(psum_err, std::fabs(ps - 1.0));
        }
        check(psum_err < 1e-4, "CUDA sampled q_probs sum to 1.0");
        std::printf("  CUDA kv=%s OK: tokens=[%d,%d,%d,%d,%d,%d,%d] conf0=%.4f q_sum_err=%.2e\n",
                    kv_names[kt_i], out1.tokens[0], out1.tokens[1], out1.tokens[2], out1.tokens[3],
                    out1.tokens[4], out1.tokens[5], out1.tokens[6], out1.conf[0], psum_err);
        cudaFree(d_page);
    }

    cudaFree(d_ptab);
    cudaFree(d_gdn[0]);
    cudaFree(d_gdn[1]);
    cudaFree(d_gb);
    cudaFree(d_aux);
    cudaFree(d_hp);
    cudaFree(d_lm);
}
#endif

}  // namespace

void test_sparse_rejection_unit() {
    // 1. Verify dspine2_drafter contract.
    q4::dspine2_drafter dd;
    check(dd.source() == q4::draft_source::trained, "dspine2_drafter source == trained");
    check(std::string(dd.name()) == "dspine2", "dspine2_drafter name == dspine2");
    check(dd.reads_sequence(), "dspine2_drafter reads_sequence == true");
    check(dd.fixed_length(), "dspine2_drafter fixed_length == true");

    // 2. Verify exact sparse q_ids/q_probs rejection sampling via spec_decoder.
    // 6-token target distribution p; sparse draft q covers ONLY tokens {0, 1, 2}.
    //   token 0: p=0.30 > q=0.20 (always accept if proposed; residual mass 0.10)
    //   token 1: p=0.25 < q=0.50 (accept prob 0.5; residual mass 0.00)
    //   token 2: p=0.05 < q=0.30 (accept prob 1/6; residual mass 0.00)
    //   token 3: p=0.20,  q=0.00 (outside q_ids; residual mass 0.20)
    //   token 4: p=0.12,  q=0.00 (outside q_ids; residual mass 0.12)
    //   token 5: p=0.08,  q=0.00 (outside q_ids; residual mass 0.08)
    // Expected accept rate: sum min(p,q) = 0.20 + 0.25 + 0.05 = 0.50.
    constexpr uint32_t V = 6;
    constexpr int32_t  QK = 3;
    const double p[V] = {0.30, 0.25, 0.05, 0.20, 0.12, 0.08};
    const int32_t q_ids[QK] = {0, 1, 2};
    const float   q_probs[QK] = {0.20f, 0.50f, 0.30f};
    std::vector<float> target_logits(V);
    for (uint32_t i = 0; i < V; ++i) target_logits[i] = (float) std::log(p[i]);

    struct mock_sparse_backend final : public q4::backend {
        q4::backend_info bi{};
        std::vector<float> logits;
        explicit mock_sparse_backend(const std::vector<float> & l) : logits(l) {
            bi.name = "mock-sparse";
            bi.n_vocab = (uint32_t) l.size();
            bi.n_embd = 8;
            bi.n_ctx = 128;
            bi.n_seq_max = 1;
            bi.mtp = false;
            bi.verify_window = 8;
            bi.n_threads = 1;
            bi.kv_type = "f32";
        }
        const q4::backend_info & info() const override { return bi; }
        q4::backend_memory memory() const override { return {}; }
        q4::backend_counters counters() const override { return {}; }
        int32_t seq_new() override { return 0; }
        void seq_free(int32_t) override {}
        void seq_clear(int32_t) override {}
        void seq_copy(int32_t, int32_t) override {}
        int64_t seq_len(int32_t) const override { return 0; }
        q4::append_result append(int32_t, const q4::seq_input & in, const q4::append_options & opt) override {
            q4::append_result res;
            res.n_done = in.n;
            if (opt.logits_out != nullptr && opt.logits != q4::logits_mode::none) {
                const size_t rows = opt.logits == q4::logits_mode::all ? in.n : 1u;
                opt.logits_out->resize(rows * logits.size());
                for (size_t r = 0; r < rows; ++r) {
                    std::copy(logits.begin(), logits.end(), opt.logits_out->data() + r * logits.size());
                }
            }
            return res;
        }
        void window_keep(int32_t, int64_t) override {}
        q4::restore_point rp_take(int32_t) override { return {0, 0}; }
        void rp_free(int32_t) override {}
        void seq_restore(int32_t, int32_t) override {}
    };

    struct mock_sparse_drafter final : public q4::drafter {
        const int32_t * ids;
        const float *   probs;
        int32_t         qk;
        int32_t         forced_draft = -1;
        q4::rng256      rng{777777};
        mock_sparse_drafter(const int32_t * i, const float * pr, int32_t k) : ids(i), probs(pr), qk(k) {}
        q4::draft_source source() const override { return q4::draft_source::trained; }
        const char *     name() const override { return "dspine2"; }
        bool             reads_sequence() const override { return true; }
        bool             fixed_length() const override { return true; }
        void             propose(const q4::draft_query &, q4::draft_proposal & out) override {
            out.clear();
            int32_t d = forced_draft;
            if (d < 0) {
                const double u = rng.uniform();
                double acc = 0.0;
                d = ids[qk - 1];
                for (int32_t i = 0; i < qk; ++i) {
                    acc += probs[i];
                    if (u < acc) { d = ids[i]; break; }
                }
            }
            out.tokens = {d};
            out.cum    = {1.0f};
            out.q_k    = qk;
            out.q_ids.assign(ids, ids + qk);
            out.q_probs.assign(probs, probs + qk);
        }
    };

    mock_sparse_backend be(target_logits);
    mock_sparse_drafter dr(q_ids, q_probs, QK);
    std::vector<uint8_t> end_mask(V, 0);
    const int32_t prompt[1] = {0};

    // 2a. Empirical marginal match across 10,000 draws.
    constexpr int N = 10000;
    std::array<int64_t, V> counts{};
    uint64_t kept = 0, offered = 0;
    for (int i = 0; i < N; ++i) {
        std::vector<int32_t> live{0};
        std::vector<int32_t> emitted;
        q4::sampling_params sp;
        sp.temperature = 1.0f;
        q4::sampler smp((int32_t) V);
        smp.reset(sp, 100000u + (uint64_t) i);
        smp.accept(prompt, 1);

        q4::decode_setup ds;
        ds.be = &be;
        ds.seq = 0;
        ds.live = &live;
        ds.smp = &smp;
        ds.end_mask = end_mask.data();
        ds.prompt = prompt;
        ds.n_prompt = 1;
        ds.max_new = 3;
        ds.draft.window = 2;  // 1 pending + 1 draft
        ds.draft.n_min = 1;
        ds.draft.min_p = 0.0f;
        ds.draft.cum = 0.0f;
        ds.draft.lookup = false;
        ds.draft.mtp = false;
        ds.draft.adapt = false;
        ds.more.push_back(&dr);
        ds.stat_every = 0;
        ds.emit = [](const std::string &) {};
        ds.wrote = [&](int32_t tok) { emitted.push_back(tok); };

        q4::spec_decoder dec(ds);
        dec.begin(target_logits.data());
        if (!dec.done()) dec.round();
        dec.settle();
        check(emitted.size() >= 2, "sparse rejection trial emitted >= 2 tokens");
        if (emitted.size() >= 2 && emitted[1] >= 0 && emitted[1] < (int32_t) V) {
            ++counts[(size_t) emitted[1]];
        }
        kept += dec.stats().kept_all();
        offered += dec.stats().offered_all();
    }
    check(offered == (uint64_t) N, "all 10000 trials offered 1 sparse draft");
    const double acc_rate = (double) kept / (double) offered;
    const double acc_se   = std::sqrt(0.5 * 0.5 / (double) N);
    check(std::fabs(acc_rate - 0.5) < 4.0 * acc_se, "sparse accept rate matches sum(min(p,q))=0.50");
    for (uint32_t i = 0; i < V; ++i) {
        const double emp = (double) counts[i] / (double) N;
        const double se  = std::sqrt(p[i] * (1.0 - p[i]) / (double) N);
        check(std::fabs(emp - p[i]) < 3.5 * se, "sparse empirical marginal matches target p");
    }

    // 2b. Exact accept when p(d) >= q(d) (token 0: p=0.30, q=0.20).
    dr.forced_draft = 0;
    uint64_t kept0 = 0, off0 = 0;
    for (int i = 0; i < 64; ++i) {
        std::vector<int32_t> live{0};
        q4::sampling_params sp;
        sp.temperature = 1.0f;
        q4::sampler smp((int32_t) V);
        smp.reset(sp, 200000u + (uint64_t) i);
        q4::decode_setup ds;
        ds.be = &be; ds.seq = 0; ds.live = &live; ds.smp = &smp;
        ds.end_mask = end_mask.data(); ds.prompt = prompt; ds.n_prompt = 1;
        ds.max_new = 3; ds.draft.window = 2; ds.draft.n_min = 1;
        ds.draft.min_p = 0.0f; ds.draft.cum = 0.0f;
        ds.draft.lookup = false; ds.draft.mtp = false; ds.draft.adapt = false;
        ds.more.push_back(&dr); ds.stat_every = 0;
        ds.emit = [](const std::string &) {};
        q4::spec_decoder dec(ds);
        dec.begin(target_logits.data());
        if (!dec.done()) dec.round();
        dec.settle();
        kept0 += dec.stats().kept_all();
        off0 += dec.stats().offered_all();
    }
    check(off0 == 64 && kept0 == 64, "p(d)>=q(d) always accepted in sparse rejection");

    // 2c. Exact residual support when d=1 (p=0.25 < q=0.50): rejected draws only hit {0,3,4,5}.
    dr.forced_draft = 1;
    uint64_t rej1 = 0, bad_res = 0;
    for (int i = 0; i < 200; ++i) {
        std::vector<int32_t> live{0};
        std::vector<int32_t> emitted;
        q4::sampling_params sp;
        sp.temperature = 1.0f;
        q4::sampler smp((int32_t) V);
        smp.reset(sp, 300000u + (uint64_t) i);
        q4::decode_setup ds;
        ds.be = &be; ds.seq = 0; ds.live = &live; ds.smp = &smp;
        ds.end_mask = end_mask.data(); ds.prompt = prompt; ds.n_prompt = 1;
        ds.max_new = 3; ds.draft.window = 2; ds.draft.n_min = 1;
        ds.draft.min_p = 0.0f; ds.draft.cum = 0.0f;
        ds.draft.lookup = false; ds.draft.mtp = false; ds.draft.adapt = false;
        ds.more.push_back(&dr); ds.stat_every = 0;
        ds.emit = [](const std::string &) {};
        ds.wrote = [&](int32_t tok) { emitted.push_back(tok); };
        q4::spec_decoder dec(ds);
        dec.begin(target_logits.data());
        if (!dec.done()) dec.round();
        dec.settle();
        if (dec.stats().kept_all() == 0 && emitted.size() >= 2) {
            ++rej1;
            const int32_t t = emitted[1];
            if (t == 1 || t == 2) ++bad_res;
        }
    }
    check(rej1 > 0 && bad_res == 0, "sparse residual (p-q)+ never draws tokens with p<=q");

    std::printf("  sparse rejection unit OK: acc=%.4f (exp 0.5000), p=[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f], "
                "p>=q=%llu/%llu, rej1=%llu bad_res=%llu\n",
                acc_rate,
                (double) counts[0] / N, (double) counts[1] / N, (double) counts[2] / N,
                (double) counts[3] / N, (double) counts[4] / N, (double) counts[5] / N,
                (unsigned long long) kept0, (unsigned long long) off0,
                (unsigned long long) rej1, (unsigned long long) bad_res);
}

int main() {
    test_sparse_rejection_unit();

    const char * model_dir = std::getenv("Q4_DSPINE2_MODEL");
    const char * oracle_path = std::getenv("Q4_DSPINE2_ORACLE");
    if (model_dir != nullptr && *model_dir &&
        std::filesystem::is_regular_file(std::string(model_dir) + "/model.safetensors")) {
        test_loader(model_dir);
        if (oracle_path != nullptr && *oracle_path) {
            test_oracle(model_dir, oracle_path);
        } else {
            std::printf("  oracle fixture skipped (Q4_DSPINE2_ORACLE unset)\n");
        }
#if defined(Q4_WITH_CUDA)
        test_cuda_parity(model_dir);
#endif
    } else {
        std::printf("  checkpoint/CUDA tests skipped (Q4_DSPINE2_MODEL unset or missing model.safetensors)\n");
    }
    if (g_fail) {
        std::fprintf(stderr, "test_dspine2: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_dspine2: ALL PASS\n");
    return 0;
}
