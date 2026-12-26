// src/spec/dice_sampler.hpp - Lossless DICE (Draw-Informed Candidate Selection, arXiv:2611.27891)
//
// Core mathematical guarantee (Appendix B, Proposition 1):
//   Let g_j(v) = -ln(-ln(u_j(v))) be independent standard Gumbel(0, 1) variates indexed deterministically
//   by (request_seed, absolute_position j, vocab_id v) via counter-based Philox 4x32-10.
//   At each logical position j, let S_j be the exact target survivor set after the engine's filter chain
//   (logit_bias -> penalties -> top_k -> top_p -> min_p) with filtered target logits z_j(v).
//   The target reference sequence is defined via the Gumbel-max trick (Eq. 2 / Eq. 14):
//
//       y*_j = argmax_{v in S_j} { z_j(v) + T * g_j(v) }   (T > 0),   argmax_{v in S_j} z_j(v)   (T <= 0).
//
//   By the Gumbel-max theorem (Maddison et al. 2014), Pr(y*_j = v | y*_{<j}) = softmax_{S_j}(z_j / T)[v]
//   EXACTLY (and exact greedy parity at T = 0).  Verifying a draft chain or tree by accepting each draft token
//   x_i iff x_i == y*_{counter + i} (and emitting y*_{counter + m} at the first mismatch m, or y*_{counter + n}
//   as the bonus token when all n drafts match) produces the EXACT sequence y* pathwise for EVERY realization
//   of {g_j} and ANY drafting rule conditioned on {g_j}.  Therefore the marginal and joint output distribution
//   is provably 100% lossless with zero bias.
//
// Draw-informed candidate selection (Section 3.1, Eq. 3-4, Algorithm 1):
//   Given draft logits d_x and pre-sampled verification perturbations g_{|x|+1}:
//
//       r_hat_x(v) = softmax_v( (alpha * d_x(v) + T * g_{|x|+1}(v)) / sigma ),
//       w_hat(empty) = 1,   w_hat(x v) = w_hat(x) * r_hat_x(v).
//
//   For single-chain drafting (DSpark), the draw-informed candidate is argmax_v { alpha * d_x(v) + T * g_{|x|+1}(v) }
//   with local draw-conditioned confidence r_hat_x(v*).  For draft trees (budget N), nodes are expanded and pruned
//   by cumulative path score w_hat(x).  Parameters (alpha, sigma) default to (1, 1) and can be calibrated via
//   concave MLE (Appendix A, Eq. 13).
#pragma once

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define MAYA_DICE_HD __host__ __device__
#else
#define MAYA_DICE_HD
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

namespace maya::spec {

// Domain-separation tags for counter-based Philox 4x32-10 streams (Section 3.3).
constexpr uint64_t kDiceSeedMix = 0xD1CE5A177F4A7C15ull;
constexpr uint32_t kDiceGumbelStream = 0xD1CE0001u;
constexpr uint32_t kDiceDraftStream = 0xD1CE0002u;
constexpr uint32_t kDiceAcceptStream = 0xD1CE0003u;
constexpr uint32_t kDiceResidStream = 0xD1CE0004u;

struct DiceConfig {
    bool enabled = false;        // DS4_DICE=1 (default off)
    float alpha = 1.0f;          // DS4_DICE_ALPHA (default 1.0, must be > 0)
    float sigma = 1.0f;          // DS4_DICE_SIGMA (default 1.0, must be > 0)
    bool use_dice_conf = false;  // DS4_DICE_CONF=1|2: use draw-informed r_hat as draft confidence (default off)
    int conf_mode = 0;           // 0=off, 1=solo+multi, 2=solo-only

    bool solo_dice_conf() const { return conf_mode >= 1; }
    bool multi_dice_conf() const { return conf_mode == 1; }
};

inline DiceConfig dice_parse(const char* enabled_s, const char* alpha_s, const char* sigma_s,
                             const char* conf_s = nullptr) {
    DiceConfig cfg;
    if (enabled_s != nullptr && std::atoi(enabled_s) != 0) cfg.enabled = true;
    if (alpha_s != nullptr) {
        const float v = std::strtof(alpha_s, nullptr);
        if (std::isfinite(v) && v > 0.0f) cfg.alpha = v;
    }
    if (sigma_s != nullptr) {
        const float v = std::strtof(sigma_s, nullptr);
        if (std::isfinite(v) && v > 1e-6f) cfg.sigma = v;
    }
    if (conf_s != nullptr) {
        const int cm = std::atoi(conf_s);
        if (cm != 0) {
            cfg.conf_mode = (cm == 2) ? 2 : 1;
            cfg.use_dice_conf = true;
        }
    }
    return cfg;
}

inline DiceConfig dice_parse_env() {
    auto get = [](const char* k) -> const char* {
        if (const char* v = std::getenv(k)) return v;
        return nullptr;
    };
    return dice_parse(get("DS4_DICE"), get("DS4_DICE_ALPHA"), get("DS4_DICE_SIGMA"), get("DS4_DICE_CONF"));
}

// Standard Philox 4x32-10 (Salmon et al. 2011), portable and bit-identical across CPU and GPU.
MAYA_DICE_HD inline void philox4x32_10(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0,
                                       uint32_t k1) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) M0 * (uint64_t) c0;
        const uint64_t p1 = (uint64_t) M1 * (uint64_t) c2;
        const uint32_t hi0 = (uint32_t) (p0 >> 32);
        const uint32_t lo0 = (uint32_t) p0;
        const uint32_t hi1 = (uint32_t) (p1 >> 32);
        const uint32_t lo1 = (uint32_t) p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
}

// 53-bit midpoint uniform strictly in (0, 1): [2^-54, 1 - 2^-54]. Never 0 or 1, so -log(-log(u)) is always finite.
MAYA_DICE_HD inline double dice_uniform(uint64_t seed, uint64_t abs_pos, uint32_t vocab_id,
                                        uint32_t stream_tag = kDiceGumbelStream) {
    uint32_t c0 = (uint32_t) abs_pos;
    uint32_t c1 = (uint32_t) (abs_pos >> 32);
    uint32_t c2 = vocab_id;
    uint32_t c3 = stream_tag;
    const uint64_t key = seed ^ kDiceSeedMix;
    const uint32_t k0 = (uint32_t) key;
    const uint32_t k1 = (uint32_t) (key >> 32);
    philox4x32_10(c0, c1, c2, c3, k0, k1);
    const uint64_t bits53 = ((uint64_t) (c0 >> 5) << 26) | (uint64_t) (c1 >> 6);
    return ((double) bits53 + 0.5) * (1.0 / 9007199254740992.0);
}

// Standard Gumbel(0, 1) variate indexed by (request_seed, absolute_position, vocab_id).
MAYA_DICE_HD inline double dice_gumbel(uint64_t seed, uint64_t abs_pos, int vocab_id) {
    const double u = dice_uniform(seed, abs_pos, (uint32_t) vocab_id, kDiceGumbelStream);
    return -log(-log(u));
}

// Penalties matching llama.cpp / src/kernels/cuda/sampler.cu exactly.
MAYA_DICE_HD inline float dice_apply_penalties(float logit, int count, float repeat, float freq, float present) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= repeat;
    else logit /= repeat;
    logit -= (float) count * freq + present;
    return logit;
}

// Select exact target token y* from a filtered survivor shortlist (ids[0..n_keep-1], logits[0..n_keep-1]).
// At temperature <= 0.0f, returns exact greedy argmax (smallest token id wins ties).
// At temperature > 0.0f, returns argmax_i { (logits[i] - mx) + T * g(seed, abs_pos, ids[i]) } (Eq. 2).
// Non-finite logits (e.g., -inf from logit_bias banning) have zero probability and are skipped unless all are non-finite.
MAYA_DICE_HD inline int dice_select_target_from_shortlist(const int* ids, const float* logits, int n_keep,
                                                          float temperature, uint64_t seed, uint64_t abs_pos) {
    if (n_keep <= 0) return 0;
    float mx = -INFINITY;
    bool any_finite = false;
    int greedy_id = ids[0];
    float greedy_v = -INFINITY;
    for (int i = 0; i < n_keep; ++i) {
        const float lv = logits[i];
        const int id = ids[i];
        if (isfinite(lv)) {
            if (!any_finite || lv > greedy_v || (lv == greedy_v && id < greedy_id)) {
                greedy_v = lv;
                greedy_id = id;
                mx = lv;
                any_finite = true;
            }
        }
    }
    if (!any_finite) {
        int low = ids[0];
        for (int i = 1; i < n_keep; ++i)
            if (ids[i] < low) low = ids[i];
        return low;
    }
    if (temperature <= 0.0f) return greedy_id;
    const double temp = (double) temperature;
    double best_sc = -INFINITY;
    int best_id = greedy_id;
    bool have = false;
    for (int i = 0; i < n_keep; ++i) {
        const float lv = logits[i];
        if (!isfinite(lv)) continue;
        const int id = ids[i];
        const double sc = ((double) lv - (double) mx) + temp * dice_gumbel(seed, abs_pos, id);
        if (!have || sc > best_sc || (sc == best_sc && id < best_id)) {
            best_sc = sc;
            best_id = id;
            have = true;
        }
    }
    return best_id;
}

// Select DICE draw-informed draft candidate from a filtered shortlist (Eq. 3):
//   sc[i] = (alpha * (logits[i] - mx) + T * g(seed, abs_pos, ids[i])) / sigma
// Optionally outputs r_hat_out = softmax(sc)[best], the draw-informed acceptance score.
// At temperature <= 0.0f, reduces identically to greedy argmax (r_hat_out = 1.0f if requested).
MAYA_DICE_HD inline int dice_select_draft_from_shortlist(const int* ids, const float* logits, int n_keep,
                                                         float temperature, float alpha, float sigma, uint64_t seed,
                                                         uint64_t abs_pos, float* r_hat_out = nullptr) {
    if (n_keep <= 0) {
        if (r_hat_out != nullptr) *r_hat_out = 0.0f;
        return 0;
    }
    float mx = -INFINITY;
    bool any_finite = false;
    int greedy_id = ids[0];
    float greedy_v = -INFINITY;
    for (int i = 0; i < n_keep; ++i) {
        const float lv = logits[i];
        const int id = ids[i];
        if (isfinite(lv)) {
            if (!any_finite || lv > greedy_v || (lv == greedy_v && id < greedy_id)) {
                greedy_v = lv;
                greedy_id = id;
                mx = lv;
                any_finite = true;
            }
        }
    }
    if (!any_finite) {
        int low = ids[0];
        for (int i = 1; i < n_keep; ++i)
            if (ids[i] < low) low = ids[i];
        if (r_hat_out != nullptr) *r_hat_out = 1.0f / (float) n_keep;
        return low;
    }
    if (temperature <= 0.0f) {
        if (r_hat_out != nullptr) *r_hat_out = 1.0f;
        return greedy_id;
    }
    const double a = alpha > 0.0f ? (double) alpha : 1.0;
    const double inv_sig = sigma > 1e-6f ? (1.0 / (double) sigma) : 1.0;
    const double temp = (double) temperature;
    // Pass 1: argmax of (alpha * (logits[i] - mx) + T * g_i) / sigma.
    double best_sc = -INFINITY;
    int best_id = greedy_id;
    bool have = false;
    for (int i = 0; i < n_keep; ++i) {
        const float lv = logits[i];
        if (!isfinite(lv)) continue;
        const int id = ids[i];
        const double sc = (a * ((double) lv - (double) mx) + temp * dice_gumbel(seed, abs_pos, id)) * inv_sig;
        if (!have || sc > best_sc || (sc == best_sc && id < best_id)) {
            best_sc = sc;
            best_id = id;
            have = true;
        }
    }
    if (r_hat_out != nullptr) {
        double denom = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            const float lv = logits[i];
            if (!isfinite(lv)) continue;
            const int id = ids[i];
            const double sc = (a * ((double) lv - (double) mx) + temp * dice_gumbel(seed, abs_pos, id)) * inv_sig;
            denom += exp(sc - best_sc);
        }
        *r_hat_out = denom > 0.0 ? (float) (1.0 / denom) : 0.0f;
    }
    return best_id;
}

// Select top-K (1 <= k_out <= 4) DICE draw-informed draft candidates and their softmax posterior
// probabilities r_hat from a filtered shortlist (Eq. 3):
//   sc[i] = (alpha * (logits[i] - mx) + T * g(seed, abs_pos, ids[i])) / sigma
// Guarantees out_ids[0] and out_rhat[0] are bit-identical to dice_select_draft_from_shortlist.
// Unused slots (when fewer than k_out finite survivors exist) are set to id = -1, r_hat = 0.0f.
// At temperature <= 0.0f, returns top-K finite survivors by raw logit (ties -> smaller id), with r_hat = {1, 0, ...}.
MAYA_DICE_HD inline int dice_select_draft_topk_from_shortlist(const int* ids, const float* logits, int n_keep,
                                                              float temperature, float alpha, float sigma,
                                                              uint64_t seed, uint64_t abs_pos, int k_out,
                                                              int* out_ids, float* out_rhat) {
    constexpr int kMaxOut = 4;
    if (k_out > kMaxOut) k_out = kMaxOut;
    for (int r = 0; r < k_out; ++r) {
        out_ids[r] = -1;
        if (out_rhat != nullptr) out_rhat[r] = 0.0f;
    }
    if (n_keep <= 0 || k_out <= 0) return 0;

    float mx = -INFINITY;
    bool any_finite = false;
    int greedy_id = ids[0];
    float greedy_v = -INFINITY;
    for (int i = 0; i < n_keep; ++i) {
        const float lv = logits[i];
        const int id = ids[i];
        if (isfinite(lv)) {
            if (!any_finite || lv > greedy_v || (lv == greedy_v && id < greedy_id)) {
                greedy_v = lv;
                greedy_id = id;
                mx = lv;
                any_finite = true;
            }
        }
    }
    if (!any_finite) {
        int low = ids[0];
        for (int i = 1; i < n_keep; ++i)
            if (ids[i] < low) low = ids[i];
        out_ids[0] = low;
        if (out_rhat != nullptr) out_rhat[0] = 1.0f / (float) n_keep;
        return 1;
    }
    if (temperature <= 0.0f) {
        float top_v[kMaxOut];
        int top_id[kMaxOut];
        int found = 0;
        for (int i = 0; i < n_keep; ++i) {
            const float lv = logits[i];
            if (!isfinite(lv)) continue;
            const int id = ids[i];
            int pos = found;
            while (pos > 0 && (lv > top_v[pos - 1] || (lv == top_v[pos - 1] && id < top_id[pos - 1]))) --pos;
            if (pos < k_out) {
                const int lim = found < k_out ? found : (k_out - 1);
                for (int j = lim; j > pos; --j) {
                    top_v[j] = top_v[j - 1];
                    top_id[j] = top_id[j - 1];
                }
                top_v[pos] = lv;
                top_id[pos] = id;
                if (found < k_out) ++found;
            }
        }
        for (int r = 0; r < found; ++r) {
            out_ids[r] = top_id[r];
            if (out_rhat != nullptr) out_rhat[r] = (r == 0) ? 1.0f : 0.0f;
        }
        return found;
    }

    const double a = alpha > 0.0f ? (double) alpha : 1.0;
    const double inv_sig = sigma > 1e-6f ? (1.0 / (double) sigma) : 1.0;
    const double temp = (double) temperature;

    double top_sc[kMaxOut];
    int top_id[kMaxOut];
    int found = 0;
    double sc_cache[64];
    const bool use_cache = n_keep <= 64;
    for (int i = 0; i < n_keep; ++i) {
        const float lv = logits[i];
        if (!isfinite(lv)) {
            if (use_cache) sc_cache[i] = -INFINITY;
            continue;
        }
        const int id = ids[i];
        const double sc = (a * ((double) lv - (double) mx) + temp * dice_gumbel(seed, abs_pos, id)) * inv_sig;
        if (use_cache) sc_cache[i] = sc;
        int pos = found;
        while (pos > 0 && (sc > top_sc[pos - 1] || (sc == top_sc[pos - 1] && id < top_id[pos - 1]))) --pos;
        if (pos < k_out) {
            const int lim = found < k_out ? found : (k_out - 1);
            for (int j = lim; j > pos; --j) {
                top_sc[j] = top_sc[j - 1];
                top_id[j] = top_id[j - 1];
            }
            top_sc[pos] = sc;
            top_id[pos] = id;
            if (found < k_out) ++found;
        }
    }
    if (found <= 0) {
        out_ids[0] = greedy_id;
        if (out_rhat != nullptr) out_rhat[0] = 0.0f;
        return 1;
    }
    if (out_rhat != nullptr) {
        double denom = 0.0;
        const double best_sc = top_sc[0];
        for (int i = 0; i < n_keep; ++i) {
            const float lv = logits[i];
            if (!isfinite(lv)) continue;
            const double sc =
                use_cache ? sc_cache[i]
                          : (a * ((double) lv - (double) mx) + temp * dice_gumbel(seed, abs_pos, ids[i])) * inv_sig;
            denom += exp(sc - best_sc);
        }
        for (int r = 0; r < found; ++r) {
            out_ids[r] = top_id[r];
            out_rhat[r] = denom > 0.0 ? (float) ((r == 0 ? 1.0 : exp(top_sc[r] - best_sc)) / denom) : 0.0f;
        }
    } else {
        for (int r = 0; r < found; ++r) out_ids[r] = top_id[r];
    }
    return found;
}

// Deterministic Proposition 1 tree walk over precomputed per-node target picks `picks[0..n_nodes-1]`
// (where `picks[u]` was sampled with exact ancestor history and `abs_pos = counter + depth[u]`).
// Nodes must be topologically ordered (`parent[u] < u`, root `0` has `parent[0] = -1`).
// Appends the winning node indices `[0, node_1, ..., node_m]` into `path_nodes` (returns `path_len = m + 1`,
// where `m <= max_depth` is the number of accepted draft tokens) and writes the exact bonus/correction token
// to `next_token`.
MAYA_DICE_HD inline int dice_walk_tree_picks(const int* parents, const int* tokens, int n_nodes, const int* picks,
                                             int max_depth, int* path_nodes, int& next_token) {
    if (n_nodes <= 0) {
        next_token = 0;
        return 0;
    }
    int path_len = 0;
    path_nodes[path_len++] = 0;
    int cur = 0;
    for (;;) {
        const int tgt = picks[cur];
        if (path_len - 1 >= max_depth) {
            next_token = tgt;
            break;
        }
        int hit = -1;
        for (int ch = cur + 1; ch < n_nodes; ++ch) {
            if (parents[ch] == cur && tokens[ch] == tgt) {
                hit = ch;
                break;
            }
        }
        if (hit < 0) {
            next_token = tgt;
            break;
        }
        path_nodes[path_len++] = hit;
        cur = hit;
    }
    return path_len;
}

// -----------------------------------------------------------------------------
// Host reference implementation: filtering, chain/tree DICE, MLE calibration,
// and baseline speculative sampling references (for tests and verification).
// -----------------------------------------------------------------------------

struct DiceFilterParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;             // 0 = disabled (full vocab if kmax == 0, else kmax)
    float min_p = 0.0f;
    int min_keep = 1;
    int kmax = 0;              // 0 = no cap (exact full vocab); 64 = match sampler.cu KMAX
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    const float* logit_bias = nullptr;
    const int* history = nullptr;
    int history_len = 0;
};

// Apply llama.cpp / maya-ds4 filter order: logit_bias -> penalties -> top_k -> top_p -> min_p.
// Returns survivor ids and penalized logits in descending logit order (ties -> smaller id).
inline void dice_filter_shortlist_host(const float* logits, int n_vocab, const DiceFilterParams& p,
                                       std::vector<int>& sel_ids, std::vector<float>& sel_logit) {
    sel_ids.clear();
    sel_logit.clear();
    if (n_vocab <= 0) return;

    const int* hrow = nullptr;
    int hlen = 0;
    if (p.history != nullptr && p.history_len > 0 && p.penalty_last_n > 0) {
        hlen = std::min(p.penalty_last_n, p.history_len);
        hrow = p.history + (p.history_len - hlen);
    }
    std::vector<int> counts;
    if (hlen > 0) {
        counts.assign((size_t) n_vocab, 0);
        for (int i = 0; i < hlen; ++i)
            if (hrow[i] >= 0 && hrow[i] < n_vocab) ++counts[(size_t) hrow[i]];
    }

    std::vector<float> scores((size_t) n_vocab);
    for (int v = 0; v < n_vocab; ++v) {
        float s = p.logit_bias != nullptr ? logits[v] + p.logit_bias[v] : logits[v];
        if (hlen > 0 && counts[(size_t) v] > 0)
            s = dice_apply_penalties(s, counts[(size_t) v], p.penalty_repeat, p.penalty_freq, p.penalty_present);
        scores[(size_t) v] = s;
    }

    int k = n_vocab;
    if (p.kmax > 0) {
        k = (p.top_k > 0 && p.top_k < p.kmax) ? p.top_k : p.kmax;
    } else if (p.top_k > 0) {
        k = p.top_k;
    }
    if (k > n_vocab) k = n_vocab;

    // Fast path: full-vocab unfiltered (top_k off, top_p >= 1, min_p <= 0, kmax == 0).
    if (k == n_vocab && p.top_p >= 1.0f && p.min_p <= 0.0f) {
        sel_ids.resize((size_t) n_vocab);
        sel_logit = std::move(scores);
        std::iota(sel_ids.begin(), sel_ids.end(), 0);
        return;
    }

    std::vector<int> idx((size_t) n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int a, int b) {
        const float sa = scores[(size_t) a];
        const float sb = scores[(size_t) b];
        const bool na = std::isnan(sa);
        const bool nb = std::isnan(sb);
        if (na != nb) return nb;  // NaN always sorts last
        if (sa != sb) return sa > sb;
        return a < b;
    };
    if (k < n_vocab) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp);
        idx.resize((size_t) k);
    }
    std::sort(idx.begin(), idx.end(), cmp);

    sel_ids.resize((size_t) k);
    sel_logit.resize((size_t) k);
    for (int i = 0; i < k; ++i) {
        sel_ids[(size_t) i] = idx[(size_t) i];
        sel_logit[(size_t) i] = scores[(size_t) idx[(size_t) i]];
    }

    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel_logit[(size_t) i]);

    if (p.top_p < 1.0f && std::isfinite(mx)) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sel_logit[(size_t) i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sel_logit[(size_t) i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) {
                cut = i + 1;
                break;
            }
        }
        const int mk = std::min(p.min_keep, k);
        if (cut < mk) cut = mk;
        n_keep = cut;
    }

    if (p.min_p > 0.0f && std::isfinite(sel_logit[0])) {
        const float thresh = sel_logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i) {
            if (sel_logit[(size_t) i] < thresh) {
                n_keep = std::max(1, i);
                break;
            }
        }
    }

    sel_ids.resize((size_t) n_keep);
    sel_logit.resize((size_t) n_keep);
}

// Exact target probability distribution on the filtered shortlist (for tests & baselines).
inline void dice_target_probs_host(const float* logits, int n_vocab, const DiceFilterParams& p,
                                   std::vector<double>& probs) {
    probs.assign((size_t) n_vocab, 0.0);
    if (n_vocab <= 0) return;
    std::vector<int> ids;
    std::vector<float> lgs;
    dice_filter_shortlist_host(logits, n_vocab, p, ids, lgs);
    if (ids.empty()) return;
    if (p.temperature <= 0.0f) {
        const int pick = dice_select_target_from_shortlist(ids.data(), lgs.data(), (int) ids.size(), 0.0f, 0, 0);
        probs[(size_t) pick] = 1.0;
        return;
    }
    const double inv_t = 1.0 / (double) p.temperature;
    double smx = -std::numeric_limits<double>::infinity();
    for (float lv : lgs)
        if (std::isfinite(lv)) smx = std::max(smx, (double) lv * inv_t);
    if (!std::isfinite(smx)) {
        probs[(size_t) ids[0]] = 1.0;
        return;
    }
    double sum = 0.0;
    for (float lv : lgs)
        if (std::isfinite(lv)) sum += std::exp((double) lv * inv_t - smx);
    for (size_t i = 0; i < ids.size(); ++i)
        if (std::isfinite(lgs[i])) probs[(size_t) ids[i]] = std::exp((double) lgs[i] * inv_t - smx) / sum;
}

// Exact target sample y* at (seed, abs_pos) using Gumbel-max (Eq. 2).
inline int dice_target_sample_host(const float* logits, int n_vocab, const DiceFilterParams& p, uint64_t seed,
                                   uint64_t abs_pos) {
    if (p.temperature <= 0.0f) {
        // Greedy path directly over full vocab (matching sampler_greedy_kernel).
        DiceFilterParams gp = p;
        gp.top_k = 0;
        gp.top_p = 1.0f;
        gp.min_p = 0.0f;
        gp.kmax = 0;
        std::vector<int> ids;
        std::vector<float> lgs;
        dice_filter_shortlist_host(logits, n_vocab, gp, ids, lgs);
        return dice_select_target_from_shortlist(ids.data(), lgs.data(), (int) ids.size(), 0.0f, seed, abs_pos);
    }
    std::vector<int> ids;
    std::vector<float> lgs;
    dice_filter_shortlist_host(logits, n_vocab, p, ids, lgs);
    return dice_select_target_from_shortlist(ids.data(), lgs.data(), (int) ids.size(), p.temperature, seed, abs_pos);
}

// DICE single-candidate draft selection + optional full r_hat distribution over survivors (Eq. 3).
inline int dice_draft_select_host(const float* draft_logits, int n_vocab, const DiceFilterParams& p, float alpha,
                                  float sigma, uint64_t seed, uint64_t abs_pos, float* r_hat_best = nullptr,
                                  std::vector<std::pair<int, double>>* r_hat_sorted = nullptr) {
    DiceFilterParams dp = p;
    dp.penalty_last_n = 0;
    dp.history = nullptr;
    dp.history_len = 0;
    dp.logit_bias = nullptr;
    if (dp.temperature <= 0.0f) {
        dp.top_k = 0;
        dp.top_p = 1.0f;
        dp.min_p = 0.0f;
        dp.kmax = 0;
    }
    std::vector<int> ids;
    std::vector<float> lgs;
    dice_filter_shortlist_host(draft_logits, n_vocab, dp, ids, lgs);
    const int pick = dice_select_draft_from_shortlist(ids.data(), lgs.data(), (int) ids.size(), dp.temperature, alpha,
                                                      sigma, seed, abs_pos, r_hat_best);
    if (r_hat_sorted != nullptr) {
        r_hat_sorted->clear();
        const int n = (int) ids.size();
        if (n > 0) {
            if (dp.temperature <= 0.0f) {
                r_hat_sorted->reserve((size_t) n);
                for (int i = 0; i < n; ++i) r_hat_sorted->emplace_back(ids[(size_t) i], ids[(size_t) i] == pick ? 1.0 : 0.0);
                std::sort(r_hat_sorted->begin(), r_hat_sorted->end(),
                          [](const auto& a, const auto& b) {
                              return a.second != b.second ? a.second > b.second : a.first < b.first;
                          });
            } else {
                float mx = -std::numeric_limits<float>::infinity();
                for (float lv : lgs)
                    if (std::isfinite(lv)) mx = std::max(mx, lv);
                const double a = alpha > 0.0f ? (double) alpha : 1.0;
                const double inv_sig = sigma > 1e-6f ? (1.0 / (double) sigma) : 1.0;
                const double temp = (double) dp.temperature;
                std::vector<double> sc((size_t) n, -std::numeric_limits<double>::infinity());
                double smx = -std::numeric_limits<double>::infinity();
                for (int i = 0; i < n; ++i) {
                    if (!std::isfinite(lgs[(size_t) i])) continue;
                    sc[(size_t) i] =
                        (a * ((double) lgs[(size_t) i] - (double) mx) + temp * dice_gumbel(seed, abs_pos, ids[(size_t) i])) *
                        inv_sig;
                    smx = std::max(smx, sc[(size_t) i]);
                }
                double denom = 0.0;
                for (double s : sc)
                    if (std::isfinite(s)) denom += std::exp(s - smx);
                r_hat_sorted->reserve((size_t) n);
                for (int i = 0; i < n; ++i) {
                    const double prob = (denom > 0.0 && std::isfinite(sc[(size_t) i])) ? std::exp(sc[(size_t) i] - smx) / denom : 0.0;
                    r_hat_sorted->emplace_back(ids[(size_t) i], prob);
                }
                std::sort(r_hat_sorted->begin(), r_hat_sorted->end(),
                          [](const auto& x, const auto& y) {
                              return x.second != y.second ? x.second > y.second : x.first < y.first;
                          });
            }
        }
    }
    return pick;
}

// Verify a single draft chain drafts[0..n-1] against target logit rows target_logits[0..n] (each of length n_vocab).
// Exact Proposition 1 Gumbel-max verification: accepts prefix drafts[0..accepted-1] and emits next_token.
inline void dice_verify_chain_host(const std::vector<const float*>& target_logits, int n_vocab,
                                   const std::vector<int>& drafts, const DiceFilterParams& p, uint64_t seed,
                                   uint64_t base_pos, int& accepted, int& next_token) {
    const int n = (int) drafts.size();
    std::vector<int> picks((size_t) (n + 1));
    for (int i = 0; i <= n; ++i) {
        picks[(size_t) i] = dice_target_sample_host(target_logits[(size_t) i], n_vocab, p, seed, base_pos + (uint64_t) i);
    }
    int m = 0;
    while (m < n && picks[(size_t) m] == drafts[(size_t) m]) ++m;
    accepted = m;
    next_token = picks[(size_t) m];
}

// -----------------------------------------------------------------------------
// DICE Draft-Tree Construction & Verification (Section 3.1, Algorithm 1 & Prop 1)
// -----------------------------------------------------------------------------

struct DiceTreeNode {
    int parent = -1;       // -1 for root (index 0)
    int token = -1;        // token appended to parent's path (-1 for root)
    int depth = 0;         // 0 for root, 1..max_depth for drafted tokens
    double path_score = 1.0;  // w_hat(x) = prod r_hat
};

// Build a DICE verification tree of at most `budget` non-root nodes (Algorithm 1).
// `draft_logits_fn(path)` returns a pointer to n_vocab draft logits for continuation `path` (empty for root).
// `use_draws == true`: DICE (Eq. 3-4 with synchronized g_{base_pos + depth});
// `use_draws == false`: static draft-tree baseline (scores = softmax(alpha * d / sigma), no draws).
template <class DraftLogitsFn>
inline std::vector<DiceTreeNode> dice_build_tree_host(DraftLogitsFn draft_logits_fn, int n_vocab,
                                                      const DiceFilterParams& p, int budget, int max_depth,
                                                      int branch_k, int frontier_k, float alpha, float sigma,
                                                      uint64_t seed, uint64_t base_pos, bool use_draws = true) {
    std::vector<DiceTreeNode> universe;
    universe.push_back(DiceTreeNode{-1, -1, 0, 1.0});
    if (budget <= 0 || max_depth <= 0 || branch_k <= 0) return universe;

    std::vector<int> frontier = {0};
    auto get_path = [&](int idx) {
        std::vector<int> path;
        for (int cur = idx; cur > 0; cur = universe[(size_t) cur].parent) path.push_back(universe[(size_t) cur].token);
        std::reverse(path.begin(), path.end());
        return path;
    };

    for (int step = 0; step < max_depth && !frontier.empty(); ++step) {
        std::vector<int> next_candidates;
        for (int parent_idx : frontier) {
            const std::vector<int> path = get_path(parent_idx);
            const float* dlogits = draft_logits_fn(path);
            std::vector<std::pair<int, double>> scored;
            if (use_draws && p.temperature > 0.0f) {
                dice_draft_select_host(dlogits, n_vocab, p, alpha, sigma, seed, base_pos + (uint64_t) step, nullptr,
                                       &scored);
            } else {
                // Static draft scoring without verification draws (baseline tree).
                DiceFilterParams dp = p;
                dp.penalty_last_n = 0;
                dp.history = nullptr;
                dp.history_len = 0;
                dp.logit_bias = nullptr;
                std::vector<int> ids;
                std::vector<float> lgs;
                dice_filter_shortlist_host(dlogits, n_vocab, dp, ids, lgs);
                float mx = -std::numeric_limits<float>::infinity();
                for (float lv : lgs)
                    if (std::isfinite(lv)) mx = std::max(mx, lv);
                const double scale =
                    (dp.temperature > 0.0f) ? ((double) alpha / (double) (sigma > 1e-6f ? sigma : 1.0f)) : 1.0;
                double denom = 0.0;
                for (float lv : lgs)
                    if (std::isfinite(lv)) denom += std::exp(((double) lv - (double) mx) * scale);
                for (size_t i = 0; i < ids.size(); ++i) {
                    const double pr =
                        (denom > 0.0 && std::isfinite(lgs[i])) ? std::exp(((double) lgs[i] - (double) mx) * scale) / denom : 0.0;
                    scored.emplace_back(ids[i], pr);
                }
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                    return a.second != b.second ? a.second > b.second : a.first < b.first;
                });
            }
            const int take = std::min(branch_k, (int) scored.size());
            const double parent_w = universe[(size_t) parent_idx].path_score;
            for (int j = 0; j < take; ++j) {
                DiceTreeNode child;
                child.parent = parent_idx;
                child.token = scored[(size_t) j].first;
                child.depth = step + 1;
                child.path_score = parent_w * scored[(size_t) j].second;
                const int new_idx = (int) universe.size();
                universe.push_back(child);
                next_candidates.push_back(new_idx);
            }
        }
        std::sort(next_candidates.begin(), next_candidates.end(), [&](int a, int b) {
            if (universe[(size_t) a].path_score != universe[(size_t) b].path_score)
                return universe[(size_t) a].path_score > universe[(size_t) b].path_score;
            return universe[(size_t) a].token < universe[(size_t) b].token;
        });
        if ((int) next_candidates.size() > frontier_k) next_candidates.resize((size_t) frontier_k);
        frontier = std::move(next_candidates);
    }

    // Select top-`budget` non-root nodes by w_hat (tie-break toward shallower depth so ancestors always precede children).
    std::vector<int> non_root;
    non_root.reserve(universe.size() - 1);
    for (int i = 1; i < (int) universe.size(); ++i) non_root.push_back(i);
    std::sort(non_root.begin(), non_root.end(), [&](int a, int b) {
        const auto& na = universe[(size_t) a];
        const auto& nb = universe[(size_t) b];
        if (na.path_score != nb.path_score) return na.path_score > nb.path_score;
        if (na.depth != nb.depth) return na.depth < nb.depth;
        return na.token < nb.token;
    });
    if ((int) non_root.size() > budget) non_root.resize((size_t) budget);

    // Re-index into a compact valid tree (depth-sorted so parent < child).
    std::vector<char> kept(universe.size(), 0);
    kept[0] = 1;
    for (int idx : non_root) kept[(size_t) idx] = 1;
    // Ensure ancestor closure (holds automatically for w_hat(xv) <= w_hat(x), enforced defensively).
    std::sort(non_root.begin(), non_root.end(), [&](int a, int b) {
        return universe[(size_t) a].depth != universe[(size_t) b].depth
                   ? universe[(size_t) a].depth < universe[(size_t) b].depth
                   : a < b;
    });
    std::vector<int> remap(universe.size(), -1);
    std::vector<DiceTreeNode> tree;
    tree.push_back(universe[0]);
    remap[0] = 0;
    for (int old_idx : non_root) {
        const int p_new = remap[(size_t) universe[(size_t) old_idx].parent];
        if (p_new < 0) continue;
        DiceTreeNode node = universe[(size_t) old_idx];
        node.parent = p_new;
        remap[(size_t) old_idx] = (int) tree.size();
        tree.push_back(node);
    }
    return tree;
}

// Exact DICE tree verification (Proposition 1): walks from root while y*_x is a child in `tree`,
// emitting every accepted draft token plus the final target token y* at the stopping node.
template <class TargetLogitsFn>
inline std::vector<int> dice_verify_tree_host(const std::vector<DiceTreeNode>& tree, TargetLogitsFn target_logits_fn,
                                              int n_vocab, const DiceFilterParams& p, uint64_t seed,
                                              uint64_t base_pos) {
    std::vector<int> emitted;
    int cur = 0;
    std::vector<int> path;
    for (;;) {
        const float* z = target_logits_fn(path);
        const int y_star = dice_target_sample_host(z, n_vocab, p, seed, base_pos + (uint64_t) path.size());
        int next_node = -1;
        for (int i = 1; i < (int) tree.size(); ++i) {
            if (tree[(size_t) i].parent == cur && tree[(size_t) i].token == y_star) {
                next_node = i;
                break;
            }
        }
        emitted.push_back(y_star);
        if (next_node < 0) break;
        path.push_back(y_star);
        cur = next_node;
    }
    return emitted;
}

// Host reference mirroring maya-ds4's exact batched GPU tree verification:
// evaluates ALL nodes u in [0, tree.size()) in parallel with exact per-node ancestor-path penalty history
// (committed `base_history` || `[root_tok, draft_ancestors...]`) and depth-indexed Gumbel abs_pos = base_pos + depth[u],
// then walks the winning path via `dice_walk_tree_picks` respecting `max_depth`.
template <class TargetLogitsFn>
inline std::vector<int> dice_verify_tree_batched_host(const std::vector<DiceTreeNode>& tree, int root_tok,
                                                      TargetLogitsFn target_logits_fn, int n_vocab,
                                                      const DiceFilterParams& p, const std::vector<int>& base_history,
                                                      uint64_t seed, uint64_t base_pos, int max_depth,
                                                      std::vector<int>* path_nodes_out = nullptr) {
    const int n_nodes = (int) tree.size();
    if (n_nodes <= 0) return {};
    std::vector<int> parents((size_t) n_nodes, -1);
    std::vector<int> tokens((size_t) n_nodes, -1);
    std::vector<int> picks((size_t) n_nodes, 0);
    for (int u = 0; u < n_nodes; ++u) {
        parents[(size_t) u] = tree[(size_t) u].parent;
        tokens[(size_t) u] = (u == 0) ? root_tok : tree[(size_t) u].token;
        std::vector<int> path;
        for (int cur = u; cur > 0; cur = tree[(size_t) cur].parent) path.push_back(tree[(size_t) cur].token);
        std::reverse(path.begin(), path.end());
        const float* z = target_logits_fn(path);
        DiceFilterParams np = p;
        std::vector<int> node_hist;
        if (p.penalty_last_n > 0) {
            node_hist.reserve(base_history.size() + 1 + path.size());
            node_hist.insert(node_hist.end(), base_history.begin(), base_history.end());
            node_hist.push_back(root_tok);
            node_hist.insert(node_hist.end(), path.begin(), path.end());
            np.history = node_hist.data();
            np.history_len = (int) node_hist.size();
        }
        picks[(size_t) u] =
            dice_target_sample_host(z, n_vocab, np, seed, base_pos + (uint64_t) tree[(size_t) u].depth);
    }
    std::vector<int> pnodes((size_t) n_nodes, 0);
    int next_tok = 0;
    const int eff_max_d = max_depth >= 0 ? max_depth : n_nodes;
    const int plen = dice_walk_tree_picks(parents.data(), tokens.data(), n_nodes, picks.data(), eff_max_d,
                                          pnodes.data(), next_tok);
    pnodes.resize((size_t) plen);
    if (path_nodes_out != nullptr) *path_nodes_out = pnodes;
    std::vector<int> emitted;
    emitted.reserve((size_t) plen);
    for (int i = 1; i < plen; ++i) emitted.push_back(tokens[(size_t) pnodes[(size_t) i]]);
    emitted.push_back(next_tok);
    return emitted;
}

// Host reference for top-K (K <= 4) DICE draw-informed draft selection (matching GPU dice_sample_draft_topk).
inline int dice_draft_select_topk_host(const float* draft_logits, int n_vocab, const DiceFilterParams& p, float alpha,
                                       float sigma, uint64_t seed, uint64_t abs_pos, int k_out, int* out_ids,
                                       float* out_rhat) {
    DiceFilterParams dp = p;
    dp.penalty_last_n = 0;
    dp.history = nullptr;
    dp.history_len = 0;
    dp.logit_bias = nullptr;
    if (dp.temperature <= 0.0f) {
        dp.top_k = (dp.kmax > 0) ? dp.kmax : 0;
        dp.top_p = 1.0f;
        dp.min_p = 0.0f;
    }
    std::vector<int> ids;
    std::vector<float> lgs;
    dice_filter_shortlist_host(draft_logits, n_vocab, dp, ids, lgs);
    return dice_select_draft_topk_from_shortlist(ids.data(), lgs.data(), (int) ids.size(), dp.temperature, alpha,
                                                 sigma, seed, abs_pos, k_out, out_ids, out_rhat);
}

// -----------------------------------------------------------------------------
// Concave MLE Calibration of (alpha, sigma) from observed target choices (Appendix A, Eq. 13)
// -----------------------------------------------------------------------------

struct DiceCalibObs {
    std::vector<float> draft_logits;  // size V
    std::vector<double> gumbel;       // size V
    int target_choice = 0;
    float temperature = 1.0f;
};

// Fits (a = alpha/sigma, b = 1/sigma) by damped Newton ascent on the strictly concave log-likelihood:
//   L(a, b) = sum_n [ a * d_n(y_n) + b * T_n * g_n(y_n) - log sum_v exp(a * d_n(v) + b * T_n * g_n(v)) ]
// Returns (alpha = a / b, sigma = 1 / b).
inline std::pair<float, float> dice_calibrate_alpha_sigma(const std::vector<DiceCalibObs>& obs, int max_iters = 40) {
    if (obs.empty()) return {1.0f, 1.0f};
    double a = 1.0, b = 1.0;
    for (int it = 0; it < max_iters; ++it) {
        double ga = 0.0, gb = 0.0;
        double haa = 0.0, hab = 0.0, hbb = 0.0;
        for (const auto& o : obs) {
            const int V = (int) o.draft_logits.size();
            if (V <= 1 || (int) o.gumbel.size() != V || o.target_choice < 0 || o.target_choice >= V) continue;
            const double T = (double) o.temperature;
            double smx = -std::numeric_limits<double>::infinity();
            for (int v = 0; v < V; ++v) {
                const double s = a * (double) o.draft_logits[(size_t) v] + b * T * o.gumbel[(size_t) v];
                if (s > smx) smx = s;
            }
            double Z = 0.0, ed = 0.0, eg = 0.0, ed2 = 0.0, edg = 0.0, eg2 = 0.0;
            for (int v = 0; v < V; ++v) {
                const double d = (double) o.draft_logits[(size_t) v];
                const double tg = T * o.gumbel[(size_t) v];
                const double w = std::exp(a * d + b * tg - smx);
                Z += w;
                ed += w * d;
                eg += w * tg;
                ed2 += w * d * d;
                edg += w * d * tg;
                eg2 += w * tg * tg;
            }
            if (Z <= 0.0) continue;
            ed /= Z;
            eg /= Z;
            ed2 /= Z;
            edg /= Z;
            eg2 /= Z;
            const double dy = (double) o.draft_logits[(size_t) o.target_choice];
            const double tgy = T * o.gumbel[(size_t) o.target_choice];
            ga += dy - ed;
            gb += tgy - eg;
            // Negative Hessian (positive semi-definite) = covariance matrix of (d, T*g)
            haa += ed2 - ed * ed;
            hab += edg - ed * eg;
            hbb += eg2 - eg * eg;
        }
        // Small ridge for numerical stability on near-separable observations.
        const double reg = 1e-4;
        haa += reg;
        hbb += reg;
        const double det = haa * hbb - hab * hab;
        if (det <= 1e-18) break;
        const double da = (hbb * ga - hab * gb) / det;
        const double db = (-hab * ga + haa * gb) / det;
        // Backtracking to keep a > 0, b > 0.
        double step = 1.0;
        while (step > 1e-4 && (a + step * da <= 1e-4 || b + step * db <= 1e-4)) step *= 0.5;
        a = std::max(1e-4, a + step * da);
        b = std::max(1e-4, b + step * db);
        if (std::abs(step * da) < 1e-6 && std::abs(step * db) < 1e-6) break;
    }
    return {(float) (a / b), (float) (1.0 / b)};
}

// -----------------------------------------------------------------------------
// Baseline Reference Speculative Samplers (for unit-test comparison)
// -----------------------------------------------------------------------------

// Standard independent speculative sampling (Leviathan et al. 2023 / Chen et al. 2023, DS4_DSPARK_SAMPLE=1):
// Draws x ~ q independently, accepts w.p. min(1, p(x) / q(x)), else draws from normalized max(0, p - q).
inline std::pair<bool, int> std_spec_sample_step_host(const std::vector<double>& p, const std::vector<double>& q,
                                                      uint64_t seed, uint64_t pos) {
    const int V = (int) p.size();
    const double u_draft = dice_uniform(seed, pos, 0u, kDiceDraftStream);
    int x = V - 1;
    double cum = 0.0;
    for (int v = 0; v < V; ++v) {
        cum += q[(size_t) v];
        if (u_draft < cum) {
            x = v;
            break;
        }
    }
    const double u_acc = dice_uniform(seed, pos, 0u, kDiceAcceptStream);
    if (q[(size_t) x] > 0.0 && u_acc * q[(size_t) x] <= p[(size_t) x]) {
        return {true, x};
    }
    double z = 0.0;
    for (int v = 0; v < V; ++v) z += std::max(0.0, p[(size_t) v] - q[(size_t) v]);
    const double u_res = dice_uniform(seed, pos, 0u, kDiceResidStream);
    if (z <= 0.0) return {false, x};
    cum = 0.0;
    int pick = V - 1;
    for (int v = 0; v < V; ++v) {
        const double rv = std::max(0.0, p[(size_t) v] - q[(size_t) v]);
        if (rv <= 0.0) continue;
        pick = v;
        cum += rv / z;
        if (u_res < cum) break;
    }
    return {false, pick};
}

// Default maya-ds4 argmax drafting (DS4_DSPARK_SAMPLE=0): q is point mass at argmax(d),
// accepted w.p. p(d), else drawn from p conditioned on v != d.
inline std::pair<bool, int> argmax_spec_sample_step_host(const std::vector<double>& p, int draft_argmax,
                                                         uint64_t seed, uint64_t pos) {
    const int V = (int) p.size();
    const double u_acc = dice_uniform(seed, pos, 0u, kDiceAcceptStream);
    if (u_acc < p[(size_t) draft_argmax]) return {true, draft_argmax};
    const double z = 1.0 - p[(size_t) draft_argmax];
    const double u_res = dice_uniform(seed, pos, 0u, kDiceResidStream);
    if (z <= 0.0) return {false, draft_argmax};
    double cum = 0.0;
    int pick = V - 1;
    for (int v = 0; v < V; ++v) {
        if (v == draft_argmax || p[(size_t) v] <= 0.0) continue;
        pick = v;
        cum += p[(size_t) v] / z;
        if (u_res < cum) break;
    }
    return {false, pick};
}

}  // namespace maya::spec
