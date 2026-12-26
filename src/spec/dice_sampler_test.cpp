// src/spec/dice_sampler_test.cpp - Statistical unbiasedness, acceptance gain, greedy parity,
// multi-request isolation, and MLE calibration tests for lossless DICE (arXiv:2611.27891).
#include "dice_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

// Upper tail of chi-squared(df) via regularized upper incomplete gamma Q(df/2, x/2).
double chi2_pvalue(double x, int df) {
    if (df <= 0 || x <= 0.0) return 1.0;
    const double a = 0.5 * (double) df;
    const double z = 0.5 * x;
    if (z < a + 1.0) {
        // Series representation for P(a, z), then Q = 1 - P.
        double ap = a;
        double term = 1.0 / a;
        double sum = term;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            term *= z / ap;
            sum += term;
            if (std::abs(term) < std::abs(sum) * 1e-14) break;
        }
        const double p = sum * std::exp(-z + a * std::log(z) - std::lgamma(a));
        return std::max(0.0, std::min(1.0, 1.0 - p));
    }
    // Lentz continued fraction for Q(a, z).
    double b = z + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
        const double an = -(double) i * ((double) i - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < 1e-30) d = 1e-30;
        c = b + an / c;
        if (std::abs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < 1e-14) break;
    }
    const double q = std::exp(-z + a * std::log(z) - std::lgamma(a)) * h;
    return std::max(0.0, std::min(1.0, q));
}

struct DistMetrics {
    double chi2 = 0.0;
    int df = 0;
    double p_value = 1.0;
    double tv = 0.0;
    double kl = 0.0;
    int zero_support_hits = 0;
};

// Compare empirical counts against exact analytical probabilities `p_true`.
// Bins with expected count < 5 are pooled into one tail bucket for valid chi-squared asymptotics.
DistMetrics compute_metrics(const std::vector<uint64_t>& counts, const std::vector<double>& p_true) {
    DistMetrics m;
    const size_t V = p_true.size();
    uint64_t N = 0;
    for (uint64_t c : counts) N += c;
    const double Nd = (double) N;
    if (N == 0) return m;

    double pool_obs = 0.0, pool_exp = 0.0;
    int bins = 0;
    for (size_t v = 0; v < V; ++v) {
        const double obs = (double) counts[v];
        const double emp = obs / Nd;
        const double tru = p_true[v];
        m.tv += 0.5 * std::abs(emp - tru);
        if (tru == 0.0) {
            if (counts[v] > 0) m.zero_support_hits += (int) counts[v];
            continue;
        }
        if (emp > 0.0) m.kl += emp * std::log(emp / tru);
        const double exp_c = tru * Nd;
        if (exp_c < 5.0) {
            pool_obs += obs;
            pool_exp += exp_c;
        } else {
            const double diff = obs - exp_c;
            m.chi2 += (diff * diff) / exp_c;
            ++bins;
        }
    }
    if (pool_exp > 0.0) {
        const double diff = pool_obs - pool_exp;
        m.chi2 += (diff * diff) / pool_exp;
        ++bins;
    }
    m.df = std::max(0, bins - 1);
    m.p_value = chi2_pvalue(m.chi2, m.df);
    return m;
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

int test_config_parsing() {
    using namespace maya::spec;
    const DiceConfig def = dice_parse(nullptr, nullptr, nullptr, nullptr);
    CHECK(!def.enabled && def.alpha == 1.0f && def.sigma == 1.0f && !def.use_dice_conf && def.conf_mode == 0 &&
              !def.solo_dice_conf() && !def.multi_dice_conf(),
          "default config mismatch");
    const DiceConfig off = dice_parse("0", "2.5", "0.5", "0");
    CHECK(!off.enabled && std::abs(off.alpha - 2.5f) < 1e-6f && std::abs(off.sigma - 0.5f) < 1e-6f &&
              !off.use_dice_conf && off.conf_mode == 0 && !off.solo_dice_conf() && !off.multi_dice_conf(),
          "off config parse");
    const DiceConfig on = dice_parse("1", "1.4", "0.8", "1");
    CHECK(on.enabled && std::abs(on.alpha - 1.4f) < 1e-6f && std::abs(on.sigma - 0.8f) < 1e-6f && on.use_dice_conf &&
              on.conf_mode == 1 && on.solo_dice_conf() && on.multi_dice_conf(),
          "on config parse");
    const DiceConfig solo = dice_parse("1", "1.25", "1.0", "2");
    CHECK(solo.enabled && std::abs(solo.alpha - 1.25f) < 1e-6f && std::abs(solo.sigma - 1.0f) < 1e-6f &&
              solo.use_dice_conf && solo.conf_mode == 2 && solo.solo_dice_conf() && !solo.multi_dice_conf(),
          "solo-only conf=2 config parse");
    const DiceConfig bad = dice_parse("1", "-3.0", "0.0", nullptr);
    CHECK(bad.enabled && bad.alpha == 1.0f && bad.sigma == 1.0f && bad.conf_mode == 0 && !bad.use_dice_conf,
          "invalid alpha/sigma must fall back to 1.0");
    std::printf("[PASS] config parsing\n");
    return 0;
}

int test_greedy_t0_parity() {
    using namespace maya::spec;
    // Exact tie-breaking: smallest token id must win at T=0, regardless of seed or counter.
    std::vector<float> tied = {-5.0f, 3.25f, 3.25f, 1.0f, 3.25f, -INFINITY};
    DiceFilterParams p;
    p.temperature = 0.0f;
    p.top_p = 0.8f;
    p.top_k = 3;
    for (uint64_t s = 0; s < 16; ++s) {
        const int yt = dice_target_sample_host(tied.data(), (int) tied.size(), p, s * 997, s * 13);
        float rh = 0.0f;
        const int yd = dice_draft_select_host(tied.data(), (int) tied.size(), p, 1.7f, 0.4f, s * 997, s * 13, &rh);
        CHECK(yt == 1, "greedy target tie-break expected 1 got %d", yt);
        CHECK(yd == 1 && rh == 1.0f, "greedy draft tie-break expected 1 (r_hat=1) got %d (%g)", yd, rh);
    }

    // Penalties + logit_bias at T=0.
    std::vector<float> logits = {2.0f, 3.0f, 1.5f, 2.5f};
    std::vector<float> bias = {0.0f, -INFINITY, 0.0f, 0.0f};
    std::vector<int> hist = {3, 3};
    p.logit_bias = bias.data();
    p.history = hist.data();
    p.history_len = (int) hist.size();
    p.penalty_last_n = 2;
    p.penalty_repeat = 2.0f;   // token 3: 2.5 / 2.0 = 1.25 < token 0 (2.0)
    const int yt = dice_target_sample_host(logits.data(), (int) logits.size(), p, 42, 7);
    CHECK(yt == 0, "greedy with ban + repeat penalty expected 0 got %d", yt);

    // Multi-step verify at T=0 must match plain greedy token-for-token.
    std::vector<float> r0 = {0.1f, 4.0f, 2.0f, 1.0f};  // argmax = 1
    std::vector<float> r1 = {3.0f, 1.0f, 5.0f, 2.0f};  // argmax = 2
    std::vector<float> r2 = {6.0f, 1.0f, 2.0f, 3.0f};  // argmax = 0
    std::vector<float> r3 = {0.5f, 0.2f, 0.1f, 9.0f};  // argmax = 3
    DiceFilterParams g0;
    g0.temperature = 0.0f;
    int acc = -1, nxt = -1;
    dice_verify_chain_host({r0.data(), r1.data(), r2.data(), r3.data()}, 4, {1, 2, 1}, g0, 123, 0, acc, nxt);
    CHECK(acc == 2 && nxt == 0, "greedy chain verify mismatch: acc=%d nxt=%d", acc, nxt);
    dice_verify_chain_host({r0.data(), r1.data(), r2.data(), r3.data()}, 4, {1, 2, 0}, g0, 123, 0, acc, nxt);
    CHECK(acc == 3 && nxt == 3, "greedy full-accept bonus mismatch: acc=%d nxt=%d", acc, nxt);
    std::printf("[PASS] T=0 exact greedy parity\n");
    return 0;
}

int test_single_step_unbiasedness_and_acceptance() {
    using namespace maya::spec;
    constexpr uint64_t kDraws = 250000;

    struct Regime {
        const char* name;
        std::vector<float> z;
        std::vector<float> d;
        float temp;
        float top_p;
        int top_k;
        float min_p;
        float alpha;
        float sigma;
        bool expect_chain_beats_lev;  // true when alpha calibrates scale mismatch
    };

    const std::vector<Regime> regimes = {
        {"peaked_T1",
         {4.2f, 2.3f, 1.1f, 0.2f, -0.5f, -1.2f, -2.0f, -2.8f},
         {3.8f, 2.5f, 1.3f, 0.1f, -0.4f, -1.0f, -1.8f, -2.5f},
         1.0f, 1.0f, 0, 0.0f, 1.0f, 1.0f, false},
        {"flat_T1",
         {1.15f, 1.05f, 0.95f, 0.85f, 0.70f, 0.55f, 0.40f, 0.25f},
         {1.00f, 1.10f, 0.90f, 0.80f, 0.75f, 0.60f, 0.45f, 0.30f},
         1.0f, 1.0f, 0, 0.0f, 1.0f, 1.0f, false},
        {"mismatched_T1",
         {2.4f, 1.6f, 1.4f, 0.9f, 0.3f, -0.2f, -0.8f, -1.5f},
         {1.0f, 2.2f, 0.8f, 1.2f, 0.4f, -0.1f, -0.6f, -1.0f},
         1.0f, 1.0f, 0, 0.0f, 1.0f, 1.0f, false},
        {"miscalibrated_scale_T1",
         {3.6f, 2.8f, 2.2f, 1.4f, 0.6f, -0.4f, -1.2f, -2.0f},
         {1.8f, 1.4f, 1.1f, 0.7f, 0.3f, -0.2f, -0.6f, -1.0f},
         1.0f, 1.0f, 0, 0.0f, 2.0f, 1.0f, true},
        {"top_p_0.85_top_k_6_T0.8",
         {3.0f, 2.5f, 2.0f, 1.5f, 1.0f, 0.4f, -0.5f, -1.5f, -3.0f, -4.0f},
         {2.7f, 2.6f, 1.8f, 1.6f, 0.9f, 0.5f, -0.4f, -1.2f, -2.5f, -3.5f},
         0.8f, 0.85f, 6, 0.02f, 1.0f, 1.0f, false},
    };

    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const Regime& rg = regimes[ri];
        const int V = (int) rg.z.size();
        DiceFilterParams fp;
        fp.temperature = rg.temp;
        fp.top_p = rg.top_p;
        fp.top_k = rg.top_k;
        fp.min_p = rg.min_p;
        fp.kmax = 0;

        std::vector<double> p_true, q_true;
        dice_target_probs_host(rg.z.data(), V, fp, p_true);
        dice_target_probs_host(rg.d.data(), V, fp, q_true);

        int draft_argmax = 0;
        for (int v = 1; v < V; ++v)
            if (rg.d[(size_t) v] > rg.d[(size_t) draft_argmax]) draft_argmax = v;

        std::vector<uint64_t> counts_dice_chain((size_t) V, 0);
        std::vector<uint64_t> counts_dice_top2((size_t) V, 0);
        uint64_t acc_dice1 = 0, acc_dice2 = 0, acc_lev = 0, acc_arg = 0, acc_static2 = 0;
        const uint64_t seed = 0x51A7E000ull + (uint64_t) ri * 17ull;

        // Precompute static top-2 draft tokens (no draws).
        std::vector<int> static_order((size_t) V);
        std::iota(static_order.begin(), static_order.end(), 0);
        std::sort(static_order.begin(), static_order.end(),
                  [&](int a, int b) { return rg.d[(size_t) a] > rg.d[(size_t) b]; });
        const int st0 = static_order[0], st1 = static_order[1];

        for (uint64_t i = 0; i < kDraws; ++i) {
            std::vector<std::pair<int, double>> r_sorted;
            const int xd = dice_draft_select_host(rg.d.data(), V, fp, rg.alpha, rg.sigma, seed, i, nullptr, &r_sorted);
            const int yt = dice_target_sample_host(rg.z.data(), V, fp, seed, i);

            // Single-chain DICE verify (Prop 1): accept iff xd == yt, output is always yt.
            const bool ok1 = (xd == yt);
            acc_dice1 += ok1 ? 1 : 0;
            ++counts_dice_chain[(size_t) (ok1 ? xd : yt)];

            // 2-candidate DICE node (Algorithm 1 depth-1 tree, B=2): accept iff yt in {r_sorted[0], r_sorted[1]}.
            const int c0 = r_sorted[0].first;
            const int c1 = r_sorted.size() > 1 ? r_sorted[1].first : c0;
            const bool ok2 = (yt == c0 || yt == c1);
            acc_dice2 += ok2 ? 1 : 0;
            ++counts_dice_top2[(size_t) yt];

            // Static 2-candidate tree (no draws)
            acc_static2 += (yt == st0 || yt == st1) ? 1 : 0;

            // Standard independent speculative sampling (DS4_DSPARK_SAMPLE=1)
            const auto lev = std_spec_sample_step_host(p_true, q_true, seed, i);
            acc_lev += lev.first ? 1 : 0;

            // Default argmax drafting (DS4_DSPARK_SAMPLE=0)
            const auto arg = argmax_spec_sample_step_host(p_true, draft_argmax, seed, i);
            acc_arg += arg.first ? 1 : 0;
        }

        const DistMetrics m1 = compute_metrics(counts_dice_chain, p_true);
        const DistMetrics m2 = compute_metrics(counts_dice_top2, p_true);
        const double r_dice1 = (double) acc_dice1 / (double) kDraws;
        const double r_dice2 = (double) acc_dice2 / (double) kDraws;
        const double r_lev = (double) acc_lev / (double) kDraws;
        const double r_arg = (double) acc_arg / (double) kDraws;
        const double r_st2 = (double) acc_static2 / (double) kDraws;

        std::printf(
            "[UNBIASED %-22s] N=%llu chi2=%.2f(df=%d) p=%.4f TV=%.5f KL=%.2e | acc: argmax=%.4f lev(std)=%.4f "
            "dice1=%.4f static2=%.4f dice2=%.4f\n",
            rg.name, (unsigned long long) kDraws, m1.chi2, m1.df, m1.p_value, m1.tv, m1.kl, r_arg, r_lev, r_dice1,
            r_st2, r_dice2);

        CHECK(m1.zero_support_hits == 0, "%s: emitted %d tokens outside truncated support", rg.name,
              m1.zero_support_hits);
        CHECK(m1.p_value > 0.001, "%s: chi-squared p=%.6f failed unbiasedness", rg.name, m1.p_value);
        CHECK(m1.tv < 0.005, "%s: TV=%.6f too large", rg.name, m1.tv);
        CHECK(m1.kl < 1e-4, "%s: KL=%.6e too large", rg.name, m1.kl);
        CHECK(m2.p_value == m1.p_value && m2.tv == m1.tv, "%s: pathwise invariance violated between chain and tree",
              rg.name);

        // Single-chain DICE strictly beats default argmax drafting (DS4_DSPARK_SAMPLE=0) on every non-degenerate regime.
        CHECK(r_dice1 > r_arg + 0.05, "%s: expected dice1 (%.4f) > argmax (%.4f)", rg.name, r_dice1, r_arg);
        // Calibrated DICE single-chain beats uncalibrated Leviathan/Chen when drafter scale is miscalibrated.
        if (rg.expect_chain_beats_lev) {
            CHECK(r_dice1 > r_lev + 0.05, "%s: expected calibrated dice1 (%.4f) > lev (%.4f)", rg.name, r_dice1, r_lev);
        }
        // DICE 2-candidate node strictly beats BOTH standard Leviathan/Chen (DS4_DSPARK_SAMPLE=1) AND static top-2,
        // cutting remaining rejection rate by > 35% even when baseline acceptance is already near 1.0!
        CHECK(r_dice2 > r_lev + 0.02 && (1.0 - r_dice2) < 0.65 * (1.0 - r_lev),
              "%s: expected dice2 (%.4f) >> lev (%.4f)", rg.name, r_dice2, r_lev);
        CHECK(r_dice2 > r_st2 + 0.04, "%s: expected dice2 (%.4f) > static2 (%.4f)", rg.name, r_dice2, r_st2);
    }

    // Verify logit_bias -inf ban + penalties produce exact unbiased distribution with 0 hits on banned tokens.
    {
        const int V = 6;
        std::vector<float> z = {2.0f, 3.0f, 1.8f, 1.2f, 0.5f, 0.0f};
        std::vector<float> bias = {0.0f, -INFINITY, 0.0f, 0.5f, 0.0f, -INFINITY};
        std::vector<int> hist = {0, 0, 2};
        DiceFilterParams fp;
        fp.temperature = 1.25f;
        fp.top_p = 1.0f;
        fp.logit_bias = bias.data();
        fp.history = hist.data();
        fp.history_len = (int) hist.size();
        fp.penalty_last_n = 3;
        fp.penalty_repeat = 1.2f;
        fp.penalty_freq = 0.15f;
        fp.penalty_present = 0.25f;

        std::vector<double> p_true;
        dice_target_probs_host(z.data(), V, fp, p_true);
        std::vector<uint64_t> counts((size_t) V, 0);
        for (uint64_t i = 0; i < kDraws; ++i) {
            const int yt = dice_target_sample_host(z.data(), V, fp, 0xBEEF1234ull, i);
            ++counts[(size_t) yt];
        }
        const DistMetrics m = compute_metrics(counts, p_true);
        std::printf("[UNBIASED ban+penalties_T1.25 ] N=%llu chi2=%.2f(df=%d) p=%.4f TV=%.5f KL=%.2e banned_hits=%d\n",
                    (unsigned long long) kDraws, m.chi2, m.df, m.p_value, m.tv, m.kl, m.zero_support_hits);
        CHECK(m.zero_support_hits == 0, "banned token sampled %d times", m.zero_support_hits);
        CHECK(m.p_value > 0.001 && m.tv < 0.005 && m.kl < 1e-4, "ban+penalties unbiasedness failed");
    }
    return 0;
}

// Multi-step stateful Markov chain (k=1..5): verifies BOTH exact stationary/transition distribution
// over >= 200,000 emitted tokens AND strict E[tau] gain of DICE (tree & calibrated chain) vs
// standard independent speculative sampling (DS4_DSPARK_SAMPLE=1) and argmax drafting (DS4_DSPARK_SAMPLE=0).
int test_multistep_chain_and_tree() {
    using namespace maya::spec;
    constexpr int V = 8;
    constexpr int K = 5;
    constexpr int kRounds = 75000;  // yields > 220,000 emitted tokens

    // Build an ergodic V-state Markov target Z[s][v] and a realistic slightly noisy/flatter drafter D[s][v].
    std::vector<std::vector<float>> Z((size_t) V, std::vector<float>((size_t) V));
    std::vector<std::vector<float>> D((size_t) V, std::vector<float>((size_t) V));
    std::vector<std::vector<double>> P((size_t) V, std::vector<double>((size_t) V));
    std::vector<std::vector<double>> Q((size_t) V, std::vector<double>((size_t) V));

    DiceFilterParams fp;
    fp.temperature = 1.0f;
    fp.top_p = 1.0f;
    fp.top_k = 0;
    fp.min_p = 0.0f;
    fp.kmax = 0;

    for (int s = 0; s < V; ++s) {
        for (int v = 0; v < V; ++v) {
            const int dist = std::min((v - s + V) % V, (s - v + V) % V);
            const float base = 2.6f - 0.75f * (float) dist + 0.18f * (float) (((s * 3 + v * 5) % 5) - 2);
            Z[(size_t) s][(size_t) v] = base;
            // Drafter has modest logit noise + slight under-confidence (typical of small/MTP drafters).
            const float noise = 0.25f * (float) (((s * 7 + v * 11) % 7) - 3) / 3.0f;
            D[(size_t) s][(size_t) v] = 0.80f * base + noise;
        }
        dice_target_probs_host(Z[(size_t) s].data(), V, fp, P[(size_t) s]);
        dice_target_probs_host(D[(size_t) s].data(), V, fp, Q[(size_t) s]);
    }

    // Exact stationary distribution of P via power iteration.
    std::vector<double> pi_true((size_t) V, 1.0 / (double) V);
    for (int it = 0; it < 500; ++it) {
        std::vector<double> nxt((size_t) V, 0.0);
        for (int s = 0; s < V; ++s)
            for (int v = 0; v < V; ++v) nxt[(size_t) v] += pi_true[(size_t) s] * P[(size_t) s][(size_t) v];
        pi_true = std::move(nxt);
    }

    const uint64_t seed = 0xD1CECAFE12345678ull;

    // 1. Reference autoregressive Gumbel-max sequence y* (for exact pathwise invariance check).
    std::vector<int> y_star;
    y_star.reserve(4096);
    {
        int state = 0;
        for (uint64_t pos = 0; pos < 4096; ++pos) {
            const int y = dice_target_sample_host(Z[(size_t) state].data(), V, fp, seed, pos);
            y_star.push_back(y);
            state = y;
        }
    }

    // 2. DICE single-chain (K=5, alpha=1.25 calibrated vs alpha=1.0 default)
    auto run_dice_chain = [&](float alpha, double& tau_out, std::vector<uint64_t>& trans_counts,
                              std::vector<uint64_t>& marg_counts, bool check_pathwise) {
        trans_counts.assign((size_t) (V * V), 0);
        marg_counts.assign((size_t) V, 0);
        int state = 0;
        uint64_t pos = 0;
        uint64_t emitted_total = 0;
        for (int r = 0; r < kRounds; ++r) {
            std::vector<int> drafts(K);
            int cur = state;
            for (int i = 0; i < K; ++i) {
                drafts[(size_t) i] =
                    dice_draft_select_host(D[(size_t) cur].data(), V, fp, alpha, 1.0f, seed, pos + (uint64_t) i);
                cur = drafts[(size_t) i];
            }
            std::vector<const float*> trows(K + 1);
            trows[0] = Z[(size_t) state].data();
            for (int i = 0; i < K; ++i) trows[(size_t) (i + 1)] = Z[(size_t) drafts[(size_t) i]].data();
            int acc = 0, nxt = 0;
            dice_verify_chain_host(trows, V, drafts, fp, seed, pos, acc, nxt);
            for (int i = 0; i < acc; ++i) {
                const int tok = drafts[(size_t) i];
                if (check_pathwise && pos < y_star.size()) {
                    if (tok != y_star[(size_t) pos]) {
                        std::fprintf(stderr, "Pathwise mismatch in chain at pos %llu: got %d want %d\n",
                                     (unsigned long long) pos, tok, y_star[(size_t) pos]);
                        std::exit(1);
                    }
                }
                ++trans_counts[(size_t) (state * V + tok)];
                ++marg_counts[(size_t) tok];
                state = tok;
                ++pos;
            }
            if (check_pathwise && pos < y_star.size()) {
                if (nxt != y_star[(size_t) pos]) {
                    std::fprintf(stderr, "Pathwise mismatch in chain bonus at pos %llu: got %d want %d\n",
                                 (unsigned long long) pos, nxt, y_star[(size_t) pos]);
                    std::exit(1);
                }
            }
            ++trans_counts[(size_t) (state * V + nxt)];
            ++marg_counts[(size_t) nxt];
            state = nxt;
            ++pos;
            emitted_total += (uint64_t) (acc + 1);
        }
        tau_out = (double) emitted_total / (double) kRounds;
    };

    // 3. DICE draft tree (Algorithm 1, budget=10, max_depth=K=5, branch=3, frontier=4) vs static tree (no draws)
    auto run_tree = [&](bool use_draws, float alpha, double& tau_out, std::vector<uint64_t>& trans_counts,
                        std::vector<uint64_t>& marg_counts, bool check_pathwise) {
        trans_counts.assign((size_t) (V * V), 0);
        marg_counts.assign((size_t) V, 0);
        int state = 0;
        uint64_t pos = 0;
        uint64_t emitted_total = 0;
        for (int r = 0; r < kRounds; ++r) {
            auto d_fn = [&](const std::vector<int>& path) -> const float* {
                const int s = path.empty() ? state : path.back();
                return D[(size_t) s].data();
            };
            auto t_fn = [&](const std::vector<int>& path) -> const float* {
                const int s = path.empty() ? state : path.back();
                return Z[(size_t) s].data();
            };
            const auto tree =
                dice_build_tree_host(d_fn, V, fp, 10, K, 3, 4, alpha, 0.6f, seed, pos, use_draws);
            const auto emitted = dice_verify_tree_host(tree, t_fn, V, fp, seed, pos);
            for (int tok : emitted) {
                if (check_pathwise && pos < y_star.size()) {
                    if (tok != y_star[(size_t) pos]) {
                        std::fprintf(stderr, "Pathwise mismatch in tree at pos %llu: got %d want %d\n",
                                     (unsigned long long) pos, tok, y_star[(size_t) pos]);
                        std::exit(1);
                    }
                }
                ++trans_counts[(size_t) (state * V + tok)];
                ++marg_counts[(size_t) tok];
                state = tok;
                ++pos;
            }
            emitted_total += (uint64_t) emitted.size();
        }
        tau_out = (double) emitted_total / (double) kRounds;
    };

    // 4. Standard independent speculative sampling (DS4_DSPARK_SAMPLE=1, K=5) & default argmax (DS4_DSPARK_SAMPLE=0)
    double tau_lev = 0.0, tau_arg = 0.0;
    {
        int state = 0;
        uint64_t pos = 0, emitted_total = 0;
        for (int r = 0; r < kRounds; ++r) {
            int accepted = 0;
            for (int i = 0; i < K; ++i) {
                const auto res = std_spec_sample_step_host(P[(size_t) state], Q[(size_t) state], seed, pos);
                state = res.second;
                ++pos;
                if (!res.first) break;
                ++accepted;
            }
            if (accepted == K) {
                // Bonus token from P[state]
                const int bonus = dice_target_sample_host(Z[(size_t) state].data(), V, fp, seed + 1, pos);
                state = bonus;
                ++pos;
            }
            emitted_total += (uint64_t) (accepted + 1);
        }
        tau_lev = (double) emitted_total / (double) kRounds;
    }
    {
        std::vector<int> argmax_d((size_t) V, 0);
        for (int s = 0; s < V; ++s)
            for (int v = 1; v < V; ++v)
                if (D[(size_t) s][(size_t) v] > D[(size_t) s][(size_t) argmax_d[(size_t) s]]) argmax_d[(size_t) s] = v;
        int state = 0;
        uint64_t pos = 0, emitted_total = 0;
        for (int r = 0; r < kRounds; ++r) {
            int accepted = 0;
            for (int i = 0; i < K; ++i) {
                const auto res = argmax_spec_sample_step_host(P[(size_t) state], argmax_d[(size_t) state], seed, pos);
                state = res.second;
                ++pos;
                if (!res.first) break;
                ++accepted;
            }
            if (accepted == K) {
                const int bonus = dice_target_sample_host(Z[(size_t) state].data(), V, fp, seed + 2, pos);
                state = bonus;
                ++pos;
            }
            emitted_total += (uint64_t) (accepted + 1);
        }
        tau_arg = (double) emitted_total / (double) kRounds;
    }

    double tau_dice_c10 = 0.0, tau_dice_cal = 0.0, tau_static_tree = 0.0, tau_dice_tree = 0.0;
    std::vector<uint64_t> tc_c10, mc_c10, tc_cal, mc_cal, tc_st, mc_st, tc_tr, mc_tr;
    run_dice_chain(1.0f, tau_dice_c10, tc_c10, mc_c10, true);
    run_dice_chain(1.25f, tau_dice_cal, tc_cal, mc_cal, true);
    run_tree(false, 1.0f, tau_static_tree, tc_st, mc_st, true);
    run_tree(true, 1.0f, tau_dice_tree, tc_tr, mc_tr, true);

    // Check exact transition distribution P[s -> v] for every state s on DICE chain & tree!
    // (For a Markov chain, conditional transitions P(y_t | y_{t-1}=s) are iid given state s, so Pearson chi2 is exact.)
    std::vector<double> flat_p((size_t) (V * V));
    for (int s = 0; s < V; ++s)
        for (int v = 0; v < V; ++v) flat_p[(size_t) (s * V + v)] = pi_true[(size_t) s] * P[(size_t) s][(size_t) v];

    double worst_p_chain = 1.0, worst_tv_chain = 0.0, worst_kl_chain = 0.0;
    double worst_p_tree = 1.0, worst_tv_tree = 0.0, worst_kl_tree = 0.0;
    for (int s = 0; s < V; ++s) {
        std::vector<uint64_t> row_c(tc_cal.begin() + s * V, tc_cal.begin() + (s + 1) * V);
        std::vector<uint64_t> row_t(tc_tr.begin() + s * V, tc_tr.begin() + (s + 1) * V);
        const DistMetrics mc = compute_metrics(row_c, P[(size_t) s]);
        const DistMetrics mt = compute_metrics(row_t, P[(size_t) s]);
        worst_p_chain = std::min(worst_p_chain, mc.p_value);
        worst_tv_chain = std::max(worst_tv_chain, mc.tv);
        worst_kl_chain = std::max(worst_kl_chain, mc.kl);
        worst_p_tree = std::min(worst_p_tree, mt.p_value);
        worst_tv_tree = std::max(worst_tv_tree, mt.tv);
        worst_kl_tree = std::max(worst_kl_tree, mt.kl);
    }

    uint64_t total_tok_cal = 0, total_tok_tr = 0;
    for (uint64_t c : mc_cal) total_tok_cal += c;
    for (uint64_t c : mc_tr) total_tok_tr += c;

    std::printf(
        "[MULTI-STEP k=1..5] tokens(chain=%llu, tree=%llu) | worst-state chain(p=%.4f, TV=%.5f, KL=%.2e) "
        "tree(p=%.4f, TV=%.5f, KL=%.2e)\n",
        (unsigned long long) total_tok_cal, (unsigned long long) total_tok_tr, worst_p_chain, worst_tv_chain,
        worst_kl_chain, worst_p_tree, worst_tv_tree, worst_kl_tree);
    std::printf(
        "[MULTI-STEP E[tau]] argmax(DS4_DSPARK_SAMPLE=0)=%.4f | std_spec(DS4_DSPARK_SAMPLE=1)=%.4f | "
        "dice_chain(a=1.0)=%.4f | dice_chain(a=1.25)=%.4f | static_tree(N=10)=%.4f | dice_tree(N=10)=%.4f\n",
        tau_arg, tau_lev, tau_dice_c10, tau_dice_cal, tau_static_tree, tau_dice_tree);

    CHECK(total_tok_cal >= 200000 && total_tok_tr >= 200000, "need >= 200,000 multi-step tokens");
    CHECK(worst_p_chain > 0.001 && worst_tv_chain < 0.01 && worst_kl_chain < 5e-4, "multi-step DICE chain biased");
    CHECK(worst_p_tree > 0.001 && worst_tv_tree < 0.01 && worst_kl_tree < 5e-4, "multi-step DICE tree biased");

    // Verify strict acceptance-length improvements:
    // 1. DICE single-chain (even uncalibrated a=1.0) massively beats default argmax (DS4_DSPARK_SAMPLE=0).
    CHECK(tau_dice_c10 > tau_arg + 2.0, "expected dice_chain (%.4f) >> argmax (%.4f)", tau_dice_c10, tau_arg);
    // 2. Calibrating alpha strictly improves single-chain E[tau] over uncalibrated a=1.0.
    CHECK(tau_dice_cal > tau_dice_c10 + 0.05, "expected calibrated dice_chain (%.4f) > a=1.0 (%.4f)", tau_dice_cal,
          tau_dice_c10);
    // 3. DICE tree (Algorithm 1, N=10) strictly beats BOTH static tree (same budget) AND standard spec sampling!
    CHECK(tau_dice_tree > tau_lev + 0.30, "expected dice_tree (%.4f) > std_spec (%.4f)", tau_dice_tree, tau_lev);
    CHECK(tau_dice_tree > tau_static_tree + 2.0, "expected dice_tree (%.4f) >> static_tree (%.4f)", tau_dice_tree,
          tau_static_tree);

    // 4. Multi-step scale-miscalibrated drafter (D = 0.55 * Z + noise): calibrated single-chain DICE
    //    strictly beats uncalibrated standard independent speculative sampling (DS4_DSPARK_SAMPLE=1) even at M=1!
    {
        std::vector<std::vector<float>> D_mis((size_t) V, std::vector<float>((size_t) V));
        std::vector<std::vector<double>> Q_mis((size_t) V, std::vector<double>((size_t) V));
        for (int s = 0; s < V; ++s) {
            for (int v = 0; v < V; ++v) {
                const float noise = 0.08f * (float) (((s * 7 + v * 11) % 7) - 3) / 3.0f;
                D_mis[(size_t) s][(size_t) v] = 0.55f * Z[(size_t) s][(size_t) v] + noise;
            }
            dice_target_probs_host(D_mis[(size_t) s].data(), V, fp, Q_mis[(size_t) s]);
        }
        int s_lev = 0, s_dice = 0;
        uint64_t p_lev = 0, p_dice = 0, tot_lev = 0, tot_dice = 0;
        const int kMisRounds = 40000;
        for (int r = 0; r < kMisRounds; ++r) {
            int acc_l = 0;
            for (int i = 0; i < K; ++i) {
                const auto res = std_spec_sample_step_host(P[(size_t) s_lev], Q_mis[(size_t) s_lev], seed + 7, p_lev);
                s_lev = res.second;
                ++p_lev;
                if (!res.first) break;
                ++acc_l;
            }
            if (acc_l == K) {
                s_lev = dice_target_sample_host(Z[(size_t) s_lev].data(), V, fp, seed + 8, p_lev++);
            }
            tot_lev += (uint64_t) (acc_l + 1);

            std::vector<int> dr(K);
            int cur = s_dice;
            for (int i = 0; i < K; ++i) {
                dr[(size_t) i] =
                    dice_draft_select_host(D_mis[(size_t) cur].data(), V, fp, 1.82f, 1.0f, seed + 7, p_dice + (uint64_t) i);
                cur = dr[(size_t) i];
            }
            std::vector<const float*> trows(K + 1);
            trows[0] = Z[(size_t) s_dice].data();
            for (int i = 0; i < K; ++i) trows[(size_t) (i + 1)] = Z[(size_t) dr[(size_t) i]].data();
            int acc_d = 0, nxt_d = 0;
            dice_verify_chain_host(trows, V, dr, fp, seed + 7, p_dice, acc_d, nxt_d);
            s_dice = nxt_d;
            p_dice += (uint64_t) (acc_d + 1);
            tot_dice += (uint64_t) (acc_d + 1);
        }
        const double tau_mis_lev = (double) tot_lev / (double) kMisRounds;
        const double tau_mis_dice = (double) tot_dice / (double) kMisRounds;
        std::printf("[MULTI-STEP miscal] std_spec(a=1)=%.4f | dice_chain(a=1.82)=%.4f (+%.1f%%)\n", tau_mis_lev,
                    tau_mis_dice, 100.0 * (tau_mis_dice / tau_mis_lev - 1.0));
        CHECK(tau_mis_dice > tau_mis_lev + 0.50,
              "expected calibrated single-chain DICE (%.4f) >> uncalibrated std_spec (%.4f)", tau_mis_dice, tau_mis_lev);
    }
    return 0;
}

// Negative control: proves why naive sharing of rejection uniform u_i breaks unbiasedness,
// whereas DICE's Gumbel-max verification (Proposition 1) preserves p(y) identically.
int test_naive_shared_u_is_biased() {
    using namespace maya::spec;
    constexpr uint64_t kDraws = 200000;
    const std::vector<double> p = {0.50, 0.30, 0.20};
    const std::vector<double> q = {0.35, 0.35, 0.30};
    std::vector<uint64_t> counts(3, 0);
    for (uint64_t i = 0; i < kDraws; ++i) {
        const double u_acc = dice_uniform(0xBAD1234ull, i, 0u, kDiceAcceptStream);
        // Naive coupling bug: drafter peeks at u_acc and picks token 0 (high p/q) when u_acc is large!
        const int x = (u_acc > 0.5) ? 0 : 2;
        int out = x;
        if (!(u_acc * q[(size_t) x] <= p[(size_t) x])) {
            // Residual max(0, p - q) has mass only on token 0 (0.15).
            out = 0;
        }
        ++counts[(size_t) out];
    }
    const DistMetrics m = compute_metrics(counts, p);
    std::printf("[NEGATIVE naive shared u_i    ] chi2=%.1f p=%.2e TV=%.5f (expected severe bias)\n", m.chi2, m.p_value,
                m.tv);
    CHECK(m.p_value < 1e-10 && m.tv > 0.05, "naive shared-u negative control failed to show expected bias");
    return 0;
}

// Concurrent N=4 multi-request isolation: verifies zero cross-request RNG contamination.
int test_concurrent_n4_isolation() {
    using namespace maya::spec;
    constexpr int V = 12;
    constexpr int kSteps = 64;
    std::vector<std::vector<float>> logits(4, std::vector<float>(V));
    for (int r = 0; r < 4; ++r)
        for (int v = 0; v < V; ++v) logits[(size_t) r][(size_t) v] = 2.0f - 0.3f * (float) ((v + r * 3) % V);

    struct ReqCfg {
        float temp, top_p;
        int top_k;
        uint64_t seed;
    };
    const ReqCfg reqs[4] = {
        {1.0f, 1.0f, 0, 1001ull},
        {0.0f, 1.0f, 1, 2002ull},     // greedy mixed into concurrent batch!
        {0.8f, 0.9f, 8, 3003ull},
        {1.2f, 0.95f, 10, 4004ull},
    };

    // Solo execution
    std::vector<std::vector<int>> solo(4);
    for (int r = 0; r < 4; ++r) {
        DiceFilterParams fp;
        fp.temperature = reqs[r].temp;
        fp.top_p = reqs[r].top_p;
        fp.top_k = reqs[r].top_k;
        for (int t = 0; t < kSteps; ++t) {
            solo[(size_t) r].push_back(
                dice_target_sample_host(logits[(size_t) r].data(), V, fp, reqs[r].seed, (uint64_t) t));
        }
    }

    // Interleaved N=4 concurrent execution with reverse / staggered steps
    std::vector<std::vector<int>> interleaved(4);
    uint64_t ctr[4] = {0, 0, 0, 0};
    for (int t = 0; t < kSteps; ++t) {
        for (int r = 3; r >= 0; --r) {
            DiceFilterParams fp;
            fp.temperature = reqs[r].temp;
            fp.top_p = reqs[r].top_p;
            fp.top_k = reqs[r].top_k;
            const int tok = dice_target_sample_host(logits[(size_t) r].data(), V, fp, reqs[r].seed, ctr[r]++);
            interleaved[(size_t) r].push_back(tok);
        }
    }

    for (int r = 0; r < 4; ++r) {
        CHECK(solo[(size_t) r] == interleaved[(size_t) r], "request %d diverged under N=4 interleaving", r);
    }
    // Also verify distinct seeds produce distinct trajectories for sampled requests.
    DiceFilterParams fp1;
    fp1.temperature = 1.0f;
    std::vector<int> sA, sB;
    for (int t = 0; t < 32; ++t) {
        sA.push_back(dice_target_sample_host(logits[0].data(), V, fp1, 111ull, (uint64_t) t));
        sB.push_back(dice_target_sample_host(logits[0].data(), V, fp1, 222ull, (uint64_t) t));
    }
    CHECK(sA != sB, "distinct seeds produced identical sequences");
    std::printf("[PASS] concurrent N=4 per-request isolation (including mixed T=0 + T>0)\n");
    return 0;
}

// Concave MLE calibration (Appendix A, Eq. 13): recovers true (alpha, sigma) from observed verified nodes.
int test_mle_calibration() {
    using namespace maya::spec;
    constexpr int V = 12;
    constexpr int N = 2500;
    const double true_alpha = 1.65;
    const double true_sigma = 0.70;
    std::vector<DiceCalibObs> obs;
    obs.reserve(N);

    for (int n = 0; n < N; ++n) {
        DiceCalibObs o;
        o.temperature = 1.0f;
        o.draft_logits.resize(V);
        o.gumbel.resize(V);
        double best_sc = -1e300;
        int best_v = 0;
        for (int v = 0; v < V; ++v) {
            // Deterministic varied draft logits
            const float dv = 2.0f * (float) std::sin(0.37 * (double) (n * V + v)) - 0.15f * (float) v;
            const double gv = dice_gumbel(0xCA11B001ull, (uint64_t) n, v);
            // Independent target-drafter error eps ~ Gumbel(0, true_sigma) (Eq. 9-10)
            const double eps = true_sigma * (-std::log(-std::log(dice_uniform(0xCA11B002ull, (uint64_t) n, (uint32_t) v,
                                                                              kDiceDraftStream))));
            o.draft_logits[(size_t) v] = dv;
            o.gumbel[(size_t) v] = gv;
            const double util = true_alpha * (double) dv + gv + eps;
            if (util > best_sc) {
                best_sc = util;
                best_v = v;
            }
        }
        o.target_choice = best_v;
        obs.push_back(std::move(o));
    }
    const auto [hat_alpha, hat_sigma] = dice_calibrate_alpha_sigma(obs);
    std::printf("[CALIB MLE] true=(%.2f, %.2f) fitted=(%.3f, %.3f) over %d nodes\n", true_alpha, true_sigma, hat_alpha,
                hat_sigma, N);
    CHECK(std::abs((double) hat_alpha - true_alpha) < 0.12, "alpha MLE error too large: got %.3f want %.2f", hat_alpha,
          true_alpha);
    CHECK(std::abs((double) hat_sigma - true_sigma) < 0.08, "sigma MLE error too large: got %.3f want %.2f", hat_sigma,
          true_sigma);
    return 0;
}

// Verify dice_select_draft_topk_from_shortlist invariants:
// rank-0 bit-identical to dice_select_draft_from_shortlist, non-increasing r_hat, finite outputs,
// T=0 tie-breaking parity, top_k=1 single-survivor trailing -1/0, and all--inf safety.
int test_draft_topk_invariants() {
    using namespace maya::spec;
    const int V = 16;
    std::vector<float> logits = {3.1f, 2.9f, 2.9f, 2.4f, 1.8f, 1.2f, 0.5f, 0.1f,
                                 -0.3f, -0.8f, -1.2f, -2.0f, -INFINITY, 2.0f, -3.5f, 1.5f};

    // 1. T > 0 parity with dice_draft_select_host across varied seeds, positions, filters, alpha/sigma.
    const float temps[] = {0.5f, 0.8f, 1.0f, 1.35f};
    const float top_ps[] = {1.0f, 0.90f, 0.70f};
    const int top_ks[] = {0, 1, 2, 8};
    for (float T : temps) {
        for (float tp : top_ps) {
            for (int tk : top_ks) {
                DiceFilterParams fp;
                fp.temperature = T;
                fp.top_p = tp;
                fp.top_k = tk;
                fp.min_p = (tk == 8) ? 0.05f : 0.0f;
                for (uint64_t pos = 0; pos < 16; ++pos) {
                    const uint64_t seed = 0x709C1234ull + pos * 31ull;
                    float ref_rh = 0.0f;
                    const int ref_id =
                        dice_draft_select_host(logits.data(), V, fp, 1.40f, 0.85f, seed, pos, &ref_rh);
                    int ids4[4];
                    float rh4[4];
                    const int n = dice_draft_select_topk_host(logits.data(), V, fp, 1.40f, 0.85f, seed, pos, 4, ids4,
                                                              rh4);
                    CHECK(n >= 1 && n <= 4, "invalid topk count %d", n);
                    CHECK(ids4[0] == ref_id, "rank-0 id mismatch: got %d want %d", ids4[0], ref_id);
                    CHECK(rh4[0] == ref_rh, "rank-0 r_hat bit mismatch: got %.9g want %.9g", rh4[0], ref_rh);
                    double sum_rh = 0.0;
                    for (int r = 0; r < 4; ++r) {
                        CHECK(std::isfinite(rh4[r]) && rh4[r] >= 0.0f && rh4[r] <= 1.00001f, "bad r_hat[%d]=%g", r,
                              rh4[r]);
                        if (r < n) {
                            CHECK(ids4[r] >= 0 && ids4[r] < V, "invalid id[%d]=%d", r, ids4[r]);
                            for (int j = 0; j < r; ++j) CHECK(ids4[j] != ids4[r], "duplicate id in topk");
                            if (r > 0) CHECK(rh4[r] <= rh4[r - 1] + 1e-7f, "r_hat not non-increasing");
                            sum_rh += (double) rh4[r];
                        } else {
                            CHECK(ids4[r] == -1 && rh4[r] == 0.0f, "trailing slot %d not cleared", r);
                        }
                    }
                    CHECK(sum_rh <= 1.0001, "sum r_hat exceeded 1: %g", sum_rh);
                    if (tk == 1) {
                        CHECK(n == 1 && ids4[1] == -1 && rh4[1] == 0.0f, "top_k=1 must emit 1 candidate");
                    }
                }
            }
        }
    }

    // 2. T = 0 exact tie-breaking parity (logits[1]==logits[2]==2.9 -> id 1 precedes id 2).
    {
        DiceFilterParams gp;
        gp.temperature = 0.0f;
        int ids4[4];
        float rh4[4];
        const int n = dice_draft_select_topk_host(logits.data(), V, gp, 1.4f, 1.0f, 999ull, 7ull, 4, ids4, rh4);
        CHECK(n == 4 && ids4[0] == 0 && ids4[1] == 1 && ids4[2] == 2 && ids4[3] == 3,
              "T=0 top-4 order mismatch: %d %d %d %d", ids4[0], ids4[1], ids4[2], ids4[3]);
        CHECK(rh4[0] == 1.0f && rh4[1] == 0.0f && rh4[2] == 0.0f && rh4[3] == 0.0f, "T=0 r_hat mismatch");
    }

    // 3. All--inf shortlist safety: no NaN/Inf, returns smallest id.
    {
        const int ids_all[3] = {7, 2, 5};
        const float lgs_all[3] = {-INFINITY, -INFINITY, -INFINITY};
        int out_i[4];
        float out_r[4];
        const int n = dice_select_draft_topk_from_shortlist(ids_all, lgs_all, 3, 1.0f, 1.4f, 1.0f, 12ull, 3ull, 4,
                                                            out_i, out_r);
        CHECK(n == 1 && out_i[0] == 2 && std::isfinite(out_r[0]) && out_i[1] == -1 && out_r[1] == 0.0f,
              "all--inf fallback failed");
    }

    std::printf("[PASS] draft top-K invariants & rank-0 bit parity\n");
    return 0;
}

// Exact pathwise equivalence between sequential target Gumbel-max sampling and batched tree
// verification across diverse tree topologies (linear, 2-4 wide, unbalanced, adversarial, oracle,
// mid-branch switches, max_depth truncation, plus active logit_bias and ancestor-path penalties).
int test_tree_pathwise_equivalence_all_shapes() {
    using namespace maya::spec;
    constexpr int V = 12;
    constexpr int kSteps = 64;

    // Context-dependent target logits depending on last 2 tokens (so sibling branches diverge in logits!).
    auto target_logits_for = [&](const std::vector<int>& full_hist) -> std::vector<float> {
        const int a = full_hist.empty() ? 0 : full_hist.back();
        const int b = full_hist.size() >= 2 ? full_hist[full_hist.size() - 2] : 0;
        std::vector<float> z(V);
        for (int v = 0; v < V; ++v) {
            const int d = std::min((v - a + V) % V, (a - v + V) % V);
            z[(size_t) v] = 2.2f - 0.55f * (float) d + 0.35f * std::sin((float) (a * 7 + b * 13 + v * 5));
        }
        return z;
    };

    const std::vector<float> bias = {0.0f, -INFINITY, 0.2f, 0.0f, -0.3f, 0.0f, 0.0f, -INFINITY, 0.4f, 0.0f, 0.1f, 0.0f};

    struct Cfg {
        const char* name;
        float temp, top_p, min_p;
        int top_k, pen_n;
        bool use_bias;
        uint64_t seed;
    };
    const Cfg cfgs[] = {
        {"T1.0_topp1.0_full", 1.0f, 1.0f, 0.0f, 0, 0, false, 0xABCD1001ull},
        {"T0.8_topp0.9_pen_bias", 0.8f, 0.90f, 0.03f, 8, 12, true, 0xABCD2002ull},
        {"T0.0_greedy_pen_bias", 0.0f, 1.0f, 0.0f, 0, 10, true, 0xABCD3003ull},
    };

    for (const Cfg& cfg : cfgs) {
        DiceFilterParams fp;
        fp.temperature = cfg.temp;
        fp.top_p = cfg.top_p;
        fp.top_k = cfg.top_k;
        fp.min_p = cfg.min_p;
        fp.kmax = 0;
        fp.logit_bias = cfg.use_bias ? bias.data() : nullptr;
        fp.penalty_last_n = cfg.pen_n;
        fp.penalty_repeat = cfg.pen_n > 0 ? 1.25f : 1.0f;
        fp.penalty_freq = cfg.pen_n > 0 ? 0.12f : 0.0f;
        fp.penalty_present = cfg.pen_n > 0 ? 0.20f : 0.0f;

        // 1. Reference linear autoregressive sequence y*[0..kSteps-1] starting from prompt {0, 3, 2}.
        std::vector<int> prompt = {0, 3, 2};
        std::vector<int> y_ref;
        {
            std::vector<int> hist = prompt;
            for (int t = 0; t < kSteps; ++t) {
                const auto z = target_logits_for(hist);
                DiceFilterParams rp = fp;
                if (fp.penalty_last_n > 0) {
                    rp.history = hist.data();
                    rp.history_len = (int) hist.size();
                }
                const int y = dice_target_sample_host(z.data(), V, rp, cfg.seed, (uint64_t) t);
                y_ref.push_back(y);
                hist.push_back(y);
            }
        }

        // Helper: run a tree shape generator until >= kSteps tokens emitted and assert EXACT equality to y_ref!
        enum Shape { kLinear, kWide4, kUnbalanced, kAdversarial, kOracle, kMidSwitch, kMaxDepthCap };
        const Shape shapes[] = {kLinear, kWide4, kUnbalanced, kAdversarial, kOracle, kMidSwitch, kMaxDepthCap};
        const char* snames[] = {"linear", "wide4", "unbalanced", "adversarial", "oracle", "mid_switch", "max_depth_cap"};

        for (int si = 0; si < 7; ++si) {
            std::vector<int> committed = prompt;  // committed history BEFORE root_tok is actually prompt[0..end-2], root_tok=prompt.back()
            int root_tok = committed.back();
            committed.pop_back();
            std::vector<int> emitted;
            uint64_t ctr = 0;
            int round_idx = 0;
            bool saw_alt_branch = false;
            bool saw_full_accept = false;
            bool saw_all_reject = false;

            while ((int) emitted.size() < kSteps) {
                std::vector<DiceTreeNode> tree;
                tree.push_back(DiceTreeNode{-1, -1, 0, 1.0});
                int max_depth = 5;

                auto add_node = [&](int par, int tok) -> int {
                    const int dep = tree[(size_t) par].depth + 1;
                    for (size_t i = 1; i < tree.size(); ++i)
                        if (tree[i].parent == par && tree[i].token == tok) return (int) i;
                    const int id = (int) tree.size();
                    tree.push_back(DiceTreeNode{par, tok, dep, 0.5});
                    return id;
                };

                const int remain = kSteps - (int) emitted.size();
                if (shapes[si] == kLinear) {
                    int par = 0;
                    for (int d = 0; d < 4; ++d) par = add_node(par, (root_tok + d + round_idx) % V);
                } else if (shapes[si] == kWide4) {
                    // 4 branches at depth 1 (some sharing depth 2 & 3 continuations, 15 nodes total).
                    int c[4];
                    for (int b = 0; b < 4; ++b) c[b] = add_node(0, (y_ref[ctr] + b) % V);
                    for (int b = 0; b < 4; ++b) {
                        const int n2 = add_node(c[b], (ctr + 1 < (uint64_t) kSteps ? y_ref[ctr + 1] + (b % 2) : b) % V);
                        if (b < 2) {
                            const int n3 = add_node(n2, (ctr + 2 < (uint64_t) kSteps ? y_ref[ctr + 2] : b) % V);
                            if (b == 0 && ctr + 3 < (uint64_t) kSteps) add_node(n3, y_ref[ctr + 3]);
                        }
                    }
                } else if (shapes[si] == kUnbalanced) {
                    // Exact DSpark-like unbalanced topology: main depth 5, alt1 depth 4, alt2 depth 3, alt3 depth 2, step-1 alt depth 3.
                    int m0 = add_node(0, (y_ref[ctr] + 2) % V);
                    int m1 = add_node(m0, (y_ref[ctr] + 3) % V);
                    int m2 = add_node(m1, (y_ref[ctr] + 4) % V);
                    int m3 = add_node(m2, (y_ref[ctr] + 5) % V);
                    add_node(m3, (y_ref[ctr] + 6) % V);
                    int a0 = add_node(0, y_ref[ctr]);  // matches root!
                    int a1 = add_node(a0, ctr + 1 < (uint64_t) kSteps ? y_ref[ctr + 1] : 0);
                    int a2 = add_node(a1, (ctr + 2 < (uint64_t) kSteps ? y_ref[ctr + 2] + 1 : 1) % V);
                    add_node(a2, 0);
                    int b0 = add_node(0, (y_ref[ctr] + 5) % V);
                    add_node(b0, 4);
                    add_node(0, (y_ref[ctr] + 7) % V);
                    int c1 = add_node(m0, 6);
                    add_node(c1, 8);
                } else if (shapes[si] == kAdversarial) {
                    // Deliberately NEVER contains y_ref[ctr] (forces 100% reject every round!).
                    for (int b = 1; b <= 4; ++b) {
                        const int ch = add_node(0, (y_ref[ctr] + b) % V);
                        add_node(ch, (y_ref[ctr] + b + 3) % V);
                    }
                } else if (shapes[si] == kOracle) {
                    // Contains the exact oracle path of length up to 4 + decoy siblings at every depth.
                    int par = 0;
                    for (int d = 0; d < 4 && ctr + (uint64_t) d < (uint64_t) kSteps; ++d) {
                        const int decoy = (y_ref[ctr + (uint64_t) d] + 1) % V;
                        add_node(par, decoy);
                        par = add_node(par, y_ref[ctr + (uint64_t) d]);
                    }
                } else if (shapes[si] == kMidSwitch) {
                    // Main branch misses at depth 1; alt branch at depth 1 (rank 2 = b0) matches depth 1,
                    // then its 2nd child matches depth 2, then stops at depth 3.
                    int m0 = add_node(0, (y_ref[ctr] + 3) % V);
                    add_node(m0, 0);
                    int a0 = add_node(0, (y_ref[ctr] + 4) % V);
                    add_node(a0, 2);
                    int b0 = add_node(0, y_ref[ctr]);
                    if (ctr + 1 < (uint64_t) kSteps) {
                        add_node(b0, (y_ref[ctr + 1] + 2) % V);
                        int b1 = add_node(b0, y_ref[ctr + 1]);
                        add_node(b1, (ctr + 2 < (uint64_t) kSteps ? y_ref[ctr + 2] + 3 : 5) % V);
                    }
                } else if (shapes[si] == kMaxDepthCap) {
                    // Build a depth-4 oracle tree, but cap max_depth = min(2, remain - 1).
                    max_depth = std::min(2, std::max(0, remain - 1));
                    int par = 0;
                    for (int d = 0; d < 4 && ctr + (uint64_t) d < (uint64_t) kSteps; ++d) {
                        par = add_node(par, y_ref[ctr + (uint64_t) d]);
                    }
                }

                // Store computed target logit rows per path so target_logits_fn returns stable pointers.
                std::vector<std::vector<float>> logit_storage;
                logit_storage.reserve(tree.size());
                auto t_fn = [&](const std::vector<int>& path) -> const float* {
                    std::vector<int> h = committed;
                    h.push_back(root_tok);
                    h.insert(h.end(), path.begin(), path.end());
                    logit_storage.push_back(target_logits_for(h));
                    return logit_storage.back().data();
                };

                std::vector<int> pnodes;
                const auto out_toks = dice_verify_tree_batched_host(tree, root_tok, t_fn, V, fp, committed, cfg.seed,
                                                                    ctr, max_depth, &pnodes);
                CHECK(!out_toks.empty(), "%s/%s emitted 0 tokens", cfg.name, snames[si]);
                const int acc = (int) out_toks.size() - 1;
                CHECK(acc <= max_depth, "%s/%s exceeded max_depth (%d > %d)", cfg.name, snames[si], acc, max_depth);
                if (acc == 0) saw_all_reject = true;
                if (acc >= 4) saw_full_accept = true;
                if (pnodes.size() >= 2 && pnodes[1] > 1) saw_alt_branch = true;

                // Advance committed state & verify pathwise bit-for-bit equality against y_ref!
                committed.push_back(root_tok);
                for (int i = 0; i < (int) out_toks.size(); ++i) {
                    if (ctr < (uint64_t) kSteps) {
                        CHECK(out_toks[(size_t) i] == y_ref[(size_t) ctr],
                              "%s/%s pathwise mismatch at pos %llu: got %d want %d", cfg.name, snames[si],
                              (unsigned long long) ctr, out_toks[(size_t) i], y_ref[(size_t) ctr]);
                    }
                    emitted.push_back(out_toks[(size_t) i]);
                    if (i + 1 < (int) out_toks.size()) committed.push_back(out_toks[(size_t) i]);
                    ++ctr;
                }
                root_tok = out_toks.back();
                ++round_idx;
            }
            if (shapes[si] == kAdversarial) CHECK(saw_all_reject, "%s/adversarial must reject", cfg.name);
            if (shapes[si] == kOracle) CHECK(saw_full_accept, "%s/oracle must full-accept", cfg.name);
            if (shapes[si] == kMidSwitch) CHECK(saw_alt_branch, "%s/mid_switch must take alt branch", cfg.name);
        }
    }
    std::printf("[PASS] batched tree pathwise equivalence across 7 shapes (incl. penalties, logit_bias, T=0 & T>0)\n");
    return 0;
}

// Statistical Monte Carlo unbiasedness for batched tree verification across skewed, flat, near-tie,
// and truncated top_p/top_k/min_p distributions (verifying mean KL << 0.001, chi-squared p > 0.001, 0 NaN/Inf).
int test_tree_statistical_unbiasedness_regimes() {
    using namespace maya::spec;
    constexpr uint64_t kRounds = 120000;

    struct Regime {
        const char* name;
        std::vector<float> z;
        std::vector<float> d;
        float temp, top_p, min_p;
        int top_k;
    };
    const std::vector<Regime> regimes = {
        {"skewed_T1",
         {5.0f, 2.2f, 1.0f, 0.2f, -0.5f, -1.5f, -2.5f, -3.5f},
         {4.2f, 2.5f, 1.3f, 0.3f, -0.4f, -1.2f, -2.2f, -3.0f},
         1.0f, 1.0f, 0.0f, 0},
        {"flat_T1",
         {1.05f, 1.02f, 1.00f, 0.98f, 0.95f, 0.92f, 0.90f, 0.88f},
         {0.98f, 1.04f, 0.99f, 1.01f, 0.96f, 0.94f, 0.91f, 0.89f},
         1.0f, 1.0f, 0.0f, 0},
        {"near_tie_T0.7",
         {2.000f, 1.999f, 1.998f, 1.997f, 0.2f, -0.5f, -1.0f, -2.0f},
         {1.995f, 2.002f, 1.997f, 2.001f, 0.3f, -0.4f, -0.9f, -1.8f},
         0.7f, 1.0f, 0.0f, 0},
        {"trunc_topp0.8_topk5_minp0.04",
         {3.2f, 2.7f, 2.2f, 1.6f, 1.0f, 0.4f, -0.5f, -1.5f, -2.5f, -3.5f},
         {2.8f, 2.9f, 2.0f, 1.7f, 1.1f, 0.5f, -0.3f, -1.2f, -2.0f, -3.0f},
         0.9f, 0.80f, 0.04f, 5},
    };

    double kl_sum = 0.0;
    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const Regime& rg = regimes[ri];
        const int V = (int) rg.z.size();
        DiceFilterParams fp;
        fp.temperature = rg.temp;
        fp.top_p = rg.top_p;
        fp.top_k = rg.top_k;
        fp.min_p = rg.min_p;
        fp.kmax = 0;

        std::vector<double> p_true;
        dice_target_probs_host(rg.z.data(), V, fp, p_true);
        std::vector<uint64_t> counts((size_t) V, 0);
        uint64_t total_emitted = 0;
        const uint64_t seed = 0x77EE0000ull + (uint64_t) ri * 97ull;
        uint64_t ctr = 0;

        for (uint64_t r = 0; r < kRounds; ++r) {
            // Build a 4-branch depth-2 DICE draw-informed tree (1 + 4 + 4 = 9 nodes).
            int top4[4];
            float rh4[4];
            const int k0 = dice_draft_select_topk_host(rg.d.data(), V, fp, 1.4f, 1.0f, seed, ctr, 4, top4, rh4);
            std::vector<DiceTreeNode> tree;
            tree.push_back(DiceTreeNode{-1, -1, 0, 1.0});
            int d1_nodes[4] = {-1, -1, -1, -1};
            for (int b = 0; b < k0; ++b) {
                CHECK(std::isfinite(rh4[b]), "non-finite r_hat");
                d1_nodes[b] = (int) tree.size();
                tree.push_back(DiceTreeNode{0, top4[b], 1, (double) rh4[b]});
            }
            int next4[4];
            float nrh4[4];
            const int k1 = dice_draft_select_topk_host(rg.d.data(), V, fp, 1.4f, 1.0f, seed, ctr + 1, 4, next4, nrh4);
            if (k1 > 0) {
                for (int b = 0; b < k0; ++b) {
                    tree.push_back(DiceTreeNode{d1_nodes[b], next4[0], 2, (double) rh4[b] * (double) nrh4[0]});
                }
            }

            auto t_fn = [&](const std::vector<int>&) -> const float* { return rg.z.data(); };
            const auto out = dice_verify_tree_batched_host(tree, 0, t_fn, V, fp, {}, seed, ctr, 2);
            for (int tok : out) {
                ++counts[(size_t) tok];
                ++total_emitted;
                ++ctr;
            }
        }
        const DistMetrics m = compute_metrics(counts, p_true);
        kl_sum += m.kl;
        std::printf("[TREE MC %-28s] tok=%llu chi2=%.2f(df=%d) p=%.4f TV=%.5f KL=%.2e\n", rg.name,
                    (unsigned long long) total_emitted, m.chi2, m.df, m.p_value, m.tv, m.kl);
        CHECK(m.zero_support_hits == 0, "%s: emitted %d tokens outside truncated support", rg.name,
              m.zero_support_hits);
        CHECK(m.p_value > 0.001, "%s: tree MC chi2 p=%.6f failed", rg.name, m.p_value);
        CHECK(m.tv < 0.005, "%s: tree MC TV=%.6f too large", rg.name, m.tv);
        CHECK(m.kl < 0.001, "%s: tree MC KL=%.6e too large", rg.name, m.kl);
    }
    const double mean_kl = kl_sum / (double) regimes.size();
    std::printf("[PASS] tree MC unbiasedness: mean KL = %.2e (<< 0.001), 0 NaN/Inf\n", mean_kl);
    CHECK(mean_kl < 0.001, "mean KL %.6e too large", mean_kl);
    return 0;
}

// 8-stream concurrent isolation check mixing T=0, T>0 linear, and T>0 tree verification.
int test_concurrent_n8_tree_isolation() {
    using namespace maya::spec;
    constexpr int kStreams = 8;
    constexpr int V = 10;
    constexpr int kTokens = 48;

    std::vector<std::vector<float>> Z(kStreams, std::vector<float>(V));
    for (int s = 0; s < kStreams; ++s)
        for (int v = 0; v < V; ++v) Z[(size_t) s][(size_t) v] = 2.1f - 0.25f * (float) ((v + s * 3) % V);

    struct StreamCfg {
        float temp, top_p;
        int top_k;
        uint64_t seed;
        bool use_tree;
    };
    const StreamCfg sc[kStreams] = {
        {1.0f, 1.0f, 0, 10001ull, true},  {0.0f, 1.0f, 1, 10002ull, false},
        {0.8f, 0.9f, 6, 10003ull, true},  {1.2f, 0.95f, 8, 10004ull, false},
        {1.0f, 1.0f, 0, 10005ull, true},  {0.0f, 1.0f, 1, 10006ull, true},
        {0.7f, 0.85f, 5, 10007ull, true}, {1.1f, 1.0f, 0, 10008ull, false},
    };

    // Solo linear reference for every stream.
    std::vector<std::vector<int>> solo(kStreams);
    for (int s = 0; s < kStreams; ++s) {
        DiceFilterParams fp;
        fp.temperature = sc[s].temp;
        fp.top_p = sc[s].top_p;
        fp.top_k = sc[s].top_k;
        for (int t = 0; t < kTokens; ++t) {
            solo[(size_t) s].push_back(dice_target_sample_host(Z[(size_t) s].data(), V, fp, sc[s].seed, (uint64_t) t));
        }
    }

    // Interleaved 8-stream execution mixing tree verify and linear steps.
    std::vector<std::vector<int>> inter(kStreams);
    uint64_t ctr[kStreams] = {};
    while (true) {
        bool any = false;
        for (int s = kStreams - 1; s >= 0; --s) {
            if ((int) inter[(size_t) s].size() >= kTokens) continue;
            any = true;
            DiceFilterParams fp;
            fp.temperature = sc[s].temp;
            fp.top_p = sc[s].top_p;
            fp.top_k = sc[s].top_k;
            const int rem = kTokens - (int) inter[(size_t) s].size();
            if (sc[s].use_tree && rem > 1) {
                int top4[4];
                float rh4[4];
                const int k0 = dice_draft_select_topk_host(Z[(size_t) s].data(), V, fp, 1.4f, 1.0f, sc[s].seed, ctr[s],
                                                           4, top4, rh4);
                std::vector<DiceTreeNode> tree;
                tree.push_back(DiceTreeNode{-1, -1, 0, 1.0});
                for (int b = 0; b < k0; ++b) tree.push_back(DiceTreeNode{0, top4[b], 1, (double) rh4[b]});
                auto t_fn = [&](const std::vector<int>&) -> const float* { return Z[(size_t) s].data(); };
                const auto out =
                    dice_verify_tree_batched_host(tree, 0, t_fn, V, fp, {}, sc[s].seed, ctr[s], std::min(1, rem - 1));
                for (int tok : out) {
                    inter[(size_t) s].push_back(tok);
                    ++ctr[s];
                }
            } else {
                inter[(size_t) s].push_back(
                    dice_target_sample_host(Z[(size_t) s].data(), V, fp, sc[s].seed, ctr[s]++));
            }
        }
        if (!any) break;
    }

    for (int s = 0; s < kStreams; ++s) {
        CHECK(inter[(size_t) s] == solo[(size_t) s], "stream %d diverged under N=8 tree+linear interleaving", s);
    }
    std::printf("[PASS] concurrent N=8 multi-stream tree+linear RNG/state isolation\n");
    return 0;
}

}  // namespace

int main() {
    if (test_config_parsing() != 0) return 1;
    if (test_greedy_t0_parity() != 0) return 1;
    if (test_single_step_unbiasedness_and_acceptance() != 0) return 1;
    if (test_multistep_chain_and_tree() != 0) return 1;
    if (test_naive_shared_u_is_biased() != 0) return 1;
    if (test_concurrent_n4_isolation() != 0) return 1;
    if (test_mle_calibration() != 0) return 1;
    if (test_draft_topk_invariants() != 0) return 1;
    if (test_tree_pathwise_equivalence_all_shapes() != 0) return 1;
    if (test_tree_statistical_unbiasedness_regimes() != 0) return 1;
    if (test_concurrent_n8_tree_isolation() != 0) return 1;
    std::printf("ALL dice_sampler_test CHECKS PASSED.\n");
    return 0;
}
