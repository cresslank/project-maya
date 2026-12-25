// src/ds4/ds4_mv_any.hpp - dispatch a GEMV batch between the dense (GGUF) and EXL3 kernels.
//
// Shared by src/ds4/ds4_model.cu and tests/ds4_mv_any_test.cpp (CPU-only, no GPU headers).
#pragma once

#include <cstddef>

namespace maya::ds4 {

/// Slice a GEMV batch along columns into chunks of at most kMaxCols so backends with a per-launch column cap
/// (e.g. EXL3 / GGUF kMaxMvCols = 16) serve windows up to kWin = 32 without extra kernel templates or OOB scratch.
/// When every job already has ncol <= kMaxCols, forwards (j, n, pre) untouched with zero copying.
template <int kMaxJobs, int kMaxCols, class Job, class Pre, class RunFn>
bool mv_any_chunked(const Job* j, int n, const Pre* pre, RunFn&& run) {
    if (n <= 0 || n > kMaxJobs) return false;
    int max_c = 0;
    for (int i = 0; i < n; ++i) {
        if (j[i].ncol < 1) return false;
        if (j[i].ncol > max_c) max_c = j[i].ncol;
    }
    if (max_c <= kMaxCols) return run(j, n, pre);
    Job sub[kMaxJobs];
    for (int c0 = 0; c0 < max_c; c0 += kMaxCols) {
        int ns = 0;
        int slice_c = 0;
        for (int i = 0; i < n; ++i) {
            if (c0 >= j[i].ncol) continue;
            Job s = j[i];
            if (s.m == nullptr || s.xf == nullptr || s.y == nullptr) return false;
            const int nc = j[i].ncol - c0 < kMaxCols ? j[i].ncol - c0 : kMaxCols;
            const size_t xcs = s.xf_cs != 0 ? s.xf_cs : (size_t) s.m->k;
            const size_t ycs = s.y_cs != 0 ? s.y_cs : (size_t) s.m->n;
            s.xf = s.xf + (size_t) c0 * xcs;
            s.y = s.y + (size_t) c0 * ycs;
            s.ncol = nc;
            if (nc > slice_c) slice_c = nc;
            sub[ns++] = s;
        }
        Pre sp{};
        const Pre* p = nullptr;
        if (pre != nullptr && c0 + slice_c <= pre->rows) {
            sp = *pre;
            sp.x = pre->x + (size_t) c0 * (size_t) pre->k;
            sp.q = pre->q + (size_t) c0 * (size_t) pre->k;
            sp.d = pre->d + (size_t) c0 * (size_t) (pre->k / 32);
            sp.rows = slice_c;
            p = &sp;
        }
        if (!run(sub, ns, p)) return false;
    }
    return true;
}

/// Run j[0..n) split by matrix format: jobs with fmt != 0 (GGUF / dense) go to dense_mv, jobs with fmt == 0 (EXL3)
/// go to exl3_mv, each callback once with its jobs in their original order.  Homogeneous batches pass j through
/// directly without copying.  pre reaches dense_mv only (gg::mv's q8_round input; x3::mv reads the f32 input).  An
/// empty group is not called; an empty or oversized batch, or a failed launch, returns false.
template <int kMax, class Job, class Pre, class DenseMv, class Exl3Mv>
bool mv_any_dispatch(const Job* j, int n, const Pre* pre, DenseMv&& dense_mv, Exl3Mv&& exl3_mv) {
    if (n <= 0 || n > kMax) return false;
    int nd = 0, ne = 0;
    for (int i = 0; i < n; ++i) {
        if (j[i].m->fmt != 0) ++nd;
        else ++ne;
    }
    if (ne == 0) return dense_mv(j, n, pre);
    if (nd == 0) return exl3_mv(j, n);
    Job dense[kMax], exl3[kMax];
    int id = 0, ie = 0;
    for (int i = 0; i < n; ++i) {
        if (j[i].m->fmt != 0) dense[id++] = j[i];
        else exl3[ie++] = j[i];
    }
    if (!dense_mv(dense, id, pre)) return false;
    if (!exl3_mv(exl3, ie)) return false;
    return true;
}

}  // namespace maya::ds4
