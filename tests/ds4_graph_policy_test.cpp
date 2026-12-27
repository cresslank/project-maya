// tests/ds4_graph_policy_test.cpp - Host unit tests for MAYA_DS4_GRAPHS=1 eligibility (including 2-GPU serial
// pipeline), bucket keying, and deterministic graph invalidation on DS4_GLOBAL_POOL / DS4_KV_ELASTIC / mode changes.
#include "ds4_graph_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(expr)                                                                                    \
    do {                                                                                               \
        if (!(expr)) {                                                                                 \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

namespace {

using namespace maya::ds4;

GraphGateInput make_valid_2gpu_serial() {
    GraphGateInput in{};
    in.env_on = true;
    in.n_devs = 2;
    in.par = false;
    in.host_xfer_on = false;
    in.worker_count = 2;
    return in;
}

void test_gate_eligibility() {
    // 2-GPU serial pipeline (kdesk: 2x RTX PRO 6000, tp=1, !par) is now ELIGIBLE.
    const GraphGateInput serial2 = make_valid_2gpu_serial();
    CHECK(graph_gate_reject_reason(serial2) == nullptr);
    CHECK(graph_use_dev_threads(2, false));

    // Single-GPU (bailey) stays eligible and does not force worker threads.
    GraphGateInput single = serial2;
    single.n_devs = 1;
    single.worker_count = 0;
    CHECK(graph_gate_reject_reason(single) == nullptr);
    CHECK(!graph_use_dev_threads(1, false));

    // TP (par=true) stays eligible and uses per-device threads.
    GraphGateInput tp2 = serial2;
    tp2.par = true;
    CHECK(graph_gate_reject_reason(tp2) == nullptr);
    CHECK(graph_use_dev_threads(2, true));

    // Env off stays opt-in (rejected).
    {
        auto g = serial2;
        g.env_on = false;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    // Missing worker threads or host-only xfer rejected on multi-GPU.
    {
        auto g = serial2;
        g.worker_count = 0;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.host_xfer_on = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    // Existing rejection gates preserved.
    {
        auto g = serial2;
        g.helper_n = 1;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.part_link = true;
        CHECK(graph_gate_reject_reason(g) == nullptr);
    }
    {
        auto g = serial2;
        g.pool_prof = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.prof_on = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.has_dump = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.hip_exl3 = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.legacy_exl3 = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.lane_par = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.ln_win = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.ln_zc_nowait = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.x_early = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.topk_or_index_check = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.ablate = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
    {
        auto g = serial2;
        g.sync_decode = true;
        CHECK(graph_gate_reject_reason(g) != nullptr);
    }
}

void test_epoch_invalidation_and_bucket_keys() {
    GraphEpochTracker tr;
    CHECK(tr.invalidate_on_vram_tab);
    CHECK(tr.kv_vmm_epoch == 0 && tr.vram_tab_epoch == 0);

    GraphBucketKey base{};
    base.seq = 0;
    base.T = 6;
    base.n_logits = 6;
    base.spec = true;
    base.head_fast = false;
    base.comp_phase = 0x1234ull;
    base.host_free_hash = 0x5678ull;
    base.kv_vmm_epoch = tr.kv_vmm_epoch;
    base.vram_tab_epoch = tr.effective_vram_epoch();
    base.ptr_hash = 0x9abcull;

    // DS4_GLOBAL_POOL=1 vram_tab change (steal / fill / migration / dynamic slot update) invalidates deterministically.
    CHECK(tr.note_vram_tab_change());
    CHECK(tr.vram_tab_epoch == 1 && tr.invalidations_vram == 1);
    GraphBucketKey after_vram = base;
    after_vram.vram_tab_epoch = tr.effective_vram_epoch();
    CHECK(after_vram != base);

    // DS4_KV_ELASTIC=1 grow / shrink / remap invalidates deterministically.
    CHECK(tr.note_kv_vmm_change());
    CHECK(tr.kv_vmm_epoch == 1 && tr.invalidations_kv == 1);
    GraphBucketKey after_kv = after_vram;
    after_kv.kv_vmm_epoch = tr.kv_vmm_epoch;
    CHECK(after_kv != after_vram);

    // Prefill / vision tail borrow invalidates deterministically.
    CHECK(tr.note_borrow_change());
    CHECK(tr.kv_vmm_epoch == 2 && tr.invalidations_borrow == 1);
    GraphBucketKey after_borrow = after_kv;
    after_borrow.kv_vmm_epoch = tr.kv_vmm_epoch;
    CHECK(after_borrow != after_kv);

    // Active batch size (T, n_logits), sequence slot (seq, ptr_hash), draft/verify mode (spec),
    // host_free transition (static swap crossing n_vram == n_exp), and compressor phase all distinct.
    {
        auto k = base;
        k.seq = 3;
        CHECK(k != base);
    }
    {
        auto k = base;
        k.T = 1;
        CHECK(k != base);
    }
    {
        auto k = base;
        k.n_logits = 1;
        CHECK(k != base);
    }
    {
        auto k = base;
        k.spec = false;
        CHECK(k != base);
    }
    {
        auto k = base;
        k.head_fast = true;
        CHECK(k != base);
    }
    {
        auto k = base;
        k.comp_phase ^= 1ull;
        CHECK(k != base);
    }
    {
        auto k = base;
        k.host_free_hash ^= 1ull;
        CHECK(k != base);
    }
    {
        auto k = base;
        k.ptr_hash = graph_hash_ptr(base.ptr_hash, &base);
        CHECK(k != base);
    }

    // Opt-out MAYA_DS4_GRAPHS_VRAM_EPOCH=0: vram_tab updates do not invalidate, while KV VMM and borrow still ALWAYS do.
    GraphEpochTracker tr_novram;
    tr_novram.invalidate_on_vram_tab = false;
    CHECK(!tr_novram.note_vram_tab_change());
    CHECK(tr_novram.effective_vram_epoch() == 0);
    CHECK(tr_novram.invalidations_vram == 0);
    CHECK(tr_novram.note_kv_vmm_change());
    CHECK(tr_novram.kv_vmm_epoch == 1 && tr_novram.invalidations_kv == 1);
    CHECK(tr_novram.note_borrow_change());
    CHECK(tr_novram.kv_vmm_epoch == 2 && tr_novram.invalidations_borrow == 1);
}

}  // namespace

int main() {
    test_gate_eligibility();
    test_epoch_invalidation_and_bucket_keys();
    std::puts("ds4_graph_policy_test: PASS");
    return 0;
}
