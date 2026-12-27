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

    // Multi-seq bucket separation and DraftGraphBucketKey equality/invalidation.
    {
        auto m0 = base;
        m0.multi = true;
        m0.seq = 0xFFFFFFFFu;
        m0.multi_shape_hash = 0xabc1ull;
        CHECK(m0 != base);
        auto m1 = m0;
        m1.multi_shape_hash = 0xabc2ull;
        CHECK(m1 != m0);
        auto m2 = m0;
        m2.vram_tab_epoch = 1;
        CHECK(m2 != m0);
    }
    {
        DraftGraphBucketKey d0{};
        d0.n = 4;
        d0.T = 5;
        d0.host_free_hash = 0x11ull;
        d0.kv_vmm_epoch = 0;
        d0.vram_tab_epoch = 0;
        d0.ptr_hash = 0x22ull;
        DraftGraphBucketKey d1 = d0;
        CHECK(d1 == d0);
        d1.n = 2;
        CHECK(d1 != d0);
        d1 = d0;
        d1.T = 3;
        CHECK(d1 != d0);
        d1 = d0;
        d1.host_free_hash ^= 1ull;
        CHECK(d1 != d0);
        d1 = d0;
        d1.kv_vmm_epoch = 1;
        CHECK(d1 != d0);
        d1 = d0;
        d1.vram_tab_epoch = 1;
        CHECK(d1 != d0);
        d1 = d0;
        d1.ptr_hash ^= 1ull;
        CHECK(d1 != d0);
    }
}

void test_elastic_surplus_plan() {
    constexpr size_t kMiB = 1024ull * 1024ull;
    constexpr size_t kGran = 2ull * kMiB;

    // Bailey K=28 case: surplus (2.41 GiB) covers static pad (320 MiB) + unmapped KV (1000 MiB) with 0 carving.
    {
        const auto p = plan_elastic_surplus(2410ull * kMiB, 320ull * kMiB, 1000ull * kMiB, 1080ull * kMiB, kGran);
        CHECK(p.pad_from_surplus == 320ull * kMiB);
        CHECK(p.static_pad_rem == 0);
        CHECK(p.pre_chunks == 500);
        CHECK(p.pre_bytes == 1000ull * kMiB);
        CHECK(p.rem_target_reclaim == 0);
        CHECK(p.surplus_left == 1090ull * kMiB);
    }
    // Kdesk case: zero surplus -> full target_reclaim carved, 0 pre-funded.
    {
        const auto p = plan_elastic_surplus(0, 320ull * kMiB, 1000ull * kMiB, 1080ull * kMiB, kGran);
        CHECK(p.pad_from_surplus == 0);
        CHECK(p.static_pad_rem == 320ull * kMiB);
        CHECK(p.pre_chunks == 0);
        CHECK(p.pre_bytes == 0);
        CHECK(p.rem_target_reclaim == 1080ull * kMiB);
        CHECK(p.surplus_left == 0);
    }
    // Partial surplus case: covers static pad + part of unmapped KV (odd byte aligned down to 2 MiB chunk).
    {
        const auto p = plan_elastic_surplus(501ull * kMiB, 200ull * kMiB, 1000ull * kMiB, 1080ull * kMiB, kGran);
        CHECK(p.pad_from_surplus == 200ull * kMiB);
        CHECK(p.static_pad_rem == 0);
        CHECK(p.pre_chunks == 150);
        CHECK(p.pre_bytes == 300ull * kMiB);
        CHECK(p.surplus_left == 1ull * kMiB);
        CHECK(p.rem_target_reclaim == 780ull * kMiB);
    }
    // Surplus smaller than static pad: pad partially absorbed, 0 pre-funded.
    {
        const auto p = plan_elastic_surplus(100ull * kMiB, 320ull * kMiB, 1000ull * kMiB, 1080ull * kMiB, kGran);
        CHECK(p.pad_from_surplus == 100ull * kMiB);
        CHECK(p.static_pad_rem == 220ull * kMiB);
        CHECK(p.pre_chunks == 0);
        CHECK(p.pre_bytes == 0);
        CHECK(p.surplus_left == 0);
        CHECK(p.rem_target_reclaim == 1080ull * kMiB);
    }
    // Partial surplus with el_pad_reserve_bytes: holds back reserve so el_slabs don't trim static experts.
    {
        const auto p =
            plan_elastic_surplus(501ull * kMiB, 200ull * kMiB, 1000ull * kMiB, 1080ull * kMiB, kGran, 24ull * kMiB);
        CHECK(p.pad_from_surplus == 200ull * kMiB);
        CHECK(p.static_pad_rem == 0);
        CHECK(p.pre_chunks == (301ull * kMiB - 24ull * kMiB) / kGran);
        CHECK(p.pre_bytes == 276ull * kMiB);
        CHECK(p.surplus_left >= 24ull * kMiB);
        CHECK(p.rem_target_reclaim == 804ull * kMiB);
    }
    // Full surplus with el_pad_reserve_bytes: reserve NOT deducted because el_k == 0.
    {
        const auto p =
            plan_elastic_surplus(2410ull * kMiB, 320ull * kMiB, 1000ull * kMiB, 1080ull * kMiB, kGran, 24ull * kMiB);
        CHECK(p.pre_bytes == 1000ull * kMiB);
        CHECK(p.pre_chunks == 500);
        CHECK(p.rem_target_reclaim == 0);
        CHECK(p.surplus_left == 1090ull * kMiB);
    }
}

}  // namespace

int main() {
    test_gate_eligibility();
    test_epoch_invalidation_and_bucket_keys();
    test_elastic_surplus_plan();
    std::puts("ds4_graph_policy_test: PASS");
    return 0;
}
