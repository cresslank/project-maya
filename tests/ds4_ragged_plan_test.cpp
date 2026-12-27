// tests/ds4_ragged_plan_test.cpp - Unit tests for ragged multi-sequence prefill batch packing.
#include "ds4_ragged_plan.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using maya::ds4::RaggedBatchPlan;
using maya::ds4::RaggedCand;
using maya::ds4::plan_ragged_batch;

static void check_8x512() {
    std::vector<RaggedCand> c;
    for (int i = 0; i < 8; ++i) c.push_back({i, i, 512, false, false, false});
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.size() == 8);
    assert(p.total_tokens == 4096);
    for (int i = 0; i < 8; ++i) assert(p.picked[(size_t) i] == i);
}

static void check_8x1024() {
    std::vector<RaggedCand> c;
    for (int i = 0; i < 8; ++i) c.push_back({i, i, 1024, false, false, false});
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.size() == 8);
    assert(p.total_tokens == 8192);
}

static void check_4x2048() {
    std::vector<RaggedCand> c;
    for (int i = 0; i < 4; ++i) c.push_back({i, i, 2048, false, false, false});
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.size() == 4);
    assert(p.total_tokens == 8192);
}

static void check_4x4096_packs_2() {
    std::vector<RaggedCand> c;
    for (int i = 0; i < 4; ++i) c.push_back({i, i, 4096, false, false, false});
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.size() == 2);
    assert(p.picked[0] == 0 && p.picked[1] == 1);
    assert(p.total_tokens == 8192);
}

static void check_8x1028_packs_7() {
    std::vector<RaggedCand> c;
    for (int i = 0; i < 8; ++i) c.push_back({i, i, 1028, false, false, false});
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.size() == 7);
    assert(p.total_tokens == 7 * 1028);
}

static void check_mixed_short_and_huge() {
    std::vector<RaggedCand> c = {
        {0, 0, 20000, false, false, false},
        {1, 1, 512, false, false, false},
        {2, 2, 512, false, false, false},
    };
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.size() == 2);
    assert(p.picked[0] == 1 && p.picked[1] == 2);
    assert(p.total_tokens == 1024);
}

static void check_below_min_total() {
    std::vector<RaggedCand> c = {
        {0, 0, 128, false, false, false},
        {1, 1, 128, false, false, false},
    };
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.empty());
    assert(p.total_tokens == 0);
}

static void check_exclusions_and_dups() {
    std::vector<RaggedCand> c = {
        {0, 0, 600, true, false, false},   // picture
        {1, 1, 600, false, true, false},   // stopped
        {2, 2, 600, false, false, true},   // done
        {3, 3, 600, false, false, false},  // ok
        {4, 3, 600, false, false, false},  // duplicate seq
        {5, 4, 0, false, false, false},    // empty seg
        {6, 5, 700, false, false, false},  // ok
    };
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 8);
    assert(p.picked.size() == 2);
    assert(p.picked[0] == 3 && p.picked[1] == 6);
    assert(p.total_tokens == 1300);
}

static void check_max_seqs_cap() {
    std::vector<RaggedCand> c;
    for (int i = 0; i < 8; ++i) c.push_back({i, i, 256, false, false, false});
    const RaggedBatchPlan p = plan_ragged_batch(c, 8192, 512, 4);
    assert(p.picked.size() == 4);
    assert(p.total_tokens == 1024);
}

int main() {
    check_8x512();
    check_8x1024();
    check_4x2048();
    check_4x4096_packs_2();
    check_8x1028_packs_7();
    check_mixed_short_and_huge();
    check_below_min_total();
    check_exclusions_and_dups();
    check_max_seqs_cap();
    std::printf("ds4_ragged_plan_test: ok\n");
    return 0;
}
