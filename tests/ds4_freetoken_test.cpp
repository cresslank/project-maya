// Unit tests for FreeToken semantic prefix checkpoint anchors (src/ds4/ds4_freetoken.hpp; no GPU).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_freetoken.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using maya::ds4::detect_semantic_anchors;
using maya::ds4::freetoken_best_prefix;
using maya::ds4::freetoken_mark_plan;
using maya::ds4::freetoken_mark_victim;
using maya::ds4::kAnchorShared;
using maya::ds4::kAnchorTail;
using maya::ds4::kAnchorThink;
using maya::ds4::kAnchorTool;
using maya::ds4::kAnchorTurn;
using maya::ds4::mark_victim;
using maya::ds4::FreeTokenConfig;
using maya::ds4::MarkAt;
using maya::ds4::MarkUse;

namespace {

const std::map<std::string, std::string>* g_env = nullptr;
const char* fake_getenv(const char* k) {
    if (g_env == nullptr || k == nullptr) return nullptr;
    auto it = g_env->find(k);
    return it == g_env->end() ? nullptr : it->second.c_str();
}

}  // namespace

int main() {
    constexpr int32_t kUser = 1001;
    constexpr int32_t kAsst = 1002;
    constexpr int32_t kSys = 1003;
    constexpr int32_t kTool = 1004;
    constexpr int32_t kThinkOpen = 1005;
    constexpr int32_t kThinkEnd = 1006;
    constexpr int32_t kCustom = 1007;

    // 1. Default off and env parsing for delimiter lists.
    {
        std::map<std::string, std::string> env;
        g_env = &env;
        auto cfg = FreeTokenConfig::from_env(fake_getenv);
        assert(!cfg.enabled);
        assert(!cfg.has_delimiters());

        env["DS4_FREETOKEN_MARKS"] = "1";
        env["DS4_FREETOKEN_MIN_POS"] = "512";
        env["DS4_FREETOKEN_MIN_GAP"] = "128";
        env["DS4_FREETOKEN_USER_IDS"] = "1001, 1001";
        env["DS4_FREETOKEN_ASSISTANT_IDS"] = "1002";
        env["DS4_FREETOKEN_SYSTEM_IDS"] = "1003";
        env["DS4_FREETOKEN_TOOL_IDS"] = "1004";
        env["DS4_FREETOKEN_THINK_IDS"] = "1005,1006";
        env["DS4_FREETOKEN_DELIM_IDS"] = "1007";
        cfg = FreeTokenConfig::from_env(fake_getenv);
        assert(cfg.enabled && cfg.has_delimiters());
        assert(cfg.min_pos == 512 && cfg.min_gap == 128);
        assert(cfg.user_ids.size() == 1 && cfg.user_ids[0] == kUser);
        assert(cfg.think_ids.size() == 2);

        env.clear();
        env["MAYA_DS4_FREETOKEN_MARKS"] = "1";
        env["MAYA_DS4_FREETOKEN_MIN_POS"] = "256";
        env["MAYA_DS4_FREETOKEN_MIN_GAP"] = "64";
        env["MAYA_DS4_FREETOKEN_USER_IDS"] = "2001";
        env["MAYA_DS4_FREETOKEN_THINK_IDS"] = "2005";
        cfg = FreeTokenConfig::from_env(fake_getenv);
        assert(cfg.enabled && cfg.min_pos == 256 && cfg.min_gap == 64);
        assert(cfg.user_ids.size() == 1 && cfg.user_ids[0] == 2001);
        assert(cfg.think_ids.size() == 1 && cfg.think_ids[0] == 2005);
        g_env = nullptr;
    }

    // 2. Semantic boundary detection + image span snapping + [from, total - 1) clamping.
    {
        FreeTokenConfig cfg;
        cfg.enabled = true;
        cfg.min_pos = 100;
        cfg.min_gap = 50;
        cfg.user_ids = {kUser};
        cfg.assistant_ids = {kAsst};
        cfg.system_ids = {kSys};
        cfg.tool_ids = {kTool};
        cfg.think_ids = {kThinkOpen, kThinkEnd};
        cfg.delim_ids = {kCustom};

        std::vector<int32_t> ids(1500, 1);
        ids[50] = kThinkOpen;     // before min_pos: ignored
        ids[200] = kUser;         // first user >= min_pos: Shared
        ids[400] = kAsst;         // Turn
        ids[500] = kThinkOpen;    // Think
        ids[650] = kThinkEnd;     // Think
        ids[800] = kTool;         // Tool
        ids[950] = kCustom;       // Turn (custom delim)
        ids[1150] = kUser;        // Turn (inside image span [1100, 1200) -> snapped to 1100)
        ids[1300] = kSys;         // Turn
        ids[1499] = kUser;        // last token (total - 1): excluded

        auto anchors = detect_semantic_anchors(ids, cfg, 0, (int64_t) ids.size(), {{1100, 100}});
        assert(anchors.size() == 8);
        assert(anchors[0].pos == 200 && anchors[0].shared && anchors[0].prio == kAnchorShared);
        assert(anchors[1].pos == 400 && !anchors[1].shared && anchors[1].prio == kAnchorTurn);
        assert(anchors[2].pos == 500 && anchors[2].prio == kAnchorThink);
        assert(anchors[3].pos == 650 && anchors[3].prio == kAnchorThink);
        assert(anchors[4].pos == 800 && anchors[4].prio == kAnchorTool);
        assert(anchors[5].pos == 950 && anchors[5].prio == kAnchorTurn);
        assert(anchors[6].pos == 1100 && anchors[6].prio == kAnchorTurn);
        assert(anchors[7].pos == 1300 && anchors[7].prio == kAnchorTurn);
    }

    // 3. Disabled mode matches legacy mark_plan exactly.
    {
        FreeTokenConfig off;
        off.enabled = false;
        std::vector<int32_t> ids(2000, 1);
        ids[300] = kUser;
        auto legacy = maya::ds4::mark_plan({400, 800, 1200}, 200, 0, 2000, 3, 16);
        auto ft = freetoken_mark_plan({400, 800, 1200}, {kAnchorTail, kAnchorThink, kAnchorTurn}, 200, 1200, ids, 0,
                                      2000, 3, 16, off);
        assert(legacy.size() == ft.size());
        for (size_t i = 0; i < legacy.size(); ++i)
            assert(legacy[i].pos == ft[i].pos && legacy[i].shared == ft[i].shared);
    }

    // 4. Gap clustering retains higher-priority semantic anchor over nearby lower-priority anchor.
    {
        FreeTokenConfig cfg;
        cfg.enabled = true;
        cfg.min_pos = 0;
        cfg.min_gap = 256;
        std::vector<int32_t> ids(2000, 1);
        // Cluster around 500..600 (< 256 apart): Tail at 500, Think at 520, Tool at 550, Turn at 600 -> Turn at 600 wins!
        auto plan = freetoken_mark_plan({500, 520, 550, 600}, {kAnchorTail, kAnchorThink, kAnchorTool, kAnchorTurn},
                                        -1, 500, ids, 0, 2000, 4, 256, cfg);
        assert(plan.size() == 1);
        assert(plan[0].pos == 600 && plan[0].prio == kAnchorTurn && !plan[0].shared);

        // Shared beats Turn within the same cluster.
        auto plan2 = freetoken_mark_plan({500}, {kAnchorTurn}, 550, -1, ids, 0, 2000, 4, 256, cfg);
        assert(plan2.size() == 1);
        assert(plan2[0].pos == 550 && plan2[0].shared && plan2[0].prio == kAnchorShared);
    }

    // 5. Cap enforcement retains Shared > Turn > Tool > Think > Tail (latest within same prio).
    {
        FreeTokenConfig cfg;
        cfg.enabled = true;
        cfg.min_pos = 0;
        cfg.min_gap = 64;
        std::vector<int32_t> ids(5000, 1);
        // Candidate positions (all > 64 apart):
        //   200 (Shared)
        //   600 (Turn)
        //   1000 (Think)
        //   1400 (Tool)
        //   1800 (Turn)
        //   2200 (Tail)
        // With cap=4: keeps Shared(200), Turn(600), Tool(1400), Turn(1800); drops Tail(2200) and Think(1000)!
        auto plan = freetoken_mark_plan({600, 1000, 1400, 1800, 2200},
                                        {kAnchorTurn, kAnchorThink, kAnchorTool, kAnchorTurn, kAnchorTail},
                                        200, 2200, ids, 0, 5000, 4, 64, cfg);
        assert(plan.size() == 4);
        assert(plan[0].pos == 200 && plan[0].shared && plan[0].prio == kAnchorShared);
        assert(plan[1].pos == 600 && plan[1].prio == kAnchorTurn);
        assert(plan[2].pos == 1400 && plan[2].prio == kAnchorTool);
        assert(plan[3].pos == 1800 && plan[3].prio == kAnchorTurn);
    }

    // 6. Eviction priority (freetoken_mark_victim) and legacy backward compat (mark_victim).
    {
        assert(freetoken_mark_victim({}) == -1);
        std::vector<MarkUse> v = {
            {1000, true, 1, kAnchorShared},   // oldest, but shared -> kept longest
            {2000, false, 2, kAnchorTurn},    // older turn
            {3000, false, 5, kAnchorTool},    // newer tool
            {4000, false, 10, kAnchorTail},   // newest, but tail -> evicted first!
            {5000, false, 8, kAnchorThink},   // think -> evicted after tail
        };
        assert(freetoken_mark_victim(v) == 3);   // Tail evicted first
        v.erase(v.begin() + 3);
        assert(freetoken_mark_victim(v) == 3);   // Think evicted second
        v.erase(v.begin() + 3);
        assert(freetoken_mark_victim(v) == 2);   // Tool evicted third
        v.erase(v.begin() + 2);
        assert(freetoken_mark_victim(v) == 1);   // Turn evicted fourth
        v.erase(v.begin() + 1);
        assert(freetoken_mark_victim(v) == 0);   // Shared last

        // Tie-break within same priority by LRU (`used`).
        std::vector<MarkUse> ties = {
            {1000, false, 10, kAnchorTurn},
            {2000, false, 3, kAnchorTurn},
            {3000, false, 7, kAnchorTurn},
        };
        assert(freetoken_mark_victim(ties) == 1);

        // Legacy mark_victim ignores prio when all prio==0 (unchanged behavior).
        std::vector<MarkUse> legacy = {
            {1000, true, 1, 0},
            {2000, false, 5, 0},
            {3000, false, 2, 0},
        };
        assert(mark_victim(legacy) == 2);
    }

    // 7. Exact lossless prefix matching on multi-turn agentic edit scenarios.
    {
        std::vector<MarkUse> held = {
            {1024, true, 1, kAnchorShared},   // end of system prompt + tools
            {4096, false, 2, kAnchorTurn},    // turn 1 user
            {6000, false, 3, kAnchorThink},   // turn 1 </think>
            {8192, false, 4, kAnchorTool},    // turn 1 tool result
            {16384, false, 5, kAnchorTurn},   // turn 2 user
        };
        // Edit turn 2 message (agrees up to 16400) -> exact hit at 16384.
        assert(held[(size_t) freetoken_best_prefix(held, 16400, 20000)].pos == 16384);
        // Retry after tool result (agrees up to 8200) -> exact hit at 8192.
        assert(held[(size_t) freetoken_best_prefix(held, 8200, 20000)].pos == 8192);
        // Drop turn 1 reasoning block (agrees up to 6010) -> exact hit at 6000.
        assert(held[(size_t) freetoken_best_prefix(held, 6010, 20000)].pos == 6000);
        // New conversation with same system prompt (agrees up to 1200) -> exact hit at 1024.
        assert(held[(size_t) freetoken_best_prefix(held, 1200, 20000)].pos == 1024);
        // Diverges inside system prompt -> -1 (no invalid anchor used).
        assert(freetoken_best_prefix(held, 500, 20000) == -1);
    }

    // 8. Regression checks (#42 P0 #3): server-supplied mprio preserves Tool (2) demotion when user_ids is set,
    // and detect_semantic_anchors gates non-user IDs on seen_user.
    {
        FreeTokenConfig cfg;
        cfg.enabled = true;
        cfg.min_pos = 100;
        cfg.min_gap = 64;
        cfg.user_ids = {kUser};
        cfg.assistant_ids = {kAsst};
        cfg.tool_ids = {kTool};
        cfg.think_ids = {kThinkOpen, kThinkEnd};

        std::vector<int32_t> ids(2500, 1);
        ids[150] = kThinkOpen;   // inside system prompt before first user -> must be ignored
        ids[200] = kAsst;        // before first user -> must be ignored
        ids[300] = kTool;        // before first user -> must be ignored
        ids[400] = kUser;        // first user >= min_pos: Shared
        ids[1200] = kUser;       // tool-result turn demoted to Tool (2) by server mprio=
        ids[1800] = kThinkOpen;  // after first user -> Think

        auto anchors = detect_semantic_anchors(ids, cfg, 0, (int64_t) ids.size());
        assert(anchors.size() == 3);
        assert(anchors[0].pos == 400 && anchors[0].shared && anchors[0].prio == kAnchorShared);
        assert(anchors[1].pos == 1200 && anchors[1].prio == kAnchorTurn);
        assert(anchors[2].pos == 1800 && anchors[2].prio == kAnchorThink);

        auto plan = freetoken_mark_plan({1200, 1800}, {kAnchorTool, kAnchorThink}, 400, -1, ids, 0, 2500, 4, 64, cfg);
        assert(plan.size() == 3);
        assert(plan[0].pos == 400 && plan[0].shared && plan[0].prio == kAnchorShared);
        assert(plan[1].pos == 1200 && !plan[1].shared && plan[1].prio == kAnchorTool);
        assert(plan[2].pos == 1800 && !plan[2].shared && plan[2].prio == kAnchorThink);
    }

    std::printf("ds4_freetoken_test: ok\n");
    return 0;
}
