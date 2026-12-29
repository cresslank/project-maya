"""Exercise the production CPU expert planner without a model or GPU (#2073)."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StreamOrderTests(unittest.TestCase):
    def test_expert_order_across_requests(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("a host C++ compiler is needed")
        include = Path(__file__).resolve().parents[1] / "src/ds4"
        fixture = r"""
#include "ds4_stream_plan.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace maya::ds4;

struct Layer {
    int il = 1, n_exp = 5, pv_n = 1, hp_n = 0, nm = 1, n_cls = 1;
    int gp_cls = -1, n_slots = 1, n_el_live = 0;
    int *hp_base = nullptr, *hp_vs_dev = nullptr, *el_base = nullptr;
    std::array<int, 5> vs_pin;
    std::vector<int> slot{-1, 0, -1, -1, -1}, hp_slot, host_list;
};

int main() {
    Layer l;
    std::vector<uint32_t> loaded{20, 10, 2, 1, 0, 1, 50, 7, 7, 0};
    auto hits = loaded;
    bool adaptive = false, heat = true;
    auto expect = [&](const char* label, std::vector<int> order, std::array<int, 5> slots,
                      std::vector<int> resident = {}) {
        l.vs_pin.fill(-1);
        std::vector<int> recorded;
        plan_stream_layer(l, 1, true, true, heat, adaptive, 5, hits, loaded, [&](int v, int sl) {
            if (v != (int) recorded.size()) std::exit(1);
            recorded.push_back(sl);
        });
        if (l.host_list != order || l.vs_pin != slots || recorded != resident ||
            (l.gp_cls >= 0 && l.pv_n != (int) resident.size())) {
            std::fprintf(stderr, "unexpected expert order or virtual slots in %s\n", label);
            std::exit(1);
        }
    };
    // Expert 1 is resident. Equal heat on experts 2 and 3 keeps their index order.
    expect("initial request", {2, 3, 0, 4}, {3, 0, 1, 2, 4});
    hits[9] += 50;
    hits[8] += 10;
    expect("repeat after unrelated traffic", {2, 3, 0, 4}, {3, 0, 1, 2, 4});
    adaptive = true;
    expect("adaptive caching", {4, 3, 2, 0}, {4, 0, 3, 2, 1});
    adaptive = false;
    loaded.assign(10, 0);
    expect("empty initial heat", {0, 2, 3, 4}, {1, 0, 2, 3, 4});
    loaded.resize(5);
    expect("no profile for this layer", {0, 2, 3, 4}, {1, 0, 2, 3, 4});

    // Global placement requires adaptive caching. Only the live dynamic
    // prefix is resident; the elastic tail follows all streamed experts.
    adaptive = true;
    l.gp_cls = 0;
    l.slot = {kGpDynBase, 42, kGpElBase, kGpDynBase + 1, -1};
    l.n_el_live = 1;
    int storage;
    l.el_base = &storage;
    const std::vector<int> resident{kGpDynBase, 42};
    expect("global pool", {4, 3}, {0, 1, 4, 3, 2}, resident);
    hits[8] += 50;
    expect("warm global pool", {3, 4}, {0, 1, 4, 2, 3}, resident);
    l.hp_n = 1;
    l.hp_base = l.hp_vs_dev = &storage;
    l.hp_slot = {-1, -1, -1, 0, -1};
    expect("host pool supersedes elastic", {4, 2}, {0, 1, 3, 4, 2}, resident);
    heat = false;
    expect("heat disabled", {2, 4}, {0, 1, 2, 4, 3}, resident);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "order.cpp"
            exe = Path(tmp) / ("order.exe" if os.name == "nt" else "order")
            src.write_text(fixture)
            subprocess.run([compiler, "-std=c++17", "-I", str(include), str(src), "-o", str(exe)],
                           check=True, timeout=60)
            subprocess.run([str(exe)], check=True, timeout=10)
