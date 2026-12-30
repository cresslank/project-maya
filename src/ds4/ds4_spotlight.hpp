// One active prompt at a time: offline sparse trace or in-memory linear pooling.
#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace maya::ds4::spotlight {

struct Probe {
    std::filesystem::path dir;
    int code = 0, query = 0, total = 0;
    int prefix = 0;  // linear mode: number of output tokens, including BOS
    int next[40] = {};
    std::string request;
};
inline Probe* active = nullptr;

// Prefill exactly skip + query new tokens against the resident prefix. Pair
// every successful begin with end, including on prefill failure. The result
// is the uncalibrated sum over 40x64 heads, averaged over query rows.
bool begin_linear(int prefix, int skip, int query, const float* weights, std::string& err,
                  const std::vector<int>& gpus = {});
bool end_linear(std::vector<float>& output, std::string& err);

inline bool begin(const char* path, const std::vector<int>& ids, std::string& err) {
    if (active) {
        err = "Spotlight: another capture is active";
        return false;
    }
    static Probe p;
    p = {};
    std::filesystem::path root(path);
    std::ifstream input(root / "request.txt");
    // BOS, source, separator, query. Bind both boundaries and every ID to the trace.
    constexpr int max_tokens = 1 << 20;
    if (!*path || ids.size() > max_tokens || !(input >> p.code >> p.query) || p.code < 1 ||
        p.code > max_tokens - 3 || p.query <= p.code + 1 || p.query >= (int) ids.size() ||
        (int) ids.size() - p.query > 128) {
        err = "Spotlight: expected at most 1048576 prompt tokens including 1-128 query tokens";
        return false;
    }
    p.total = (int) ids.size();
    p.request = std::to_string(p.code) + " " + std::to_string(p.query);
    for (int id : ids) {
        int expected;
        if (!(input >> expected) || expected != id) {
            err = "Spotlight: --ids differs from the prepared prompt";
            return false;
        }
        p.request += " " + std::to_string(id);
    }
    input >> std::ws;
    if (!input.eof()) {
        err = "Spotlight: incomplete prompt";
        return false;
    }
    p.dir = root / "trace";
    std::error_code ec;
    if (!std::filesystem::create_directory(p.dir, ec)) {
        err = "Spotlight: cannot create a fresh trace directory; prepare a new probe";
        return false;
    }
    active = &p;
    return true;
}

inline bool end(std::string& err) {
    const Probe& p = *active;
    active = nullptr;
    for (int n : p.next) {
        if (n != p.total) {
            err = "Spotlight: incomplete attention trace (need 40 full layers without skips)";
            return false;
        }
    }
    std::ofstream done(p.dir / "complete.txt", std::ios::binary);
    done << p.request << '\n';
    done.close();
    if (!done) err = "Spotlight: cannot publish trace";
    return !!done;
}

}  // namespace maya::ds4::spotlight
