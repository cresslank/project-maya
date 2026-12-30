// Private pipe protocol for the resident Spotlight scorer (little-endian Linux).
#pragma once

#include "ds4_model.hpp"
#include "ds4_spotlight.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>

namespace maya::ds4::spotlight {
namespace pipe_io {

static_assert(sizeof(int) == 4 && sizeof(float) == 4 && sizeof(size_t) >= 8);
constexpr uint64_t max_slot = 1ull << 32;

inline bool read(void* p, size_t bytes) { return std::fread(p, 1, bytes, stdin) == bytes; }
inline bool write(const void* p, size_t bytes) { return std::fwrite(p, 1, bytes, stdout) == bytes; }

inline int fail(const std::string& err) {
    const uint32_t n = (uint32_t) err.size();
    write("FAIL", 4);
    write(&n, 4);
    write(err.data(), n);
    std::fflush(stdout);
    return 1;
}

inline bool read_ids(std::vector<int>& ids, int vocab) {
    return read(ids.data(), 4 * ids.size()) &&
           std::all_of(ids.begin(), ids.end(), [vocab](int t) { return t >= 0 && t < vocab; });
}

// Only the source (including BOS) is live between questions. Restore also truncates
// Engram history, drops later marks and rewinds the compressors and window rings.
inline bool rewind_to(Model& m, int64_t n) {
    return m.restore(n) && m.pos() == n && m.tokens().size() == (size_t) n;
}

inline bool prepare(Model& m, const std::vector<int>& ids, uint32_t& reused, std::string& err) {
    const auto& prev = m.tokens();
    const int64_t n = (int64_t) ids.size();
    const int64_t common = std::mismatch(ids.begin(), ids.end(), prev.begin(), prev.end()).first - ids.begin();
    // The rounded projections can differ when a GEMM is split at a different
    // row. Give each source a canonical partition, independent of edit history.
    // A partial last block is good for questions, but not for appending text.
    const auto boundary = [](int64_t end) -> int64_t {
        if (end >= 4096) return end / 4096 * 4096;
        for (int k : {2048, 1024, 256, 64, 16})
            if (end >= k) return k;
        return 0;
    };
    if (common == n && m.pos() == n) {
        reused = (uint32_t) n;
        return true;
    }
    const int64_t limit = boundary(common);
    if (limit < m.pos()) {
        const int64_t at = m.restorable(limit);
        if (at <= 0) m.reset();
        else if (!rewind_to(m, at)) {
            err = "cannot restore matching source prefix";
            return false;
        }
    }
    reused = (uint32_t) m.pos();
    // Keep bounded checkpoints spread through the source, including the
    // start of its last block. Old marks beyond a divergence are discarded
    // by restore(). Checkpoint zero is always the exact question boundary.
    const int cap = m.marks_cap();
    const int64_t last = boundary(n - 1);
    if (reused && reused < n && cap > 0) m.mark();   // retain the old boundary across successive appends
    for (int64_t a = reused; a < n;) {
        int64_t end = (a / 4096 + 1) * 4096;
        for (int k : {16, 64, 256, 1024, 2048})
            if (k > a) { end = k; break; }
        end = std::min(end, n);
        if (!m.feed(ids.data() + a, (int) (end - a), 0, err)) return false;
        if (end < n && cap > 0) {
            bool keep = end == last;
            for (int i = 1; !keep && i < cap; ++i)
                keep = end == boundary(i * last / cap);
            if (keep) m.mark();
        }
        a = end;
    }
    if (m.pos() != n || m.tokens().size() != ids.size()) {
        err = "incomplete source prefill";
        return false;
    }
    m.checkpoint(0);
    if (m.restorable(n) != n) {
        err = "cannot checkpoint source";
        return false;
    }
    return true;
}

struct Question {
    uint32_t skip, count;
    std::vector<int> ids;
    std::vector<float> mass;
};

inline int score(Model& m, uint32_t context, const std::vector<int>& gpus) {
    uint32_t prefix, count;
    float weights[40 * 64];
    if (!read(&prefix, 4) || !read(&count, 4) || prefix < 2 || prefix >= context || count == 0 || count > 32)
        return fail("invalid source size or question count");
    if (!read(weights, sizeof(weights))) return fail("truncated head weights");
    for (float w : weights)
        if (!std::isfinite(w)) return fail("invalid head weights");
    const int vocab = m.vocab();
    std::vector<int> ids(prefix);
    if (!read_ids(ids, vocab)) return fail("invalid or truncated source tokens");
    std::vector<Question> questions(count);
    for (auto& q : questions) {
        if (!read(&q.skip, 4) || !read(&q.count, 4) || q.skip > 4096 || q.count == 0 || q.count > 128 ||
            prefix + q.skip + q.count > context)
            return fail("invalid question boundaries");
        q.ids.resize(q.skip + q.count);
        if (!read_ids(q.ids, vocab)) return fail("invalid or truncated question tokens");
    }

    std::string err;
    uint32_t reused;
    if (!prepare(m, ids, reused, err)) return fail(err);
    for (auto& q : questions) {
        if (!begin_linear(prefix, q.skip, q.count, weights, err, gpus)) return fail(err);
        const bool fed = m.feed(q.ids.data(), (int) q.ids.size(), 0, err);
        std::string capture_err;
        const bool captured = end_linear(q.mass, capture_err);
        if (!fed) return fail(err);
        if (!captured) return fail(capture_err);
        if (m.pos() != (int64_t) (prefix + q.ids.size()) || q.mass.size() != prefix ||
            !std::all_of(q.mass.begin(), q.mass.end(), [](float v) { return std::isfinite(v); }))
            return fail("invalid Spotlight result");
        if (!rewind_to(m, prefix)) return fail("cannot restore source after question");
    }
    if (!write("OKAY", 4) || !write(&reused, 4)) return 1;
    for (const auto& q : questions)
        if (!write(q.mass.data(), q.mass.size() * 4)) return 1;
    return 0;
}

inline int save(Model& m) {
    const uint32_t n = (uint32_t) m.pos();
    std::vector<uint8_t> data;
    std::string err;
    const uint64_t bytes = m.slot_save(data, err);
    if (!bytes) return fail(err);
    // slot_save marks the conversation as set aside. Rebind its checkpoint so
    // another save (even before any subsequent score) remains legal.
    if (bytes > max_slot || bytes != data.size() || !rewind_to(m, n)) return fail("cannot retain saved source");
    return !(write("OKAY", 4) && write(&n, 4) && write(&bytes, 8) && write(data.data(), data.size()));
}

inline int load(Model& m, uint32_t context) {
    uint32_t n;
    uint64_t bytes;
    if (!read(&n, 4) || !read(&bytes, 8) || n < 2 || n >= context || bytes == 0 || bytes > max_slot)
        return fail("invalid source slot dimensions");
    std::unique_ptr<uint8_t[]> data(new uint8_t[bytes]);
    if (!read(data.get(), bytes)) return fail("truncated source slot");
    std::string err;
    if (!m.slot_load(data.get(), bytes, n, err)) return fail(err);
    // Every worker slot has at least the source checkpoint. The pieces parser
    // also requires that the slot end exactly at the frame boundary.
    if (m.restorable(n) != n || m.slot_pieces(data.get(), bytes).empty()) return fail("invalid source checkpoint");
    return !write("OKAY", 4);
}

}  // namespace pipe_io

inline int worker(Model& m, const std::vector<int>& gpus) try {
    const uint32_t context = (uint32_t) std::min<int64_t>(m.max_context(), 1 << 20);
    if (!pipe_io::write("RDY1", 4)) return 1;
    while (std::fflush(stdout) == 0) {
        char op[4];
        const size_t got = std::fread(op, 1, 4, stdin);
        if (!got && std::feof(stdin)) return 0;
        if (got != 4) return pipe_io::fail("truncated command");
        if (!std::memcmp(op, "SCR1", 4)) {
            if (pipe_io::score(m, context, gpus)) return 1;
        } else if (!std::memcmp(op, "SAV1", 4)) {
            if (pipe_io::save(m)) return 1;
        } else if (!std::memcmp(op, "LOD1", 4)) {
            if (pipe_io::load(m, context)) return 1;
        } else if (!std::memcmp(op, "RST1", 4)) {
            m.reset();
            if (!pipe_io::write("OKAY", 4)) return 1;
        } else return pipe_io::fail("unknown Spotlight command");
    }
    return 1;
} catch (const std::exception& e) {
    return pipe_io::fail(e.what());
}

}  // namespace maya::ds4::spotlight
