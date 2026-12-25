#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace maya::ds4::bgen {

/// Maximum token count accepted in a single BGEN/BGENI binary frame (4M tokens = 16 MiB payload).
inline constexpr size_t kMaxTokens = 4194304;

/// A single parsed stdin command (text GEN/GENI/STOP/QUIT or binary-framed BGEN/BGENI).
struct Cmd {
    std::string line;
    std::vector<int> bin_ids;
    bool is_bin = false;
};

inline bool is_bgeni(const std::string& line) { return line.rfind("BGENI ", 0) == 0; }
inline bool is_bgen(const std::string& line) { return line.rfind("BGEN ", 0) == 0; }
inline bool is_bgen_any(const std::string& line) { return is_bgen(line) || is_bgeni(line); }
inline bool is_geni_any(const std::string& line) {
    return line.rfind("GENI ", 0) == 0 || is_bgeni(line);
}
inline bool is_gen_any(const std::string& line) {
    return line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0 || is_bgen_any(line);
}

/// Extract and validate the trailing decimal <count> from a `BGEN ` or `BGENI ` header line.
/// Requires at least 2 whitespace-delimited fields after `BGEN ` (<max_new> <count>) and at least 3 after
/// `BGENI ` (<max_new> <file> <count>).  Returns true iff 1 <= out_count <= kMaxTokens.
inline bool parse_header_count(const std::string& line, size_t& out_count) {
    const bool bgeni = is_bgeni(line);
    if (!bgeni && !is_bgen(line)) return false;
    const size_t min_fields = bgeni ? 3 : 2;
    size_t pos = bgeni ? 6 : 5;
    size_t fields = 0;
    size_t last_beg = 0, last_end = 0;
    while (pos < line.size()) {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos >= line.size()) break;
        const size_t beg = pos;
        while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') ++pos;
        last_beg = beg;
        last_end = pos;
        ++fields;
    }
    if (fields < min_fields || last_end <= last_beg) return false;
    // Last field must be strictly ASCII decimal digits (no sign, no commas, no suffix).
    uint64_t val = 0;
    for (size_t i = last_beg; i < last_end; ++i) {
        const unsigned char c = (unsigned char) line[i];
        if (c < '0' || c > '9') return false;
        val = val * 10 + (uint64_t) (c - '0');
        if (val > kMaxTokens) return false;
    }
    if (val < 1 || val > kMaxTokens) return false;
    out_count = (size_t) val;
    return true;
}

/// Decode `count` little-endian uint32_t token IDs from raw bytes into `out`.
/// Returns false if any decoded token ID exceeds INT_MAX (cannot fit in non-negative `int`).
inline bool decode_le_u32_ids(const uint8_t* raw, size_t count, std::vector<int>& out) {
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t off = i * 4;
        const uint32_t id = (uint32_t) raw[off] | ((uint32_t) raw[off + 1] << 8) |
                            ((uint32_t) raw[off + 2] << 16) | ((uint32_t) raw[off + 3] << 24);
        if (id > (uint32_t) INT_MAX) {
            out.clear();
            return false;
        }
        out[i] = (int) id;
    }
    return true;
}

/// Read the next command (ASCII line plus optional raw LE u32 payload for valid BGEN/BGENI) from `buf` + `read_fn`.
/// `read_fn(char* dst, size_t n)` returns bytes read (>0), 0 on EOF, or <0 on fatal error (caller handles EINTR).
/// Returns false on EOF (including EOF arriving mid-payload on a BGEN/BGENI command).
template <typename ReadFn>
inline bool read_next_cmd(std::string& buf, char* chunk, size_t chunk_cap, ReadFn&& read_fn, Cmd& out) {
    out = Cmd{};
    for (;;) {
        const size_t nlpos = buf.find('\n');
        if (nlpos != std::string::npos) {
            out.line.assign(buf, 0, nlpos);
            buf.erase(0, nlpos + 1);
            break;
        }
        const long long n = (long long) read_fn(chunk, chunk_cap);
        if (n <= 0) {
            if (buf.empty()) return false;
            out.line.swap(buf);
            buf.clear();
            break;
        }
        buf.append(chunk, (size_t) n);
    }
    if (!out.line.empty() && out.line.back() == '\r') out.line.pop_back();
    if (!is_bgen_any(out.line)) return true;

    size_t count = 0;
    if (!parse_header_count(out.line, count)) {
        // Malformed or out-of-range count: do NOT drain binary bytes; queue line so parse_gen returns ERR.
        return true;
    }
    const size_t need_bytes = count * 4;
    std::vector<uint8_t> raw(need_bytes);
    size_t got = 0;
    if (!buf.empty()) {
        const size_t take = buf.size() < need_bytes ? buf.size() : need_bytes;
        std::memcpy(raw.data(), buf.data(), take);
        buf.erase(0, take);
        got = take;
    }
    while (got < need_bytes) {
        const size_t rem = need_bytes - got;
        const long long n = (long long) read_fn(reinterpret_cast<char*>(raw.data() + got), rem);
        if (n <= 0) {
            // EOF mid-payload: treat as clean EOF.
            out = Cmd{};
            return false;
        }
        got += (size_t) n;
    }
    if (decode_le_u32_ids(raw.data(), count, out.bin_ids)) {
        out.is_bin = true;
    }
    // If a decoded uint32_t exceeded INT_MAX, leave is_bin=false so parse_gen rejects with ERR.
    return true;
}

}  // namespace maya::ds4::bgen
