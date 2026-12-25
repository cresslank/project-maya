#include "ds4_bgen.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <unistd.h>
#endif

namespace {

int g_fail = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        g_fail = 1;
    }
}

void append_le32(std::string& dst, uint32_t v) {
    dst.push_back((char) (v & 0xffu));
    dst.push_back((char) ((v >> 8) & 0xffu));
    dst.push_back((char) ((v >> 16) & 0xffu));
    dst.push_back((char) ((v >> 24) & 0xffu));
}

struct MemReader {
    std::string data;
    size_t pos = 0;
    size_t max_step = 4096;
    long long operator()(char* dst, size_t n) {
        if (pos >= data.size()) return 0;
        const size_t avail = data.size() - pos;
        const size_t take = avail < n ? (avail < max_step ? avail : max_step) : (n < max_step ? n : max_step);
        std::memcpy(dst, data.data() + pos, take);
        pos += take;
        return (long long) take;
    }
};

}  // namespace

int main() {
    using namespace maya::ds4::bgen;

    // 1. Header count validation bounds.
    {
        size_t c = 0;
        check(parse_header_count("BGEN 64 1", c) && c == 1, "BGEN count=1");
        check(parse_header_count("BGEN 64 temperature=1.0 4194304", c) && c == kMaxTokens, "BGEN count=max");
        check(parse_header_count("BGENI 128 rid=7 /tmp/a.dsi 3", c) && c == 3, "BGENI count=3");
        check(!parse_header_count("BGEN 64 0", c), "reject count=0");
        check(!parse_header_count("BGEN 64 4194305", c), "reject count>max");
        check(!parse_header_count("BGEN 64 -1", c), "reject count=-1");
        check(!parse_header_count("BGEN 64 abc", c), "reject non-decimal count");
        check(!parse_header_count("BGEN 64 1,2,3", c), "reject csv ids on BGEN");
        check(!parse_header_count("BGEN 64", c), "reject missing count on BGEN");
        check(!parse_header_count("BGENI 64 /tmp/a.dsi", c), "reject missing count on BGENI");
        check(!parse_header_count("GEN 64 1,2,3", c), "reject GEN in parse_header_count");
    }

    // 2. Back-to-back BGEN + BGENI + STOP + QUIT in a single pipe buffer (with payloads containing '\n' and 0x00).
    {
        std::string wire;
        wire += "BGEN 100 temperature=0.8 rid=1 3\n";
        append_le32(wire, 10);       // byte 0x0a == '\n'
        append_le32(wire, 0x00010203u);
        append_le32(wire, 0x7fffffffu);  // INT_MAX exact edge
        wire += "BGENI 50 rid=2 /tmp/img.dsi 2\n";
        append_le32(wire, 0);
        append_le32(wire, 129279);
        wire += "STOP 1\n";
        wire += "GEN 16 rid=3 4,5,6\n";
        wire += "QUIT\n";

        MemReader r{wire, 0, 7};  // tiny 7-byte reads to stress buf/read split boundaries
        std::string buf;
        char chunk[16];
        Cmd cmd;

        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "cmd 1 read");
        check(cmd.is_bin && cmd.line == "BGEN 100 temperature=0.8 rid=1 3", "cmd 1 header");
        check(cmd.bin_ids.size() == 3 && cmd.bin_ids[0] == 10 && cmd.bin_ids[1] == 0x00010203 &&
                  cmd.bin_ids[2] == INT_MAX,
              "cmd 1 LE u32 payload (incl 0x0a and INT_MAX)");

        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "cmd 2 read");
        check(cmd.is_bin && cmd.line == "BGENI 50 rid=2 /tmp/img.dsi 2", "cmd 2 BGENI header");
        check(cmd.bin_ids.size() == 2 && cmd.bin_ids[0] == 0 && cmd.bin_ids[1] == 129279, "cmd 2 BGENI payload");

        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "cmd 3 read");
        check(!cmd.is_bin && cmd.line == "STOP 1", "cmd 3 STOP immediately after binary payload");

        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "cmd 4 read");
        check(!cmd.is_bin && cmd.line == "GEN 16 rid=3 4,5,6", "cmd 4 text GEN preserved");

        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "cmd 5 read");
        check(!cmd.is_bin && cmd.line == "QUIT", "cmd 5 QUIT immediately after text GEN");

        check(!read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "clean EOF after QUIT");
    }

    // 3. Invalid count does NOT consume following bytes; next command remains intact.
    {
        std::string wire = "BGEN 10 0\nQUIT\n";
        MemReader r{wire, 0, 4096};
        std::string buf;
        char chunk[64];
        Cmd cmd;
        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "invalid count queued");
        check(!cmd.is_bin && cmd.line == "BGEN 10 0", "invalid count sets is_bin=false");
        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "QUIT survives invalid BGEN");
        check(!cmd.is_bin && cmd.line == "QUIT", "QUIT line intact");
    }

    // 4. Token ID > INT_MAX rejected (is_bin=false), payload still drained cleanly so stream stays aligned.
    {
        std::string wire = "BGEN 10 1\n";
        append_le32(wire, 0x80000000u);
        wire += "QUIT\n";
        MemReader r{wire, 0, 4096};
        std::string buf;
        char chunk[64];
        Cmd cmd;
        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "overflow token read");
        check(!cmd.is_bin && cmd.line == "BGEN 10 1", "overflow token sets is_bin=false");
        check(read_next_cmd(buf, chunk, sizeof chunk, r, cmd) && cmd.line == "QUIT", "stream aligned after overflow token");
    }

    // 5. EOF mid-payload returns false cleanly.
    {
        std::string wire = "BGEN 10 4\n";
        append_le32(wire, 1);
        wire.push_back(0x02);  // truncated: 5 of 16 bytes
        MemReader r{wire, 0, 4096};
        std::string buf;
        char chunk[64];
        Cmd cmd;
        check(!read_next_cmd(buf, chunk, sizeof chunk, r, cmd), "EOF mid-payload returns false");
    }

#if !defined(_WIN32)
    // 6. Real OS pipe round-trip (single write containing BGEN + QUIT back-to-back).
    {
        int fds[2];
        check(::pipe(fds) == 0, "pipe created");
        std::string wire = "BGEN 8 rid=9 2\n";
        append_le32(wire, 1);
        append_le32(wire, 4242);
        wire += "QUIT\n";
        const ssize_t nw = ::write(fds[1], wire.data(), wire.size());
        ::close(fds[1]);
        check(nw == (ssize_t) wire.size(), "pipe write complete");
        auto rd = [&](char* dst, size_t n) -> long long {
            for (;;) {
                const ssize_t r = ::read(fds[0], dst, n);
                if (r < 0 && errno == EINTR) continue;
                return (long long) r;
            }
        };
        std::string buf;
        char chunk[64];
        Cmd cmd;
        check(read_next_cmd(buf, chunk, sizeof chunk, rd, cmd) && cmd.is_bin && cmd.bin_ids.size() == 2 &&
                  cmd.bin_ids[0] == 1 && cmd.bin_ids[1] == 4242,
              "pipe BGEN round-trip");
        check(read_next_cmd(buf, chunk, sizeof chunk, rd, cmd) && !cmd.is_bin && cmd.line == "QUIT",
              "pipe QUIT round-trip");
        ::close(fds[0]);
    }
#endif

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
