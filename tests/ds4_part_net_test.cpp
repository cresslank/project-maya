// Linux loopback checks for the DeepSeek part server. No GPU or model needed.
#include "../src/ds4/ds4_part_net.hpp"

#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <sys/socket.h>
#include <unistd.h>

using namespace maya::ds4::part;

#define CHECK(expr)                                                      \
    do {                                                                 \
        if (!(expr)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
            return 1;                                                    \
        }                                                                \
    } while (0)

static sockaddr_in address(const char* ip, int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = inet_addr(ip);
    a.sin_port = htons(port);
    return a;
}

static int free_port() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in a = address("0.0.0.0", 0);
    socklen_t len = sizeof a;
    bool ok = bind(fd, (sockaddr*) &a, len) == 0 && getsockname(fd, (sockaddr*) &a, &len) == 0;
    close(fd);
    return ok ? ntohs(a.sin_port) : -1;
}

static int exchange(Conn& front, Conn& part) {
    std::string err;
    CHECK(part.accept(err));
    CHECK(part.peer().rfind("127.0.0.1:", 0) == 0);
    const std::vector<uint8_t> payload{1, 0, 3, 4};
    CHECK(front.send_frame(kHello, payload.data(), payload.size()));
    uint32_t op = 0;
    std::vector<uint8_t> got;
    CHECK(part.recv_frame(op, got) && op == kHello && got == payload);
    CHECK(part.send_frame(kReply, nullptr, 0));
    CHECK(front.recv_frame(op, got) && op == kReply && got.empty());
    return 0;
}

int main() {
    alarm(10);   // a regression in accept must not hang the test
    const char* local = "127.0.0.2";
    const char* peer = "127.0.0.1";
    std::string err;
    unsetenv("MAYA_POOL_BIND");
    unsetenv("MAYA_POOL_PEER");
    {
        Conn part, front;
        int port = free_port();
        CHECK(port > 0 && part.listen(port, err));
        for (auto ip : {peer, local}) {
            CHECK(front.connect(ip, port, 1000, err));
            CHECK(exchange(front, part) == 0);
        }
    }

    setenv("MAYA_POOL_BIND", local, 1);
    setenv("MAYA_POOL_PEER", peer, 1);
    Conn part, front;
    int port = free_port();
    CHECK(port > 0 && part.listen(port, err));
    unsetenv("MAYA_POOL_BIND");   // the running listener keeps its settings
    unsetenv("MAYA_POOL_PEER");
    CHECK(!front.connect(peer, port, 1000, err));
    for (int i = 0; i < 2; ++i) {
        // Queue another source first. It must not take the front's place, even on reconnect.
        int other = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in src = address(local, 0), dst = address(local, port);
        CHECK(other >= 0 && bind(other, (sockaddr*) &src, sizeof src) == 0);
        CHECK(connect(other, (sockaddr*) &dst, sizeof dst) == 0);
        CHECK(front.connect(local, port, 1000, err));
        CHECK(exchange(front, part) == 0);
        char c;
        CHECK(recv(other, &c, 1, 0) == 0);
        close(other);
    }

    for (auto key : {"MAYA_POOL_BIND", "MAYA_POOL_PEER"}) {
        setenv("MAYA_POOL_BIND", local, 1);
        setenv("MAYA_POOL_PEER", peer, 1);
        unsetenv(key);
        Conn invalid;
        CHECK(!invalid.listen(0, err));
        for (auto value : {"", "localhost", "::1", "127.0.0.1:42", "0.0.0.0", "255.255.255.255"}) {
            setenv(key, value, 1);
            CHECK(!invalid.listen(0, err));
        }
    }

    // Protocol v3 helpers: hello version/parallel check, batch wire roundtrips, vl_words bitpack, split_micro_batches.
    {
        std::string herr;
        CHECK(!validate_hello_v3(2, 1, 1, herr));
        CHECK(validate_hello_v3(kProtocolVersion, 1, 1, herr));
        CHECK(validate_hello_v3(kProtocolVersion, 4, 8, herr));
        CHECK(validate_hello_v3(kProtocolVersion, 8, 8, herr));
        CHECK(!validate_hello_v3(kProtocolVersion, 0, 8, herr));
        CHECK(!validate_hello_v3(kProtocolVersion, 9, 8, herr));
    }
    {
        std::vector<PoolBatchItemWire> items;
        PoolBatchItemWire a;
        a.seq = 1;
        a.p0 = 42;
        a.tokens = {10, 11, 12};
        a.temperature = 0.7f;
        a.top_p = 0.9f;
        a.min_p = 0.05f;
        a.top_k = 40;
        a.seed = 0x123456789abcdef0ull;
        a.counter = 77;
        a.pen_n = 64;
        a.pen_repeat = 1.1f;
        a.pen_freq = 0.2f;
        a.pen_present = 0.1f;
        a.bias = {{5, -1.5f}, {99, 2.25f}};
        a.lp_k = 5;
        a.lp_force = 123;
        a.want_predraft = 1;
        a.draft_conf_min = 0.5f;
        a.draft_cum_min = 0.2f;
        a.draft_max_n = 6;
        a.draft_min_n = 1;
        items.push_back(a);

        PoolBatchItemWire b;
        b.seq = 3;
        b.p0 = 100;
        b.tokens = {7};
        b.want_predraft = 0;
        items.push_back(b);

        Writer w;
        CHECK(write_batch_items(w, items));
        Reader r(w.b);
        std::vector<PoolBatchItemWire> got;
        CHECK(read_batch_items(r, got) && !r.bad && r.at == r.n);
        CHECK(got.size() == 2);
        CHECK(got[0].seq == 1 && got[0].p0 == 42 && got[0].tokens == a.tokens);
        CHECK(got[0].temperature == a.temperature && got[0].top_p == a.top_p && got[0].min_p == a.min_p);
        CHECK(got[0].top_k == 40 && got[0].seed == a.seed && got[0].counter == 77);
        CHECK(got[0].pen_n == 64 && got[0].pen_repeat == a.pen_repeat && got[0].pen_freq == a.pen_freq &&
              got[0].pen_present == a.pen_present);
        CHECK(got[0].bias.size() == 2 && got[0].bias[0].first == 5 && got[0].bias[1].second == 2.25f);
        CHECK(got[0].lp_k == 5 && got[0].lp_force == 123 && got[0].want_predraft == 1);
        CHECK(got[0].draft_conf_min == 0.5f && got[0].draft_cum_min == 0.2f && got[0].draft_max_n == 6 &&
              got[0].draft_min_n == 1);
        CHECK(got[1].seq == 3 && got[1].p0 == 100 && got[1].tokens == b.tokens && got[1].want_predraft == 0);

        // Empty and truncated rejections
        Writer ew;
        CHECK(!write_batch_items(ew, {}));
        std::vector<uint8_t> trunc = w.b;
        trunc.pop_back();
        Reader tr(trunc);
        CHECK(!read_batch_items(tr, got));
    }
    {
        std::vector<PoolBatchResultWire> res;
        PoolBatchResultWire r0;
        r0.accepted = 2;
        r0.next = 555;
        maya::ds4::LogprobRow lp;
        lp.id = 555;
        lp.lp = -0.25f;
        lp.n = 2;
        lp.top[0] = 555;
        lp.top_lp[0] = -0.25f;
        lp.top[1] = 12;
        lp.top_lp[1] = -1.75f;
        r0.lp.push_back(lp);
        r0.has_predraft = 1;
        r0.predrafts = {20, 21, 22};
        r0.preconf = {0.9f, 0.8f, 0.7f};
        res.push_back(r0);

        PoolBatchResultWire r1;
        r1.accepted = 0;
        r1.next = 99;
        r1.has_predraft = 0;
        res.push_back(r1);

        Writer w;
        CHECK(write_batch_results(w, res));
        Reader r(w.b);
        std::vector<PoolBatchResultWire> got;
        CHECK(read_batch_results(r, got) && !r.bad && r.at == r.n);
        CHECK(got.size() == 2);
        CHECK(got[0].accepted == 2 && got[0].next == 555 && got[0].lp.size() == 1);
        CHECK(got[0].lp[0].id == 555 && got[0].lp[0].n == 2 && got[0].lp[0].top[1] == 12 &&
              got[0].lp[0].top_lp[1] == -1.75f);
        CHECK(got[0].has_predraft == 1 && got[0].predrafts == r0.predrafts && got[0].preconf == r0.preconf);
        CHECK(got[1].accepted == 0 && got[1].next == 99 && got[1].lp.empty() && got[1].has_predraft == 0);

        std::vector<uint8_t> trunc = w.b;
        trunc.pop_back();
        Reader tr(trunc);
        CHECK(!read_batch_results(tr, got));

        PoolBatchResultWire bad_r;
        bad_r.predrafts = {1, 2};
        bad_r.preconf = {0.5f};
        Writer bw;
        CHECK(!write_batch_results(bw, {bad_r}));
    }
    {
        std::vector<uint32_t> words;
        std::vector<uint8_t> zeros(128, 0);
        pack_vl_words(zeros.data(), (int) zeros.size(), words);
        CHECK(words.empty());
        CHECK(!vl_word_bit(words, 0));

        std::vector<uint8_t> mask(105, 0);
        for (int idx : {0, 31, 32, 63, 100}) mask[(size_t) idx] = 1;
        pack_vl_words(mask.data(), (int) mask.size(), words);
        CHECK(words.size() == 4);
        CHECK(!vl_word_bit(words, -1));
        CHECK(!vl_word_bit(words, 128));
        for (int i = 0; i < 105; ++i) {
            const bool expect = (i == 0 || i == 31 || i == 32 || i == 63 || i == 100);
            CHECK(vl_word_bit(words, i) == expect);
        }
    }
    {
        int na = -1, nb = -1;
        CHECK(!split_micro_batches(0, na, nb) && na == 0 && nb == 0);
        CHECK(!split_micro_batches(1, na, nb) && na == 0 && nb == 0);
        for (int n = 2; n <= 8; ++n) {
            CHECK(split_micro_batches(n, na, nb));
            CHECK(na >= 1 && nb >= 1 && na + nb == n);
        }
    }
    return 0;
}
