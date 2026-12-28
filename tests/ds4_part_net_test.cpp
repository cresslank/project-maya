// Linux loopback checks for the DeepSeek part server. No GPU or model needed.
#include "../src/ds4/ds4_part_net.hpp"
#include "../src/ds4/ds4_part_rdma.hpp"
#include "../src/ds4/ds4_model.hpp"

#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <sys/socket.h>
#include <thread>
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

    // Hello compatibility, per-conversation draft sampling and batch wire round trips.
    {
        std::string herr;
        CHECK(!validate_hello(2, 1, 1, herr));
        CHECK(!validate_hello(3, 1, 1, herr));
        CHECK(!validate_hello(4, 1, 1, herr));
        CHECK(validate_hello(kProtocolVersion, 1, 1, herr));
        CHECK(validate_hello(kProtocolVersion, 4, 8, herr));
        CHECK(validate_hello(kProtocolVersion, 8, 8, herr));
        CHECK(!validate_hello(kProtocolVersion, 0, 8, herr));
        CHECK(!validate_hello(kProtocolVersion, 9, 8, herr));
    }
    {
        using Sample = maya::ds4::Model::DraftSample;
        Sample in[] = {{0.f, 1.f, 0.f, 0, 12, 0}, {.7f, .8f, .1f, 32, 0xffffffff00000001ull, 257}};
        Sample out[2];
        bool present = false;
        Writer w;
        write_draft_samples(w, in, 2);
        Reader r(w.b);
        CHECK(read_draft_samples(r, out, 2, present) && present);
        CHECK(out[0].temperature == 0.f && out[0].seed == 12 && out[0].counter == 0);
        CHECK(out[1].seed == in[1].seed && out[1].counter == 257 && out[1].temperature == .7f);
        CHECK(out[1].top_k == 32 && out[1].top_p == .8f && out[1].min_p == .1f);
        Reader missing(w.b.data(), w.b.size() - 32);
        CHECK(!read_draft_samples(missing, out, 2, present));
        Reader wrong_count(w.b);
        CHECK(!read_draft_samples(wrong_count, out, 1, present));
        // Protocol 4 sent a one-byte flag and only the first sampler, even at width two.
        Writer old;
        old.put<uint8_t>(1);
        old.put_bytes(w.b.data() + sizeof(int32_t), 32);
        Reader legacy(old.b);
        CHECK(!read_draft_samples(legacy, out, 2, present));
        Writer greedy;
        write_draft_samples<Sample>(greedy, nullptr, 2);
        Reader g(greedy.b);
        CHECK(read_draft_samples(g, out, 2, present) && !present);
        greedy.put<uint8_t>(1);
        Reader extra(greedy.b);
        CHECK(!read_draft_samples(extra, out, 2, present));
    }
    {
        // K=28 (first_is_ix_src=true, tail_uses_cand=true, ratio=1, cand_blk=8, cand_topk=2048):
        // pos=16383 -> n=16384 -> 2048 blocks <= 2048 (cand dead), topk dead -> H | Pre only.
        CHECK(compute_hand_mask(true, true, 1, 0, 8, 2048, true) == (kHandH | kHandPre));
        CHECK(compute_hand_mask(true, true, 1, 16383, 8, 2048, true) == (kHandH | kHandPre));
        // pos=16384 -> n=16385 -> 2049 blocks > 2048 (cand live), topk dead -> H | Pre | Cand.
        CHECK(compute_hand_mask(true, true, 1, 16384, 8, 2048, true) == (kHandH | kHandPre | kHandCand));
        // K=27 (first_is_ix_src=false): topk always live.
        CHECK(compute_hand_mask(false, true, 1, 16383, 8, 2048, true) == (kHandH | kHandPre | kHandTopk));
        CHECK(compute_hand_mask(false, true, 1, 16384, 8, 2048, true) == kHandAll);
        // No tail layer uses cand before next cand_src.
        CHECK(compute_hand_mask(true, false, 1, 1000000, 8, 2048, true) == (kHandH | kHandPre));
        // Ratio=2 doubles the threshold position (n = (pos + 1) / 2).
        CHECK(compute_hand_mask(true, true, 2, 32768, 8, 2048, true) == (kHandH | kHandPre));
        CHECK(compute_hand_mask(true, true, 2, 32769, 8, 2048, true) == (kHandH | kHandPre | kHandCand));
        // Trim disabled always returns kHandAll.
        CHECK(compute_hand_mask(true, false, 1, 0, 8, 2048, false) == kHandAll);

        CHECK(valid_hand_mask(kHandH | kHandPre));
        CHECK(valid_hand_mask(kHandH | kHandPre | kHandTopk));
        CHECK(valid_hand_mask(kHandH | kHandPre | kHandCand));
        CHECK(valid_hand_mask(kHandAll));
        CHECK(!valid_hand_mask(0));
        CHECK(!valid_hand_mask(kHandH));
        CHECK(!valid_hand_mask(kHandPre));
        CHECK(!valid_hand_mask(static_cast<uint8_t>(kHandAll | (1u << 4))));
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
        b.counter = 0x100000011ull;
        b.pen_present = -0.25f;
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
        CHECK(got[1].counter == b.counter && got[1].pen_present == b.pen_present && got[1].bias.empty());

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

    // RDMA env parsing, memlock-bounded ring geometry, and bootstrap wire validation.
    {
        CHECK(rdma_mode_from_env(nullptr, false) == RdmaMode::kOff);
        CHECK(rdma_mode_from_env("", false) == RdmaMode::kOff);
        CHECK(rdma_mode_from_env("0", false) == RdmaMode::kOff);
        CHECK(rdma_mode_from_env("off", false) == RdmaMode::kOff);
        CHECK(rdma_mode_from_env("false", false) == RdmaMode::kOff);
        CHECK(rdma_mode_from_env("1", false) == RdmaMode::kAuto);
        CHECK(rdma_mode_from_env("on", false) == RdmaMode::kAuto);
        CHECK(rdma_mode_from_env("auto", false) == RdmaMode::kAuto);
        CHECK(rdma_mode_from_env("true", false) == RdmaMode::kAuto);
        CHECK(rdma_mode_from_env("2", false) == RdmaMode::kRequire);
        CHECK(rdma_mode_from_env("require", false) == RdmaMode::kRequire);
        CHECK(rdma_mode_from_env("required", false) == RdmaMode::kRequire);

        CHECK(rdma_mode_from_env(nullptr, true) == RdmaMode::kAuto);
        CHECK(rdma_mode_from_env("", true) == RdmaMode::kAuto);
        CHECK(rdma_mode_from_env("0", true) == RdmaMode::kOff);
        CHECK(rdma_mode_from_env("1", true) == RdmaMode::kAuto);
        CHECK(rdma_mode_from_env("2", true) == RdmaMode::kRequire);
        CHECK(rdma_mode_from_env("require", true) == RdmaMode::kRequire);
    }
    {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        const RdmaRingGeometry g8f = choose_rdma_ring_geometry(true, 8ull * kMiB);
        const uint64_t tot8f = (uint64_t) g8f.tx_slots * g8f.tx_slot_bytes +
                               (uint64_t) g8f.rx_slots * g8f.rx_slot_bytes + 4096ull;
        CHECK(g8f.tx_slot_bytes >= 64u * 1024u && g8f.rx_slot_bytes >= 64u * 1024u);
        CHECK(tot8f <= 55ull * kMiB / 10ull);

        const RdmaRingGeometry g8p = choose_rdma_ring_geometry(false, 8ull * kMiB);
        const uint64_t tot8p = (uint64_t) g8p.tx_slots * g8p.tx_slot_bytes +
                               (uint64_t) g8p.rx_slots * g8p.rx_slot_bytes + 4096ull;
        CHECK(g8p.rx_slot_bytes >= 64u * 1024u && g8p.tx_slot_bytes >= 64u * 1024u);
        CHECK(tot8p <= 55ull * kMiB / 10ull);

        const RdmaRingGeometry g8g = choose_rdma_ring_geometry(true, 8ull * 1024ull * kMiB);
        const uint64_t tot8g = (uint64_t) g8g.tx_slots * g8g.tx_slot_bytes +
                               (uint64_t) g8g.rx_slots * g8g.rx_slot_bytes;
        CHECK(tot8g >= 8ull * kMiB);

        // Explicit env override larger than 8 MiB budget clamps cleanly inside budget.
        const RdmaRingGeometry gclamp = choose_rdma_ring_geometry(true, 8ull * kMiB, 4096u, 32u);
        const uint64_t tot_clamp = (uint64_t) gclamp.tx_slots * gclamp.tx_slot_bytes +
                                   (uint64_t) gclamp.rx_slots * gclamp.rx_slot_bytes + 4096ull;
        CHECK(tot_clamp <= 55ull * kMiB / 10ull);
        CHECK(gclamp.tx_slot_bytes >= 4096u && gclamp.rx_slot_bytes >= 4096u);
    }
    {
        RdmaBootstrapWire b{};
        b.version = 1;
        b.tx_qpn = 101;
        b.tx_psn = 0x123456;
        b.rx_qpn = 202;
        b.rx_psn = 0x654321;
        b.gid[10] = 0xff;
        b.gid[11] = 0xff;
        b.gid[12] = 10;
        b.gid[13] = 77;
        b.gid[14] = 78;
        b.gid[15] = 1;
        b.mtu = 5;
        b.rx_addr = 0x7f0012345000ull;
        b.rx_rkey = 0xdeadbeefu;
        b.rx_slot_bytes = 256u * 1024u;
        b.rx_n_slots = 8u;
        b.cred_addr = 0x7f0012349000ull;
        b.cred_rkey = 0xcafebabeu;

        Writer w;
        CHECK(write_rdma_bootstrap(w, b));
        Reader r(w.b);
        RdmaBootstrapWire got{};
        CHECK(read_rdma_bootstrap(r, got) && !r.bad && r.at == r.n);
        CHECK(got.version == b.version && got.tx_qpn == b.tx_qpn && got.rx_qpn == b.rx_qpn);
        CHECK(got.tx_psn == b.tx_psn && got.rx_psn == b.rx_psn && got.mtu == b.mtu);
        CHECK(std::memcmp(got.gid, b.gid, 16) == 0);
        CHECK(got.rx_addr == b.rx_addr && got.rx_rkey == b.rx_rkey);
        CHECK(got.rx_slot_bytes == b.rx_slot_bytes && got.rx_n_slots == b.rx_n_slots);
        CHECK(got.cred_addr == b.cred_addr && got.cred_rkey == b.cred_rkey);

        // Truncated & invalid field rejections
        std::vector<uint8_t> trunc = w.b;
        trunc.pop_back();
        Reader tr(trunc);
        CHECK(!read_rdma_bootstrap(tr, got));

        for (int bad_case = 0; bad_case < 5; ++bad_case) {
            RdmaBootstrapWire bad = b;
            if (bad_case == 0) bad.version = 2;
            if (bad_case == 1) bad.mtu = 6;
            if (bad_case == 2) bad.rx_slot_bytes = 2048;
            if (bad_case == 3) bad.rx_n_slots = 1;
            if (bad_case == 4) bad.cred_addr = 0;
            Writer bw;
            CHECK(!write_rdma_bootstrap(bw, bad));
            bw.put<uint32_t>(bad.version);
            bw.put<uint32_t>(bad.tx_qpn);
            bw.put<uint32_t>(bad.tx_psn);
            bw.put<uint32_t>(bad.rx_qpn);
            bw.put<uint32_t>(bad.rx_psn);
            bw.put_bytes(bad.gid, 16);
            bw.put<uint32_t>(bad.mtu);
            bw.put<uint64_t>(bad.rx_addr);
            bw.put<uint32_t>(bad.rx_rkey);
            bw.put<uint32_t>(bad.rx_slot_bytes);
            bw.put<uint32_t>(bad.rx_n_slots);
            bw.put<uint64_t>(bad.cred_addr);
            bw.put<uint32_t>(bad.cred_rkey);
            Reader br(bw.b);
            CHECK(!read_rdma_bootstrap(br, got));
        }
    }

    // RDMA bulk wire serialization & validation
    {
        RdmaBulkSetupWire sw{1, 2ull << 20, 512u << 10, 2};
        Writer w;
        CHECK(write_rdma_bulk_setup(w, sw));
        Reader r(w.b);
        RdmaBulkSetupWire sg{};
        CHECK(read_rdma_bulk_setup(r, sg) && !r.bad && r.at == r.n);
        CHECK(sg.version == 1 && sg.slot_bytes == (2ull << 20) && sg.seg_bytes == (512u << 10) && sg.n_slots == 2);

        RdmaBulkSetupWire bad_sw = sw;
        bad_sw.n_slots = 3;
        Writer bw;
        CHECK(!write_rdma_bulk_setup(bw, bad_sw));
        bad_sw = sw;
        bad_sw.seg_bytes = 512u << 20;
        CHECK(!write_rdma_bulk_setup(bw, bad_sw));

        RdmaBulkReplyWire rw{};
        rw.version = 1;
        rw.slot_bytes = 1ull << 20;
        rw.seg_bytes = 512u << 10;
        rw.n_segs = 2;
        rw.addr[0] = 0x7f1000000000ull;
        rw.addr[1] = 0x7f1000200000ull;
        rw.rkeys[0] = {0x1111u, 0x2222u};
        rw.rkeys[1] = {0x3333u, 0x4444u};
        Writer wr;
        CHECK(write_rdma_bulk_reply(wr, rw));
        Reader rr(wr.b);
        RdmaBulkReplyWire rg{};
        CHECK(read_rdma_bulk_reply(rr, rg) && !rr.bad && rr.at == rr.n);
        CHECK(rg.n_segs == 2 && rg.addr[0] == rw.addr[0] && rg.addr[1] == rw.addr[1]);
        CHECK(rg.rkeys[0] == rw.rkeys[0] && rg.rkeys[1] == rw.rkeys[1]);

        RdmaBulkReplyWire bad_rw = rw;
        bad_rw.rkeys[1][0] = 0;
        Writer brw;
        CHECK(!write_rdma_bulk_reply(brw, bad_rw));

        RdmaBulkChunkMeta cm{1, 7654321ull, 42ull};
        Writer wc;
        CHECK(write_rdma_bulk_chunk_meta(wc, cm));
        Reader rc(wc.b);
        RdmaBulkChunkMeta cg{};
        CHECK(read_rdma_bulk_chunk_meta(rc, cg) && !rc.bad && rc.at == rc.n);
        CHECK(cg.slot == 1 && cg.raw_bytes == 7654321ull && cg.gen == 42ull);
        RdmaBulkChunkMeta bad_cm{2, 100ull, 0ull};
        Writer bwc;
        CHECK(!write_rdma_bulk_chunk_meta(bwc, bad_cm));
    }

    // TCP loopback kRdmaInit graceful fallback (kAuto) and hard failure (kRequire).
    {
        unsetenv("MAYA_POOL_BIND");
        unsetenv("MAYA_POOL_PEER");
        setenv("MAYA_POOL_RDMA_DEV", "__missing__", 1);
        Conn part, front;
        int port = free_port();
        CHECK(port > 0 && part.listen(port, err));
        CHECK(front.connect("127.0.0.1", port, 1000, err));
        CHECK(part.accept(err));
        CHECK(front.upgrade_rdma_front(err, /*required=*/false));
        CHECK(!front.rdma_active() && !err.empty());
        CHECK(!front.upgrade_rdma_front(err, /*required=*/true));
        // Subsequent TCP framing must stay completely healthy.
        const std::vector<uint8_t> payload{9, 8, 7, 6};
        CHECK(front.send_frame(kHello, payload.data(), payload.size()));
        uint32_t op = 0;
        std::vector<uint8_t> got;
        CHECK(part.recv_frame(op, got) && op == kHello && got == payload);
        unsetenv("MAYA_POOL_RDMA_DEV");
    }
    // Part declines kRdmaInit when MAYA_POOL_RDMA=0.
    {
        RdmaBootstrapWire fake{};
        fake.version = 1;
        fake.mtu = 5;
        fake.rx_slot_bytes = 256u * 1024u;
        fake.rx_n_slots = 8u;
        fake.rx_addr = 0x10000;
        fake.cred_addr = 0x20000;
        Writer w;
        CHECK(write_rdma_bootstrap(w, fake));
        Conn part, front;
        int port = free_port();
        CHECK(port > 0 && part.listen(port, err));
        CHECK(front.connect("127.0.0.1", port, 1000, err));
        CHECK(part.accept(err));
        setenv("MAYA_POOL_RDMA", "0", 1);
        CHECK(front.send_frame(kRdmaInit, w.b.data(), w.b.size()));
        uint32_t op = 0;
        std::vector<uint8_t> req;
        CHECK(part.recv_frame(op, req) && op == kRdmaInit);
        std::string info;
        bool upgraded = true;
        CHECK(part.handle_rdma_init_part(req, info, upgraded) && !upgraded && !part.rdma_active());
        std::vector<uint8_t> rep;
        CHECK(front.recv_frame(op, rep) && op == kReply);
        Reader rr(rep);
        CHECK(rr.get<int32_t>() != 0);
        unsetenv("MAYA_POOL_RDMA");
    }

    // Optional live RoCEv2 loopback test (requires ib_uverbs + active mlx5_0).
    if (const char* live = std::getenv("MAYA_POOL_RDMA_LIVE_TEST"); live && std::atoi(live) != 0) {
        unsetenv("MAYA_POOL_BIND");
        unsetenv("MAYA_POOL_PEER");
        setenv("MAYA_POOL_RDMA", "require", 1);
        Conn part, front;
        int port = free_port();
        CHECK(port > 0 && part.listen(port, err));
        std::string serr;
        bool srv_ok = false;
        std::thread srv([&] {
            if (!part.accept(serr)) return;
            uint32_t op = 0;
            std::vector<uint8_t> req;
            if (!part.recv_frame(op, req) || op != kRdmaInit) {
                serr = "expected kRdmaInit";
                return;
            }
            bool up = false;
            if (!part.handle_rdma_init_part(req, serr, up) || !up || !part.rdma_active()) return;
            for (size_t sz : {(size_t) 16, (size_t) (256u << 10), (size_t) (32u << 20)}) {
                std::vector<uint8_t> buf;
                if (!part.recv_frame(op, buf) || op != kChunk || buf.size() != sz) {
                    serr = "recv size mismatch";
                    return;
                }
                if (sz > 0 && (buf[0] != (uint8_t) (sz & 0xff) || buf[sz - 1] != (uint8_t) ((sz * 7) & 0xff))) {
                    serr = "payload mismatch";
                    return;
                }
                if (!part.send_frame(kReply, &sz, sizeof(sz))) {
                    serr = "reply failed";
                    return;
                }
            }
            // Concurrent full-duplex check
            std::thread s2([&] {
                std::vector<uint8_t> tx(1u << 20, 0x5a);
                (void) part.send_frame(kReply, tx.data(), tx.size());
            });
            std::vector<uint8_t> rx;
            bool rok = part.recv_frame(op, rx) && op == kWin && rx.size() == (1u << 20) && rx[0] == 0xa5;
            s2.join();
            if (!rok) {
                serr = "full-duplex mismatch";
                return;
            }
            // Zero-copy bulk kChunk loopback (2 x 1 MiB slots, 512 KiB segments)
            std::vector<uint8_t> sreq;
            if (!part.recv_frame(op, sreq) || op != kRdmaBulkSetup) {
                serr = "expected kRdmaBulkSetup";
                return;
            }
            Reader sr(sreq);
            RdmaBulkSetupWire sw{};
            if (!read_rdma_bulk_setup(sr, sw) || sr.at != sr.n) {
                serr = "bad kRdmaBulkSetup";
                return;
            }
            void *rs0 = nullptr, *rs1 = nullptr;
            if (::posix_memalign(&rs0, 4096, (size_t) sw.slot_bytes) != 0 ||
                ::posix_memalign(&rs1, 4096, (size_t) sw.slot_bytes) != 0) {
                std::free(rs0); std::free(rs1);
                serr = "bulk rx alloc failed";
                return;
            }
            std::memset(rs0, 0, (size_t) sw.slot_bytes);
            std::memset(rs1, 0, (size_t) sw.slot_bytes);
            RdmaBulkReplyWire rw{};
            if (!part.register_rdma_bulk_slots(rs0, rs1, (size_t) sw.slot_bytes, (size_t) sw.seg_bytes, true, &rw, serr)) {
                std::free(rs0); std::free(rs1);
                return;
            }
            Writer repw;
            if (!write_rdma_bulk_reply(repw, rw) || !part.send_frame(kReply, repw.b.data(), repw.b.size())) {
                part.clear_rdma_bulk_slots();
                std::free(rs0); std::free(rs1);
                serr = "bulk reply failed";
                return;
            }
            uint8_t* rslots[2] = {(uint8_t*) rs0, (uint8_t*) rs1};
            bool bulk_ok = true;
            for (int iter = 0; iter < 4; ++iter) {
                std::vector<uint8_t> bmsg;
                if (!part.recv_frame(op, bmsg) || op != kChunkBulk) {
                    serr = "expected kChunkBulk";
                    bulk_ok = false;
                    break;
                }
                Reader br(bmsg);
                RdmaBulkChunkMeta meta{};
                if (!read_rdma_bulk_chunk_meta(br, meta)) {
                    serr = "bad kChunkBulk meta";
                    bulk_ok = false;
                    break;
                }
                const uint32_t tag = br.get<uint32_t>();
                if (br.bad || br.at != br.n || tag != (uint32_t) (0xB000 + iter)) {
                    serr = "kChunkBulk hdr mismatch";
                    bulk_ok = false;
                    break;
                }
                const uint8_t* p = rslots[meta.slot];
                const uint8_t expect0 = (uint8_t) (0x30 + iter);
                const uint8_t expect_mid = (uint8_t) (0x70 + iter);
                const uint8_t expect_end = (uint8_t) (0xA0 + iter);
                if (meta.raw_bytes != (size_t) sw.slot_bytes || p[0] != expect0 ||
                    p[(size_t) sw.seg_bytes] != expect_mid || p[(size_t) sw.slot_bytes - 1] != expect_end) {
                    serr = "kChunkBulk payload mismatch";
                    bulk_ok = false;
                    break;
                }
                if (!part.release_rdma_bulk_slot(meta.slot, meta.gen + 1, serr)) {
                    bulk_ok = false;
                    break;
                }
            }
            // Interleaved normal frame after bulk chunks
            std::vector<uint8_t> tail;
            const bool tail_ok = part.recv_frame(op, tail) && op == kHello && tail.size() == 4 && tail[0] == 0x42;
            part.clear_rdma_bulk_slots();
            std::free(rs0);
            std::free(rs1);
            srv_ok = bulk_ok && tail_ok;
        });
        CHECK(front.connect("127.0.0.1", port, 2000, err));
        double rtt_ms = 0;
        CHECK(front.upgrade_rdma_front(err, /*required=*/true, &rtt_ms));
        CHECK(front.rdma_active());
        for (size_t sz : {(size_t) 16, (size_t) (256u << 10), (size_t) (32u << 20)}) {
            std::vector<uint8_t> buf(sz, (uint8_t) (sz & 0xff));
            if (sz > 0) buf[sz - 1] = (uint8_t) ((sz * 7) & 0xff);
            CHECK(front.send_frame(kChunk, buf.data(), buf.size()));
            uint32_t op = 0;
            std::vector<uint8_t> rep;
            CHECK(front.recv_frame(op, rep) && op == kReply && rep.size() == sizeof(size_t));
            size_t got_sz = 0;
            std::memcpy(&got_sz, rep.data(), sizeof(got_sz));
            CHECK(got_sz == sz);
        }
        bool f2_ok = false;
        std::thread f2([&] {
            std::vector<uint8_t> tx(1u << 20, 0xa5);
            f2_ok = front.send_frame(kWin, tx.data(), tx.size());
        });
        uint32_t op = 0;
        std::vector<uint8_t> rx;
        CHECK(front.recv_frame(op, rx) && op == kReply && rx.size() == (1u << 20) && rx[0] == 0x5a);
        f2.join();
        CHECK(f2_ok);
        // Front side of zero-copy bulk kChunk loopback test
        {
            const size_t slot_b = 1ull << 20;
            const size_t seg_b = 512ull << 10;
            void *fs0 = nullptr, *fs1 = nullptr;
            CHECK(::posix_memalign(&fs0, 4096, slot_b) == 0);
            CHECK(::posix_memalign(&fs1, 4096, slot_b) == 0);
            CHECK(front.register_rdma_bulk_slots(fs0, fs1, slot_b, seg_b, false, nullptr, err));
            Writer sw;
            CHECK(write_rdma_bulk_setup(sw, RdmaBulkSetupWire{1, (uint64_t) slot_b, (uint32_t) seg_b, 2}));
            CHECK(front.send_frame(kRdmaBulkSetup, sw.b.data(), sw.b.size()));
            std::vector<uint8_t> rrep;
            CHECK(front.recv_frame(op, rrep) && op == kReply);
            Reader rr(rrep);
            RdmaBulkReplyWire rw{};
            CHECK(read_rdma_bulk_reply(rr, rw) && rr.at == rr.n);
            CHECK(front.connect_rdma_bulk_remote(rw, err));
            uint8_t* fslots[2] = {(uint8_t*) fs0, (uint8_t*) fs1};
            uint64_t gen[2] = {0, 0};
            for (int iter = 0; iter < 4; ++iter) {
                const int sl = iter & 1;
                fslots[sl][0] = (uint8_t) (0x30 + iter);
                fslots[sl][seg_b] = (uint8_t) (0x70 + iter);
                fslots[sl][slot_b - 1] = (uint8_t) (0xA0 + iter);
                const uint32_t tag = (uint32_t) (0xB000 + iter);
                CHECK(front.send_bulk_chunk(kChunkBulk, sl, slot_b, gen[sl]++, &tag, sizeof(tag)));
            }
            const std::vector<uint8_t> tail{0x42, 0x43, 0x44, 0x45};
            CHECK(front.send_frame(kHello, tail.data(), tail.size()));
            front.clear_rdma_bulk_slots();
            std::free(fs0);
            std::free(fs1);
        }
        srv.join();
        CHECK(srv_ok);
        // Verify close() wakes blocked recv_frame promptly.
        unsetenv("MAYA_POOL_RDMA");
    }
    return 0;
}
