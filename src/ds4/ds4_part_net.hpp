// src/ds4/ds4_part_net.hpp - the pool's link: one TCP connection between the front (the PC that runs the first layers
// and talks to the server) and a part server (the PC that runs the last layers, the head, the sampling and the DSpark
// drafter).  Frames: op (u32), flags (u32), length (u64), the payload; both ends little-endian.  TCP_NODELAY, large
// buffers, a timeout on every wait (a dead link is an error, never a hang).
#pragma once

#include "ds4_logprobs.hpp"
#include "ds4_part_rdma.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4::part {

enum Op : uint32_t {
    kHello = 1,
    kWin = 2,       // a window through the part's layers (prompt windows, a decode step)
    kVerify = 3,    // a verify window: the part judges the drafts, keeps / undoes its rows, drafts the next round
    kSample = 4,
    kDraft = 5,
    kChunks = 6,    // a run of chunks: its plan and tokens; kChunk frames follow, one a chunk
    kChunk = 7,
    kReset = 8,
    kCheckpoint = 9,
    kRestore = 10,
    kPin = 11,
    kMark = 12,
    kBegin = 13,
    kPenalties = 14,
    kBias = 15,
    kLogprobs = 16,
    kSync = 17,
    kBye = 18,
    kShm = 19,       // a front on the part's own PC: the name and size of the shared memory its chunks' rows go through
    kChunkShm = 20,  // a chunk whose rows wait in a slot of that memory: the slot, the bytes, then kChunk's header
    kBind = 21,      // --parallel: switch active conversation slot
    kStepMulti = 22, // --parallel: multi-sequence step_runs (plain or spec)
    kSampleMulti = 23,
    kVerifyMulti = 24,
    kDraftMulti = 25,
    kSlotSave = 26,
    kSlotLoad = 27,
    kCopyPrefix = 28,
    kFeedRagged = 29,
    kStepBatch = 30, // 2-micro-batch compound RPC: step_runs + verify/sample + optional next-round predrafts
    kRdmaInit = 31,      // bootstrap RoCEv2 RC QPs over the existing TCP/SSH control connection
    kRdmaReady = 32,     // RDMA ping sent over the newly connected QPs before switching traffic
    kRdmaBulkSetup = 33, // negotiate segmented zero-copy bulk RDMA_WRITE slots for kChunk
    kChunkBulk = 34,     // kChunk control header ordered strictly after bulk RDMA_WRITEs on tx_qp
    kReply = 100,
};

class Conn {
public:
    Conn() = default;
    ~Conn();
    Conn(const Conn&) = delete;
    Conn& operator=(const Conn&) = delete;
    // the front: connect to host:port within timeout_ms
    bool connect(const std::string& host, int port, int timeout_ms, std::string& err);
    // the part server: listen on port, then accept() one front at a time
    bool listen(int port, std::string& err);
    bool accept(std::string& err);
    void close();
    bool ok() const;
    bool rdma_active() const { return rdma_active_.load(std::memory_order_acquire); }
    std::string rdma_summary() const;
    // every wait after this gives up after ms (0: none)
    void set_timeout(int ms);
    bool upgrade_rdma_front(std::string& err, bool required, double* rtt_ms = nullptr);
    bool handle_rdma_init_part(const std::vector<uint8_t>& payload, std::string& info_or_err, bool& upgraded);
    uint64_t rdma_avail_memlock_bytes() const;
    bool register_rdma_bulk_slots(void* s0, void* s1, size_t slot_bytes, size_t seg_bytes,
                                  bool remote_write, RdmaBulkReplyWire* out_wire, std::string& err);
    bool connect_rdma_bulk_remote(const RdmaBulkReplyWire& remote, std::string& err);
    void clear_rdma_bulk_slots();
    bool send_bulk_chunk(uint32_t op, int slot, size_t raw_bytes, uint64_t gen,
                         const void* hdr, size_t hdr_len);
    bool release_rdma_bulk_slot(int slot, uint64_t next_gen, std::string& err);
    bool send_frame(uint32_t op, const void* a, size_t na, const void* b = nullptr, size_t nb = 0,
                    const void* c = nullptr, size_t nc = 0);
    // a frame's header, then its payload into `out` (resized)
    bool recv_frame(uint32_t& op, std::vector<uint8_t>& out);
    std::string last_error() const { return err_; }
    std::string peer() const { return peer_; }

private:
    bool send_all(const void* p, size_t n);
    bool recv_all(void* p, size_t n);
    bool send_frame_tcp(uint32_t op, const void* a, size_t na, const void* b = nullptr, size_t nb = 0,
                        const void* c = nullptr, size_t nc = 0);
    bool recv_frame_tcp(uint32_t& op, std::vector<uint8_t>& out);
    long long fd_ = -1, lfd_ = -1;
    uint32_t allowed_peer_ = 0;   // listener's front, in network byte order (0: any)
    std::atomic<int> timeout_ms_{0};
    std::unique_ptr<RdmaTransport> rdma_;
    std::atomic<bool> rdma_active_{false};
    std::string err_, peer_;
};

// Two programs on one PC (a front and a part, each on its own GPU): a block of host memory both map.  The front's GPU
// writes a chunk's rows straight into one of its two slots (the front pins the block), the part copies them out and
// frees the slot - no socket carries the rows.  A header page holds a state word a slot (0 free, 1 full).
class Shm {
public:
    Shm() = default;
    ~Shm() { close(); }
    Shm(const Shm&) = delete;
    Shm& operator=(const Shm&) = delete;
    // the front: a new block of two slots of `cap` bytes each (the name: for the part's open())
    bool create(size_t cap, std::string& err);
    // the part: the front's block
    bool open(const std::string& name, size_t cap, std::string& err);
    // the name off the file system (the mappings stay): once both sides hold it
    void unlink();
    void close();
    bool ok() const { return p_ != nullptr; }
    const std::string& name() const { return name_; }
    size_t cap() const { return cap_; }
    uint8_t* base() const { return p_; }
    size_t bytes() const { return bytes_; }
    uint8_t* slot(int i) const { return p_ + kHdr + (size_t) i * cap_; }
    bool full(int i) const;
    void set_full(int i, bool f);
    static constexpr size_t kHdr = 4096;

private:
    uint8_t* p_ = nullptr;
    size_t bytes_ = 0, cap_ = 0;
    std::string name_;
    bool owner_ = false;
};

// a payload written and read field by field
struct Writer {
    std::vector<uint8_t> b;
    template <class T> void put(const T& v) {
        const size_t o = b.size();
        b.resize(o + sizeof(T));
        std::memcpy(b.data() + o, &v, sizeof(T));
    }
    void put_bytes(const void* p, size_t n) {
        const size_t o = b.size();
        b.resize(o + n);
        if (n) std::memcpy(b.data() + o, p, n);
    }
    void put_str(const std::string& s) {
        put<uint32_t>((uint32_t) s.size());
        put_bytes(s.data(), s.size());
    }
};
struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0, at = 0;
    bool bad = false;
    Reader(const std::vector<uint8_t>& v) : p(v.data()), n(v.size()) {}
    Reader(const uint8_t* ptr, size_t len) : p(ptr), n(len) {}
    template <class T> T get() {
        T v{};
        if (at + sizeof(T) > n) {
            bad = true;
            return v;
        }
        std::memcpy(&v, p + at, sizeof(T));
        at += sizeof(T);
        return v;
    }
    const uint8_t* bytes(size_t k) {
        if (at + k > n) {
            bad = true;
            return nullptr;
        }
        const uint8_t* q = p + at;
        at += k;
        return q;
    }
    std::string str() {
        const uint32_t k = get<uint32_t>();
        const uint8_t* q = bytes(k);
        return q ? std::string((const char*) q, k) : std::string();
    }
};

// Parse and validate the tail of a kChunk end frame (after sentinel k == -1):
// two int32_t fields (took == -1 || took >= 0, front_ok in {0, 1}) with no truncation or trailing bytes.
inline bool parse_chunk_end_frame(Reader& r, int& took, int& front_ok) {
    const int32_t t = r.get<int32_t>();
    const int32_t fok = r.get<int32_t>();
    if (r.bad || (t != -1 && t < 0) || (fok != 0 && fok != 1) || r.at != r.n) return false;
    took = t;
    front_ok = fok;
    return true;
}

// Terminal events observed by the part server while draining a kChunks run's end frame.
enum class PoolChunkEndEvent {
    kValidEnd = 0,     // received k == -1 with valid (took, front_ok)
    kMalformed = 1,    // received malformed chunk or end frame (k == -3)
    kTimeout = 2,      // timed out waiting for the end frame
    kDisconnect = 3,   // link closed before or during end-frame wait (k == -2 or !pc->ok())
};

// Unified reply and invalidation contract for a pool kChunks run on the part server:
// - Success:     valid end with front_ok == 1, took in {-1, expected_n}, local run_ok, and healthy session
//                -> keep remote state, reply status 0 + payload int32(1).
// - Explicit 0:  valid end with front_ok == 0 (or count mismatch / local halt) on a healthy session
//                -> invalidate remote state, reply status 0 + payload int32(0).
// - Malformed:   k == -3 (either while waiting for rows or for end)
//                -> invalidate remote state, record fatal session error, send status 1 error envelope.
// - Timeout:     no end frame arrived in time
//                -> invalidate remote state, record fatal session error, send status 1 error envelope.
// - Disconnect:  k == -2 or closed socket
//                -> invalidate remote state BEFORE returning from part_session (no reply possible).
struct PoolChunkEndDecision {
    bool invalidate = false;
    bool disconnect = false;
    bool session_error = false;
    int32_t reply_value = 0;
};

inline PoolChunkEndDecision decide_pool_chunk_end(PoolChunkEndEvent ev, int took, int front_ok, int expected_n,
                                                  bool local_run_ok, bool session_ok) {
    PoolChunkEndDecision d;
    if (ev == PoolChunkEndEvent::kDisconnect) {
        d.invalidate = true;
        d.disconnect = true;
        return d;
    }
    if (ev == PoolChunkEndEvent::kMalformed || ev == PoolChunkEndEvent::kTimeout || !session_ok) {
        d.invalidate = true;
        d.session_error = true;
        return d;
    }
    const bool took_ok = (took == -1 || took == expected_n);
    if (front_ok == 1 && took_ok && local_run_ok) {
        d.invalidate = false;
        d.reply_value = 1;
        return d;
    }
    d.invalidate = true;
    d.reply_value = 0;
    return d;
}

// Parse a part server kReply payload produced by part_reply_send():
// - status != 0: int32 status + error string (returns false with err populated)
// - status == 0: int32(0) + double busy_ms (required 12-byte header) + optional op payload.
//   Strips the 8-byte busy_ms field in place so callers read status + payload.
inline bool parse_reply_envelope(std::vector<uint8_t>& out, double& busy_ms, std::string& err) {
    Reader r(out);
    const int32_t st = r.get<int32_t>();
    if (r.bad) {
        err = "pool: truncated reply from the part";
        return false;
    }
    if (st != 0) {
        const std::string msg = r.str();
        err = "pool: the part failed: " + (r.bad ? std::string("truncated error message") : msg);
        return false;
    }
    const double b = r.get<double>();
    if (r.bad) {
        err = "pool: status-0 reply missing busy-time header";
        return false;
    }
    busy_ms = b;
    out.erase(out.begin() + 4, out.begin() + 12);
    return true;
}

// Validate the part server's kChunks status-0 reply payload on the front.
// Reply must carry exact int32(1) when ok_here == true, and int32(0) when ok_here == false, with zero trailing bytes.
inline bool validate_pool_chunk_reply(bool ok_here, int32_t their, bool reader_bad, std::string& err,
                                      bool has_trailing = false) {
    if (reader_bad || has_trailing || (their != 0 && their != 1)) {
        err = "pool: malformed chunk reply from the part";
        return false;
    }
    if (ok_here && their != 1) {
        err = "pool: the part did not finish the run";
        return false;
    }
    if (!ok_here && their != 0) {
        err = "pool: the part did not invalidate the failed run";
        return false;
    }
    return true;
}

// Parse and validate a complete wire kReply payload for kChunks matching part_reply_send():
// status (4B == 0) + busy_ms (8B double) + result word (4B int32 in {0, 1}), zero trailing bytes.
inline bool parse_and_validate_pool_chunk_reply(const std::vector<uint8_t>& wire_reply, bool ok_here,
                                                double& busy_ms, int32_t& their, std::string& err) {
    std::vector<uint8_t> buf = wire_reply;
    if (!parse_reply_envelope(buf, busy_ms, err)) return false;
    Reader r(buf);
    (void) r.get<int32_t>();
    their = r.get<int32_t>();
    return validate_pool_chunk_reply(ok_here, their, r.bad, err, r.at != r.n);
}

inline constexpr uint32_t kProtocolVersion = 5;

// kDraftMulti has either no sampling parameters, or one record per conversation.
// Keep the in-memory layout (notably min_p before top_k) independent of the wire order.
template <class Sample>
void write_draft_samples(Writer& w, const Sample* sample, int n) {
    w.put<int32_t>(sample ? n : 0);
    if (!sample) return;
    for (int i = 0; i < n; ++i) {
        w.put<float>(sample[i].temperature);
        w.put<float>(sample[i].top_p);
        w.put<int32_t>(sample[i].top_k);
        w.put<float>(sample[i].min_p);
        w.put<uint64_t>(sample[i].seed);
        w.put<uint64_t>(sample[i].counter);
    }
}

template <class Sample>
bool read_draft_samples(Reader& r, Sample* samples, int n, bool& present) {
    const int count = r.get<int32_t>();
    if (r.bad || (count != 0 && count != n)) return false;
    present = count != 0;
    for (int i = 0; i < count; ++i) {
        samples[i].temperature = r.get<float>();
        samples[i].top_p = r.get<float>();
        samples[i].top_k = r.get<int32_t>();
        samples[i].min_p = r.get<float>();
        samples[i].seed = r.get<uint64_t>();
        samples[i].counter = r.get<uint64_t>();
    }
    return !r.bad && r.at == r.n;
}

inline constexpr uint8_t kHandH    = 1u << 0;
inline constexpr uint8_t kHandPre  = 1u << 1;
inline constexpr uint8_t kHandTopk = 1u << 2;
inline constexpr uint8_t kHandCand = 1u << 3;
inline constexpr uint8_t kHandAll  = kHandH | kHandPre | kHandTopk | kHandCand;

// Strictly lossless hand-off mask between front layers [0, K) and part layers [K, nl):
// - h and pre are always required.
// - topk is dead when L[K].ix_src is true (layer K computes fresh topk before attention).
// - cand is only read by layers >= K (before any cand_src layer) when (n + cand_blk - 1) / cand_blk > cand_topk.
inline uint8_t compute_hand_mask(bool first_is_ix_src, bool tail_uses_cand, int min_cand_ratio,
                                 int64_t max_pos, int cand_blk, int cand_topk, bool trim_enabled = true) {
    if (!trim_enabled) return kHandAll;
    uint8_t mask = kHandH | kHandPre;
    if (!first_is_ix_src) mask |= kHandTopk;
    if (tail_uses_cand) {
        const int r = min_cand_ratio > 0 ? min_cand_ratio : 1;
        const int64_t n = max_pos >= 0 ? ((max_pos + 1) / r) : 0;
        const int blk = cand_blk > 0 ? cand_blk : 1;
        if ((n + blk - 1) / blk > cand_topk) mask |= kHandCand;
    }
    return mask;
}

inline bool valid_hand_mask(uint8_t mask) {
    return (mask & ~kHandAll) == 0 && (mask & (kHandH | kHandPre)) == (kHandH | kHandPre);
}

// Split n >= 2 active sequences into two disjoint micro-batches (A, B) for 2-micro-batch cross-host pipelining.
inline bool split_micro_batches(int n, int& na, int& nb) {
    if (n < 2) {
        na = 0;
        nb = 0;
        return false;
    }
    na = n / 2;
    nb = n - na;
    return true;
}

inline void write_logprob_rows(Writer& w, const std::vector<LogprobRow>& rows) {
    w.put<uint32_t>((uint32_t) rows.size());
    for (const LogprobRow& row : rows) {
        const int32_t nn = (row.n > 0 && row.n <= kTopLogprobs) ? row.n : 0;
        w.put<int32_t>(row.id);
        w.put<float>(row.lp);
        w.put<int32_t>(nn);
        for (int32_t j = 0; j < nn; ++j) {
            w.put<int32_t>(row.top[j]);
            w.put<float>(row.top_lp[j]);
        }
    }
}

inline bool read_logprob_rows(Reader& r, std::vector<LogprobRow>& rows) {
    const uint32_t count = r.get<uint32_t>();
    if (r.bad || count > 1024u) return false;
    rows.clear();
    rows.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        LogprobRow row;
        row.id = r.get<int32_t>();
        row.lp = r.get<float>();
        const int32_t nn = r.get<int32_t>();
        if (r.bad || nn < 0 || nn > kTopLogprobs) return false;
        row.n = nn;
        for (int32_t j = 0; j < nn; ++j) {
            row.top[j] = r.get<int32_t>();
            row.top_lp[j] = r.get<float>();
        }
        if (r.bad) return false;
        rows.push_back(row);
    }
    return true;
}

struct PoolBatchItemWire {
    int32_t seq = 0;
    int64_t p0 = 0;
    std::vector<int32_t> tokens;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    uint64_t seed = 0;
    uint64_t counter = 0;
    int32_t pen_n = 0;
    float pen_repeat = 1.0f;
    float pen_freq = 0.0f;
    float pen_present = 0.0f;
    std::vector<std::pair<int32_t, float>> bias;
    int32_t lp_k = -1;
    int32_t lp_force = -1;
    uint8_t want_predraft = 0;
    float draft_conf_min = 0.0f;
    float draft_cum_min = 0.0f;
    int32_t draft_max_n = 0;
    int32_t draft_min_n = 0;
};

struct PoolBatchResultWire {
    int32_t accepted = 0;
    int32_t next = -1;
    std::vector<LogprobRow> lp;
    uint8_t has_predraft = 0;
    std::vector<int32_t> predrafts;
    std::vector<float> preconf;
};

inline bool write_batch_items(Writer& w, const std::vector<PoolBatchItemWire>& items) {
    if (items.empty() || items.size() > 64u) return false;
    w.put<uint32_t>((uint32_t) items.size());
    for (const PoolBatchItemWire& it : items) {
        if (it.tokens.empty() || it.tokens.size() > 64u || it.bias.size() > 4096u) return false;
        w.put<int32_t>(it.seq);
        w.put<int64_t>(it.p0);
        w.put<uint32_t>((uint32_t) it.tokens.size());
        for (int32_t t : it.tokens) w.put<int32_t>(t);
        w.put<float>(it.temperature);
        w.put<float>(it.top_p);
        w.put<float>(it.min_p);
        w.put<int32_t>(it.top_k);
        w.put<uint64_t>(it.seed);
        w.put<uint64_t>(it.counter);
        w.put<int32_t>(it.pen_n);
        w.put<float>(it.pen_repeat);
        w.put<float>(it.pen_freq);
        w.put<float>(it.pen_present);
        w.put<uint32_t>((uint32_t) it.bias.size());
        for (const auto& kv : it.bias) {
            w.put<int32_t>(kv.first);
            w.put<float>(kv.second);
        }
        w.put<int32_t>(it.lp_k);
        w.put<int32_t>(it.lp_force);
        w.put<uint8_t>(it.want_predraft ? 1 : 0);
        w.put<float>(it.draft_conf_min);
        w.put<float>(it.draft_cum_min);
        w.put<int32_t>(it.draft_max_n);
        w.put<int32_t>(it.draft_min_n);
    }
    return true;
}

inline bool read_batch_items(Reader& r, std::vector<PoolBatchItemWire>& items) {
    const uint32_t n = r.get<uint32_t>();
    if (r.bad || n == 0 || n > 64u) return false;
    items.clear();
    items.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        PoolBatchItemWire it;
        it.seq = r.get<int32_t>();
        it.p0 = r.get<int64_t>();
        const uint32_t nt = r.get<uint32_t>();
        if (r.bad || nt == 0 || nt > 64u) return false;
        it.tokens.resize(nt);
        for (uint32_t j = 0; j < nt; ++j) it.tokens[j] = r.get<int32_t>();
        it.temperature = r.get<float>();
        it.top_p = r.get<float>();
        it.min_p = r.get<float>();
        it.top_k = r.get<int32_t>();
        it.seed = r.get<uint64_t>();
        it.counter = r.get<uint64_t>();
        it.pen_n = r.get<int32_t>();
        it.pen_repeat = r.get<float>();
        it.pen_freq = r.get<float>();
        it.pen_present = r.get<float>();
        const uint32_t nb = r.get<uint32_t>();
        if (r.bad || nb > 4096u) return false;
        it.bias.resize(nb);
        for (uint32_t j = 0; j < nb; ++j) {
            it.bias[j].first = r.get<int32_t>();
            it.bias[j].second = r.get<float>();
        }
        it.lp_k = r.get<int32_t>();
        it.lp_force = r.get<int32_t>();
        it.want_predraft = r.get<uint8_t>() != 0 ? 1 : 0;
        it.draft_conf_min = r.get<float>();
        it.draft_cum_min = r.get<float>();
        it.draft_max_n = r.get<int32_t>();
        it.draft_min_n = r.get<int32_t>();
        if (r.bad) return false;
        items.push_back(std::move(it));
    }
    return true;
}

inline bool write_batch_results(Writer& w, const std::vector<PoolBatchResultWire>& results) {
    if (results.size() > 64u) return false;
    w.put<uint32_t>((uint32_t) results.size());
    for (const PoolBatchResultWire& res : results) {
        if (res.predrafts.size() != res.preconf.size() || res.predrafts.size() > 64u) return false;
        w.put<int32_t>(res.accepted);
        w.put<int32_t>(res.next);
        write_logprob_rows(w, res.lp);
        w.put<uint8_t>(res.has_predraft ? 1 : 0);
        if (res.has_predraft) {
            w.put<uint32_t>((uint32_t) res.predrafts.size());
            for (int32_t d : res.predrafts) w.put<int32_t>(d);
            for (float c : res.preconf) w.put<float>(c);
        }
    }
    return true;
}

inline bool read_batch_results(Reader& r, std::vector<PoolBatchResultWire>& results) {
    const uint32_t n = r.get<uint32_t>();
    if (r.bad || n > 64u) return false;
    results.clear();
    results.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        PoolBatchResultWire res;
        res.accepted = r.get<int32_t>();
        res.next = r.get<int32_t>();
        if (r.bad || !read_logprob_rows(r, res.lp)) return false;
        res.has_predraft = r.get<uint8_t>() != 0 ? 1 : 0;
        if (r.bad) return false;
        if (res.has_predraft) {
            const uint32_t nd = r.get<uint32_t>();
            if (r.bad || nd > 64u) return false;
            res.predrafts.resize(nd);
            res.preconf.resize(nd);
            for (uint32_t j = 0; j < nd; ++j) res.predrafts[j] = r.get<int32_t>();
            for (uint32_t j = 0; j < nd; ++j) res.preconf[j] = r.get<float>();
            if (r.bad) return false;
        }
        results.push_back(std::move(res));
    }
    return true;
}

inline bool validate_hello(uint32_t ver, int seqs_front, int seqs_part, std::string& err) {
    if (ver != kProtocolVersion) {
        err = "pool protocol version mismatch (got " + std::to_string(ver) + ", need " +
              std::to_string(kProtocolVersion) + ")";
        return false;
    }
    if (seqs_front < 1 || seqs_front > seqs_part) {
        err = "pool --parallel mismatch (front " + std::to_string(seqs_front) + " > part " +
              std::to_string(seqs_part) + ")";
        return false;
    }
    return true;
}

inline void pack_vl_words(const uint8_t* is_vl, int T, std::vector<uint32_t>& words) {
    words.clear();
    if (is_vl == nullptr || T <= 0) return;
    bool any = false;
    for (int t = 0; t < T; ++t)
        if (is_vl[t] != 0) {
            any = true;
            break;
        }
    if (!any) return;
    words.assign((size_t) ((T + 31) / 32), 0u);
    for (int t = 0; t < T; ++t)
        if (is_vl[t] != 0) words[(size_t) (t >> 5)] |= (1u << (t & 31));
}

inline bool vl_word_bit(const std::vector<uint32_t>& words, int idx) {
    if (idx < 0) return false;
    const size_t wi = (size_t) (idx >> 5);
    if (wi >= words.size()) return false;
    return (words[wi] & (1u << (idx & 31))) != 0u;
}

}  // namespace maya::ds4::part
