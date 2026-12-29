// src/ds4/ds4_part_impl.inc - inside Model::Impl: the pool.  Two PCs run one model: the front (the PC the
// server talks to) runs the trunk's layers [0, K), the part server the layers [K, nl), the head, the sampling and the
// DSpark drafter.  Every window's, multi-seq step's, and chunk's rows leaving layer K - 1 (the hand-off a layer split
// passes between GPUs: the streams, pre, the index picks and the candidates, F32 as computed - bit for bit what the next
// layer would read on one PC) go to the part with the new rows of the KV sources its layers read; the part sends back
// what the front needs (sampled tokens, verify verdicts, logprobs, and next-round predrafts).  Each side keeps its own
// layers' state; every call that changes the state is made on both, in order, so the two halves always hold the same
// positions. Only a single-conversation front holding the entire model can replay locally after a link failure:
// replaying the bound conversation cannot rebuild another sequence's missing layers.
//
// Supports --parallel 1..8, vision (vl_mask/vl_words), logprobs, slots (DS4SLOT2-compatible), prefix clone,
// ragged prefill, and 2-micro-batch cross-host speculative pipelining (MAYA_POOL_PIPE=1, kStepBatch).

// ---- state
int part_lo = 0, part_hi = 1 << 30;   // the trunk layers this process runs now (a front with a live link: [0, K))
bool part_srv = false;                // this process is a part server
bool front_only = false;              // a front that holds only its own layers (MAYA_MIXED_FRONT): no fallback
std::unique_ptr<part::Conn> pc;       // a front's link to its part (null or closed: none)
std::string part_host;
int part_port = 0, part_k = 0;
bool part_failed = false;   // a front: the link failed under the last call
bool part_pending = false;  // a front: the link failed between calls - the conversation must be read again here
bool front_dead = false;    // lost a link whose state cannot be replayed here; sticky until engine restart
bool part_defer = false;    // a front: forward()/step_runs() keeps its frame in part_w + part_out_pin (verify / kStepBatch sends it)
int part_timeout_ms = 20000;
part::Writer part_w;
size_t part_w_raw = 0;
uint8_t* part_out_pin = nullptr;
size_t part_out_pin_cap = 0;
bool part_first_ix_src = false;
bool part_tail_uses_cand = false;
int part_tail_cand_min_ratio = 1;
double part_net_ms = 0, part_wait_ms = 0, part_local_ms = 0;   // a front: time sending; waiting for replies; own layers
double part_remote_ms = 0;   // a front: the part's own time on the calls it answered (it says so in each answer)
double part_busy_ms = 0;     // a part: its time on the calls since its last answer
double part_busy_total = 0;
int64_t part_waits = 0, part_pre_hits = 0;
int64_t part_rounds = 0, part_tx_bytes = 0;
int64_t part_pipe_batches = 0, part_pipe_items = 0;
int64_t part_cur_chunk_p0 = 0;
uint32_t part_cur_vl_win = 0;
// DS4_POOL_PROF (a part server): every step of a call waits for the GPU and adds its time to a slot; the session's end
// prints them (the waits cost a little - for measuring only)
bool pp_on = false;
double pp_t = 0, pp_ms[16] = {};
int64_t pp_n[16] = {};
int pp_redirect = -1;   // (a run of chunks: every step into its own slot)
void pp_mark(int s) {
    if (!pp_on) return;
    cudaDeviceSynchronize();
    const double t = now_ms();
    const int k = pp_redirect >= 0 ? pp_redirect : s;
    pp_ms[k] += t - pp_t;
    ++pp_n[k];
    pp_t = t;
}
struct PartSrc {
    int sidx = -1;
};
std::vector<PartSrc> part_srcs;   // the KV sources before K that layers from K on read
std::vector<int> part_front_taps;   // d_targets indices whose layer < K (DSpine2-b8 layer 21)
// a front's run of chunks: two pinned slots, a sender thread
struct PartTxJob {
    int64_t k = 0;
    int slot = 0;
    size_t hdr_idx = 0;
    size_t raw_bytes = 0;
    size_t tap_off = 0;
    int tap_nr = 0;
    uint64_t bulk_gen = 0;
};
struct PartTx {
    uint8_t* slot[2] = {nullptr, nullptr};
    size_t cap = 0;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<PartTxJob> q;
    std::vector<std::vector<uint8_t>> hdr;  // a header a chunk
    std::atomic<int> busy[2];
    std::atomic<bool> bad{false};
    bool done = false;
    std::thread th;
    std::string err;
    int dev_id = 0;
    double send_ms = 0;
    bool shm = false;   // the slots are the shared block's (pshm): the part copies the rows out of them itself
    bool rdma_bulk = false;
    bool rdma_bulk_tried = false;
    uint64_t bulk_gen[2] = {0, 0};
} ptx;
// a part server's zero-copy bulk RDMA_WRITE receive slots (paired with front's ptx when negotiated)
struct PartRxBulk {
    uint8_t* slot[2] = {nullptr, nullptr};
    size_t cap = 0;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool ev_armed[2] = {false, false};
    int dev_id = 0;
} prx_bulk;
static bool part_rdma_bulk_on() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_POOL_RDMA_BULK");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
// a part server's fixed pinned staging buffer for decode windows (CUDA-graph-safe H2D before graphs_run)
uint8_t* part_in_pin = nullptr;
size_t part_in_pin_cap = 0;
bool part_cur_preloaded = false;
// a front and its part on one PC: the block of host memory both map (the front: created and pinned; the part: opened)
part::Shm pshm;
static bool part_trace() {   // MAYA_MIXED_TRACE=1: a line a prompt run on each side (where its time went)
    static const bool on = std::getenv("MAYA_MIXED_TRACE") != nullptr && std::atoi(std::getenv("MAYA_MIXED_TRACE")) != 0;
    return on;
}
// a part server's input: the frame being read, its sources' rows, hand-off rows, front taps, and vision mask words
struct PartRows {
    std::vector<uint8_t> buf;
    struct S {
        int sidx;
        int seq;            // -1: bound single-seq (sr.ckv/sr.ik); >= 0: sqs[seq].ckv/ik
        int64_t g_first;
        int ng;
        const uint8_t *ckv, *ik;
    };
    struct Tap {
        int j = 0;
        const float* data = nullptr;
    };
    std::vector<S> src;
    std::vector<Tap> taps;
    std::vector<uint32_t> vl_words;
    int tap_nr = 0;
    const uint8_t* hand = nullptr;
    uint8_t hand_mask = part::kHandAll;
    int T = 0, r0 = 0;   // the hand-off's rows: [r0, T) of the window / chunk
    int k = -1;
    int front_ok = 0;    // (end frame k == -1: 1 = front completed ok, 0 = front failed/stopped)
    int bulk_slot = -1;  // >= 0: payload slices point into prx_bulk.slot[bulk_slot]
    uint64_t bulk_gen = 0;
};
const PartRows* part_cur = nullptr;
const FeedPlan* part_plan_force = nullptr;
// a part server's chunks: frames the reader thread queued (k -1: the front's run ended; -2: the link closed)
std::mutex prx_mu;
std::condition_variable prx_cv;
std::deque<std::unique_ptr<PartRows>> prx_chunks;
std::deque<std::pair<uint32_t, std::vector<uint8_t>>> prx_ops;
std::unique_ptr<PartRows> prx_hold[2];
std::vector<std::vector<uint8_t>> prx_pool;   // frames' buffers to use again (a chunk's rows: hundreds of MB)
bool prx_run = false;                         // a run of chunks is being read (the reader holds back past two waiting)
double prx_wait_ms = 0, prx_copy_ms = 0;      // a run: waiting for the front's rows; copying them out of the block
void part_bulk_release_frame(PartRows& f) {
    if (f.bulk_slot < 0) return;
    const int sl = f.bulk_slot;
    const uint64_t next_gen = f.bulk_gen + 1;
    f.bulk_slot = -1;
    if (prx_bulk.ev_armed[sl] && prx_bulk.ev[sl] != nullptr) {
        (void) cudaSetDevice(prx_bulk.dev_id);
        (void) cudaEventSynchronize(prx_bulk.ev[sl]);
        prx_bulk.ev_armed[sl] = false;
    }
    if (pc != nullptr && pc->ok()) {
        std::string rerr;
        (void) pc->release_rdma_bulk_slot(sl, next_gen, rerr);
    }
}
void ptx_release_bulk() {
    if (!ptx.rdma_bulk) return;
    if (pc != nullptr) pc->clear_rdma_bulk_slots();
    if (!devs.empty()) (void) cudaSetDevice(ptx.dev_id);
    for (int i = 0; i < 2; ++i) {
        if (ptx.slot[i] != nullptr) {
            (void) cudaHostUnregister(ptx.slot[i]);
            std::free(ptx.slot[i]);
            ptx.slot[i] = nullptr;
        }
    }
    ptx.cap = 0;
    ptx.rdma_bulk = false;
    ptx.bulk_gen[0] = ptx.bulk_gen[1] = 0;
}
void prx_release_bulk() {
    if (prx_bulk.cap == 0 && prx_bulk.slot[0] == nullptr && prx_bulk.slot[1] == nullptr) return;
    if (!devs.empty()) (void) cudaSetDevice(prx_bulk.dev_id);
    for (int i = 0; i < 2; ++i) {
        if (prx_bulk.ev_armed[i] && prx_bulk.ev[i] != nullptr) {
            (void) cudaEventSynchronize(prx_bulk.ev[i]);
            prx_bulk.ev_armed[i] = false;
        }
    }
    if (pc != nullptr) pc->clear_rdma_bulk_slots();
    for (int i = 0; i < 2; ++i) {
        if (prx_bulk.slot[i] != nullptr) {
            (void) cudaHostUnregister(prx_bulk.slot[i]);
            std::free(prx_bulk.slot[i]);
            prx_bulk.slot[i] = nullptr;
        }
        if (prx_bulk.ev[i] != nullptr) {
            (void) cudaEventDestroy(prx_bulk.ev[i]);
            prx_bulk.ev[i] = nullptr;
        }
    }
    prx_bulk.cap = 0;
}
void prx_recycle(std::unique_ptr<PartRows>& f) {   // (prx_mu held)
    if (f != nullptr) {
        if (f->bulk_slot >= 0) part_bulk_release_frame(*f);
        if (f->buf.capacity() > (1u << 20) && prx_pool.size() < 4) prx_pool.push_back(std::move(f->buf));
    }
    f.reset();
}
// pre-drafting: the part drafts the next round right after a verify, with the last draft call's arguments
struct DraftArgs {
    bool set = false;
    float t = 0, tp = 1, mp = 0, conf_min = 0, cum_min = 0;
    int tk = 0, max_n = 0, min_n = 0;
    uint64_t seed = 0, counter = 0;
    bool same(const DraftArgs& o, bool counter_too) const {
        return set && o.set && t == o.t && tp == o.tp && mp == o.mp && conf_min == o.conf_min && cum_min == o.cum_min &&
               tk == o.tk && max_n == o.max_n && min_n == o.min_n && seed == o.seed && (!counter_too || counter == o.counter);
    }
};
DraftArgs part_dargs;   // the part: the last draft()'s; the front: the args its pre-draft was made with
struct PreDraft {
    bool have = false, q = false, dice = false;
    int y = -1;
    uint64_t counter = 0;
    std::vector<int> d;
    std::vector<float> c;
} part_pre;
// 2-micro-batch cross-host speculative pipeline state (front side)
struct PoolPipeState {
    int inflight_q[2] = {-1, -1};
    int inflight_n = 0;
    bool in_use[2] = {false, false};
    bool spec[2] = {false, false};
    std::vector<Model::PoolBatchItem> items[2];
    double submit_ms[2] = {0, 0};
} ppipe;

// ---- common
bool away(int il) const { return il < g.nl && (il < part_lo || il >= part_hi); }
bool part_layer_on_part(const Layer& l) const {
    if (part_srv) return !away(l.il) || (l.il >= g.nl && l.mtp);
    return l.il >= part_hi || (l.il >= g.nl && l.mtp);
}
// A full-model front also delegates the draft layers while connected. Its local
// checkpoints must have the same owners as those restored from a pooled slot.
bool checkpoint_local(const Layer& l) const {
    return !away(l.il) && !(l.mtp && part_hi < g.nl);
}
// a part server leaves the front's layers' dense weights on disk (~5 GB of VRAM for experts; MAYA_POOL_SKIP_DENSE=0:
// loads them)
static bool part_skip_dense() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_POOL_SKIP_DENSE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
bool part_link() const { return pc != nullptr && pc->ok() && part_hi < g.nl; }
static bool part_hand_trim_on() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_POOL_HAND_TRIM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
uint8_t part_hand_mask_for(int64_t max_pos) const {
    return part::compute_hand_mask(part_first_ix_src, part_tail_uses_cand, part_tail_cand_min_ratio, max_pos,
                                   g.cand_blk, g.cand_topk, part_hand_trim_on());
}
size_t part_hand_row(uint8_t mask = part::kHandAll) const {
    size_t b = 0;
    if (mask & part::kHandH) b += (size_t) g.hc * g.dim * 4;
    if (mask & part::kHandPre) b += 8 * 4;
    if (mask & part::kHandTopk) b += topk_stride() * 4;
    if (mask & part::kHandCand) b += cand_stride() * 4;
    return b;
}
bool part_ensure_out_pin(size_t need, std::string& err) {
    if (need <= part_out_pin_cap) return true;
    const size_t alloc = std::max(need, (size_t) 4u << 20);
    if (part_out_pin != nullptr) {
        for (Dev& dv : devs) {
            (void) cudaSetDevice(dv.id);
            (void) cudaStreamSynchronize(dv.st);
        }
        part_out_pin = nullptr;
        part_out_pin_cap = 0;
    }
    if (!halloc(part_out_pin, alloc, err)) return false;
    part_out_pin_cap = alloc;
    return true;
}
void part_src_list(int K) {
    part_srcs.clear();
    part_front_taps.clear();
    for (size_t s = 0; s < srcs.size(); ++s) {
        if (srcs[s].layer >= K) continue;
        bool used = false;
        for (int il = K; il < g.nl; ++il) used = used || L[(size_t) il].src == (int) s || L[(size_t) il].ik_src == (int) s;
        if (used) part_srcs.push_back({(int) s});
    }
    for (int j = 0; j < (int) g.d_targets.size(); ++j)
        if (g.d_targets[(size_t) j] < K) part_front_taps.push_back(j);
    part_first_ix_src = (K >= 0 && K < g.nl && L[(size_t) K].ix_src);
    part_tail_uses_cand = false;
    part_tail_cand_min_ratio = 0;
    for (int il = std::max(0, K); il < g.nl; ++il) {
        if (L[(size_t) il].uses_cand) {
            part_tail_uses_cand = true;
            const int r = std::max(1, L[(size_t) il].ratio);
            if (part_tail_cand_min_ratio == 0 || r < part_tail_cand_min_ratio) part_tail_cand_min_ratio = r;
        }
        if (L[(size_t) il].cand_src) break;
    }
    if (part_tail_cand_min_ratio == 0) part_tail_cand_min_ratio = 1;
}
// a run's / window's rows of the sources: g_first, ng of source s for positions [p0, p0 + T)
void part_src_rows(int s, int64_t p0, int T, int64_t& g_first, int& ng) const {
    const Src& sr = srcs[(size_t) s];
    g_first = p0 / sr.ratio;
    ng = (int) std::max<int64_t>(0, (p0 + T) / sr.ratio - g_first);
}
// the header of a rows block (sources, then the hand-off of T rows or none, then front taps, then vl_words) and its
// raw bytes
size_t part_rows_hdr(part::Writer& w, int64_t p0, int T, bool hand, int dev, int r0 = 0, int tap_nr = 0,
                     const std::vector<uint32_t>* vl_words = nullptr, uint8_t hand_mask = part::kHandAll) const {
    size_t raw = 0;
    w.put<uint32_t>((uint32_t) part_srcs.size());
    for (const PartSrc& ps : part_srcs) {
        const Src& sr = srcs[(size_t) ps.sidx];
        int64_t gf;
        int ng;
        part_src_rows(ps.sidx, p0, T, gf, ng);
        const bool hc = sr.ckv[(size_t) dev] != nullptr, hi = sr.ik[(size_t) dev] != nullptr;
        w.put<int32_t>(ps.sidx);
        w.put<int32_t>(-1);   // single-seq
        w.put<int64_t>(gf);
        w.put<int32_t>(ng);
        w.put<uint8_t>(hc ? 1 : 0);
        w.put<uint8_t>(hi ? 1 : 0);
        raw += (size_t) ng * ((hc ? ckv_rb() : 0) + (hi ? ik_rb() : 0));
    }
    w.put<int32_t>(hand ? T : 0);
    w.put<int32_t>(hand ? r0 : 0);
    w.put<uint8_t>(hand ? hand_mask : 0u);
    const uint32_t nt_send = tap_nr > 0 ? (uint32_t) part_front_taps.size() : 0u;
    w.put<uint32_t>(nt_send);
    w.put<int32_t>(nt_send > 0 ? tap_nr : 0);
    for (uint32_t i = 0; i < nt_send; ++i) w.put<int32_t>(part_front_taps[i]);
    const uint32_t nvl = vl_words != nullptr ? (uint32_t) vl_words->size() : 0u;
    w.put<uint32_t>(nvl);
    for (uint32_t i = 0; i < nvl; ++i) w.put<uint32_t>((*vl_words)[i]);
    if (hand) raw += (size_t) (T - r0) * part_hand_row(hand_mask);
    if (nt_send > 0) raw += (size_t) nt_send * (size_t) tap_nr * (size_t) g.dim * sizeof(float);
    return raw;
}
void part_taps_pack(uint8_t* dst, int tap_nr, const float* src_taps = nullptr) const {
    const float* base = src_taps != nullptr ? src_taps : h_taps;
    if (tap_nr <= 0 || part_front_taps.empty() || base == nullptr) return;
    const size_t nt = g.d_targets.size(), D = (size_t) g.dim, row_b = D * sizeof(float);
    float* out = reinterpret_cast<float*>(dst);
    for (int j : part_front_taps) {
        for (int r = 0; r < tap_nr; ++r) {
            std::memcpy(out + (size_t) r * D, base + ((size_t) r * nt + (size_t) j) * D, row_b);
        }
        out += (size_t) tap_nr * D;
    }
}
// the raw bytes after it, from device dev into dst on stream s: each source's KV rows, its index keys, then the
// masked parts of the hand-off (x: the window's or the chunk's buffers)
bool part_rows_d2h(uint8_t* dst, int64_t p0, int T, const Xfer* hand, int dev, cudaStream_t s, std::string& err,
                   int r0 = 0, uint8_t hand_mask = part::kHandAll) {
    for (const PartSrc& ps : part_srcs) {
        const Src& sr = srcs[(size_t) ps.sidx];
        int64_t gf;
        int ng;
        part_src_rows(ps.sidx, p0, T, gf, ng);
        if (ng <= 0) continue;
        if (sr.ckv[(size_t) dev] != nullptr) {
            CK(cudaMemcpyAsync(dst, sr.ckv[(size_t) dev] + (size_t) gf * ckv_rb(), (size_t) ng * ckv_rb(),
                               cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ckv_rb();
        }
        if (sr.ik[(size_t) dev] != nullptr) {
            CK(cudaMemcpyAsync(dst, sr.ik[(size_t) dev] + (size_t) gf * ik_rb(), (size_t) ng * ik_rb(),
                               cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ik_rb();
        }
    }
    if (hand != nullptr)
        for (int i = 0; i < hand->n; ++i) {   // (each ticked part's rows [r0, T))
            if ((hand_mask & (1u << i)) == 0) continue;
            const size_t row = hand->bytes[i] / (size_t) T, n = (size_t) (T - r0) * row;
            CK(cudaMemcpyAsync(dst, (const uint8_t*) hand->src[i] + (size_t) r0 * row, n, cudaMemcpyDeviceToHost, s));
            dst += n;
        }
    return true;
}
// a part server: a rows block read from r (pointers into its frame, or into raw_ext for kChunkBulk)
bool part_rows_parse(part::Reader& r, PartRows& pr, const uint8_t* raw_ext = nullptr, size_t raw_ext_len = 0) {
    const uint32_t ns = r.get<uint32_t>();
    struct M {
        int sidx, seq;
        int64_t gf;
        int ng;
        bool hc, hi;
    };
    std::vector<M> ms;
    ms.reserve(ns);
    for (uint32_t i = 0; i < ns && !r.bad; ++i) {
        M m;
        m.sidx = r.get<int32_t>();
        m.seq = r.get<int32_t>();
        m.gf = r.get<int64_t>();
        m.ng = r.get<int32_t>();
        m.hc = r.get<uint8_t>() != 0;
        m.hi = r.get<uint8_t>() != 0;
        ms.push_back(m);
    }
    pr.T = r.get<int32_t>();
    pr.r0 = r.get<int32_t>();
    pr.hand_mask = r.get<uint8_t>();
    const uint32_t nt_send = r.get<uint32_t>();
    pr.tap_nr = r.get<int32_t>();
    std::vector<int> tap_js;
    tap_js.reserve(nt_send);
    for (uint32_t i = 0; i < nt_send && !r.bad; ++i) tap_js.push_back(r.get<int32_t>());
    const uint32_t nvl = r.get<uint32_t>();
    if (r.bad || nvl > 4096u) return false;
    pr.vl_words.resize(nvl);
    for (uint32_t i = 0; i < nvl && !r.bad; ++i) pr.vl_words[i] = r.get<uint32_t>();
    if (r.bad || pr.r0 < 0 || (pr.T > 0 && (pr.r0 >= pr.T || !part::valid_hand_mask(pr.hand_mask))) || pr.tap_nr < 0 ||
        (nt_send > 0 && (pr.tap_nr <= 0 || pr.tap_nr > std::max(tap_cap, chunk))))
        return false;
    part::Reader rr_ext(raw_ext, raw_ext_len);
    part::Reader& dr = (raw_ext != nullptr) ? rr_ext : r;
    pr.src.clear();
    for (const M& m : ms) {
        if (m.sidx < 0 || m.sidx >= (int) srcs.size()) return false;
        if (m.seq >= 0 && (sqs.empty() || m.seq >= (int) sqs.size())) return false;
        if (m.ng < 0) return false;
        PartRows::S s{m.sidx, m.seq, m.gf, m.ng, nullptr, nullptr};
        if (m.hc) s.ckv = dr.bytes((size_t) m.ng * ckv_rb());
        if (m.hi) s.ik = dr.bytes((size_t) m.ng * ik_rb());
        pr.src.push_back(s);
    }
    pr.hand = pr.T > 0 ? dr.bytes((size_t) (pr.T - pr.r0) * part_hand_row(pr.hand_mask)) : nullptr;
    pr.taps.clear();
    for (uint32_t i = 0; i < nt_send; ++i) {
        const int j = tap_js[i];
        if (j < 0 || j >= (int) g.d_targets.size()) return false;
        const uint8_t* ptr = dr.bytes((size_t) pr.tap_nr * (size_t) g.dim * sizeof(float));
        if (ptr == nullptr) return false;
        pr.taps.push_back({j, reinterpret_cast<const float*>(ptr)});
    }
    if (raw_ext != nullptr) return !r.bad && !dr.bad && dr.at == dr.n;
    return !r.bad;
}
// a part server: the sources' rows of pr into this device's copies (before the first layer reads them)
bool part_src_h2d(const PartRows& pr, int di, cudaStream_t s, std::string& err) {
    for (const PartRows::S& x : pr.src) {
        if (x.ng <= 0) continue;
        uint8_t* ckv_dst = nullptr;
        uint8_t* ik_dst = nullptr;
        if (x.seq >= 0 && !sqs.empty()) {
            const SeqState& q = sqs[(size_t) x.seq];
            if ((size_t) x.sidx < q.ckv.size()) ckv_dst = q.ckv[(size_t) x.sidx][(size_t) di];
            if ((size_t) x.sidx < q.ik.size()) ik_dst = q.ik[(size_t) x.sidx][(size_t) di];
        } else {
            Src& sr = srcs[(size_t) x.sidx];
            ckv_dst = sr.ckv[(size_t) di];
            ik_dst = sr.ik[(size_t) di];
        }
        if (x.ckv != nullptr && ckv_dst != nullptr)
            CK(cudaMemcpyAsync(ckv_dst + (size_t) x.g_first * ckv_rb(), x.ckv, (size_t) x.ng * ckv_rb(),
                               cudaMemcpyHostToDevice, s));
        if (x.ik != nullptr && ik_dst != nullptr)
            CK(cudaMemcpyAsync(ik_dst + (size_t) x.g_first * ik_rb(), x.ik, (size_t) x.ng * ik_rb(),
                               cudaMemcpyHostToDevice, s));
    }
    if (pr.bulk_slot >= 0 && prx_bulk.ev[pr.bulk_slot] != nullptr) {
        CK(cudaEventRecord(prx_bulk.ev[pr.bulk_slot], s));
        prx_bulk.ev_armed[pr.bulk_slot] = true;
    }
    return true;
}
bool part_hand_h2d(const PartRows& pr, const Xfer& x, int T, cudaStream_t s, std::string& err) {
    if (pr.hand == nullptr || pr.T != T) {
        err = "pool: a hand-off of " + std::to_string(pr.T) + " rows for a window of " + std::to_string(T);
        return false;
    }
    const uint8_t* q = pr.hand;
    for (int i = 0; i < x.n; ++i) {
        if ((pr.hand_mask & (1u << i)) == 0) continue;
        const size_t row = x.bytes[i] / (size_t) T, n = (size_t) (T - pr.r0) * row;
        CK(cudaMemcpyAsync((uint8_t*) x.dst[i] + (size_t) pr.r0 * row, q, n, cudaMemcpyHostToDevice, s));
        q += n;
    }
    if (pr.bulk_slot >= 0 && prx_bulk.ev[pr.bulk_slot] != nullptr) {
        CK(cudaEventRecord(prx_bulk.ev[pr.bulk_slot], s));
        prx_bulk.ev_armed[pr.bulk_slot] = true;
    }
    return true;
}
bool part_taps_apply(const PartRows& pr, int di, cudaStream_t s, bool from_chunk, std::string& err) {
    if (pr.taps.empty() || pr.tap_nr <= 0 || g.n_mtp == 0) return true;
    const size_t nt = g.d_targets.size(), D = (size_t) g.dim, row_b = D * sizeof(float);
    Dev& d = devs[(size_t) di];
    if (ragged.active && h_taps_rag != nullptr) {
        if ((size_t) pr.tap_nr * nt * D > h_taps_rag_cap) {
            err = "pool: ragged front taps exceed h_taps_rag capacity";
            return false;
        }
        if (!wait_seed(s, err)) return false;
        for (const PartRows::Tap& tp : pr.taps)
            for (int row = 0; row < pr.tap_nr; ++row)
                std::memcpy(h_taps_rag + ((size_t) row * nt + (size_t) tp.j) * D, tp.data + (size_t) row * D, row_b);
        return true;
    }
    const bool to_dev = !from_chunk && devs.size() == 1 && !part_link() && dump_d == nullptr &&
                        d.d_taps != nullptr && pr.tap_nr <= kWin;
    if (!from_chunk && h_taps != nullptr) {
        if (!wait_seed(s, err)) return false;
    }
    for (const PartRows::Tap& tp : pr.taps) {
        if (to_dev) {
            CK(cudaMemcpy2DAsync(d.d_taps + (size_t) tp.j * D, nt * row_b, tp.data, row_b, row_b, (size_t) pr.tap_nr,
                                 cudaMemcpyHostToDevice, s));
        } else if (h_taps != nullptr) {
            for (int row = 0; row < pr.tap_nr; ++row)
                std::memcpy(h_taps + ((size_t) row * nt + (size_t) tp.j) * D, tp.data + (size_t) row * D, row_b);
        }
    }
    return true;
}
// a part server: copy decode-window inputs into a fixed pinned buffer and issue H2D BEFORE CUDA graph capture/replay
bool part_preload_window(int T, std::string& err) {
    if (!part_srv || part_cur == nullptr || part_lo >= g.nl) return true;
    const PartRows& pr = *part_cur;
    const int di = L[(size_t) part_lo].dev;
    Dev& d = devs[(size_t) di];
    CK(cudaSetDevice(d.id));
    size_t need = 0;
    for (const PartRows::S& x : pr.src) {
        if (x.ng <= 0) continue;
        if (x.ckv != nullptr) need += (size_t) x.ng * ckv_rb();
        if (x.ik != nullptr) need += (size_t) x.ng * ik_rb();
    }
    const Xfer hx = hand_xfer(nullptr, d, T, false);
    if (pr.hand == nullptr || pr.T != T) {
        err = "pool: a hand-off of " + std::to_string(pr.T) + " rows for a window of " + std::to_string(T);
        return false;
    }
    for (int i = 0; i < hx.n; ++i) {
        if ((pr.hand_mask & (1u << i)) == 0) continue;
        const size_t row = hx.bytes[i] / (size_t) T;
        need += (size_t) (T - pr.r0) * row;
    }
    const size_t tap_bytes = (size_t) pr.tap_nr * (size_t) g.dim * sizeof(float);
    need += pr.taps.size() * tap_bytes;
    if (need > part_in_pin_cap) {
        const size_t alloc = std::max(need, (size_t) 8u << 20);
        if (part_in_pin != nullptr) {
            (void) cudaStreamSynchronize(d.st);
            part_in_pin = nullptr;
            part_in_pin_cap = 0;
        }
        if (!halloc(part_in_pin, alloc, err)) return false;
        part_in_pin_cap = alloc;
    }
    PartRows staged;
    staged.T = pr.T;
    staged.r0 = pr.r0;
    staged.tap_nr = pr.tap_nr;
    staged.hand_mask = pr.hand_mask;
    uint8_t* p = part_in_pin;
    for (const PartRows::S& x : pr.src) {
        PartRows::S sx{x.sidx, x.seq, x.g_first, x.ng, nullptr, nullptr};
        if (x.ng > 0 && x.ckv != nullptr) {
            const size_t nb = (size_t) x.ng * ckv_rb();
            std::memcpy(p, x.ckv, nb);
            sx.ckv = p;
            p += nb;
        }
        if (x.ng > 0 && x.ik != nullptr) {
            const size_t nb = (size_t) x.ng * ik_rb();
            std::memcpy(p, x.ik, nb);
            sx.ik = p;
            p += nb;
        }
        staged.src.push_back(sx);
    }
    size_t hand_total = 0;
    for (int i = 0; i < hx.n; ++i)
        if ((pr.hand_mask & (1u << i)) != 0)
            hand_total += (size_t) (T - pr.r0) * (hx.bytes[i] / (size_t) T);
    std::memcpy(p, pr.hand, hand_total);
    staged.hand = p;
    p += hand_total;
    for (const PartRows::Tap& tp : pr.taps) {
        std::memcpy(p, tp.data, tap_bytes);
        staged.taps.push_back({tp.j, reinterpret_cast<const float*>(p)});
        p += tap_bytes;
    }
    if (!part_src_h2d(staged, di, d.st, err) || !part_hand_h2d(staged, hx, T, d.st, err) ||
        !part_taps_apply(staged, di, d.st, false, err))
        return false;
    part_cur_preloaded = true;
    return true;
}

// ---- the front
bool part_send_3(uint32_t op, const void* a, size_t na, const void* b = nullptr, size_t nb = 0,
                 const void* c = nullptr, size_t nc = 0) {
    if (!part_link()) return false;
    const double t0 = now_ms();
    const bool ok = pc->send_frame(op, a, na, b, nb, c, nc);
    part_net_ms += now_ms() - t0;
    part_tx_bytes += (int64_t) (na + nb + nc);
    if (!ok) part_lost("sending: " + pc->last_error());
    return ok;
}
bool part_send(uint32_t op, const part::Writer& w, const void* raw = nullptr, size_t nraw = 0) {
    return part_send_3(op, w.b.data(), w.b.size(), raw, nraw, nullptr, 0);
}
// a reply: its status (0 ok, else the part's error, given in err)
bool part_reply(std::vector<uint8_t>& out, std::string& err, int timeout_ms = -1) {
    if (!part_link()) {
        err = "pool: no link";
        part_failed = true;
        return false;
    }
    const double t0 = now_ms();
    pc->set_timeout(timeout_ms > 0 ? timeout_ms : part_timeout_ms);
    uint32_t op = 0;
    const bool ok = pc->recv_frame(op, out);
    part_wait_ms += now_ms() - t0;
    if (!ok || op != part::kReply) {
        err = "pool: " + (ok ? std::string("an unexpected frame") : pc->last_error());
        part_lost(err);
        return false;
    }
    double busy_ms = 0;
    if (!part::parse_reply_envelope(out, busy_ms, err)) {
        part_lost(err);
        return false;
    }
    part_remote_ms += busy_ms;
    ++part_waits;
    return true;
}
// A full-model, single-conversation front can recover by replaying its token history.
void part_lost(const std::string& why) {
    if (front_dead) return;
    if (pc != nullptr) pc->close();
    front_dead = front_only || sqs.size() > 1;
    if (front_dead) {
        std::fprintf(stderr, "ds4 pool: the link to the part failed (%s) - the split state needs a fresh engine\n",
                     why.c_str());
        state_dirty = true;
        for (SeqState& q : sqs) q.state_dirty = true;
    } else {
        std::fprintf(stderr, "ds4 pool: the link to the part failed (%s) - this PC runs every layer from here\n",
                     why.c_str());
        part_hi = 1 << 30;
    }
    part_failed = true;
    part_pending = true;
    part_pre.have = false;
    ppipe.inflight_n = 0;
    ppipe.inflight_q[0] = ppipe.inflight_q[1] = -1;
    ppipe.in_use[0] = ppipe.in_use[1] = false;
    if (!ptx.th.joinable()) ptx_release_bulk();
    ptx.rdma_bulk_tried = false;
}
bool part_connect(std::string& err) {
    pc = std::make_unique<part::Conn>();
    if (!pc->connect(part_host, part_port, 5000, err)) return false;
    pc->set_timeout(part_timeout_ms * 6);   // (the first answer: the part may still warm up)
    part::Writer w;
    w.put<uint32_t>(part::kProtocolVersion);
    w.put<int32_t>(g.nl);
    w.put<int32_t>(g.dim);
    w.put<int32_t>(g.vocab);
    w.put<int64_t>(o.max_context);
    w.put<int32_t>(chunk);
    w.put<int32_t>(g.n_mtp);
    w.put<int32_t>(std::max(1, o.seqs));
    w.put<int32_t>(g.d_block);
    w.put<uint8_t>(dice_cfg.enabled);
    w.put<float>(dice_cfg.alpha);
    w.put<float>(dice_cfg.sigma);
    w.put<int32_t>(dice_cfg.conf_mode);
    if (!pc->send_frame(part::kHello, w.b.data(), w.b.size())) {
        err = "pool: " + pc->last_error();
        return false;
    }
    uint32_t op = 0;
    std::vector<uint8_t> out;
    if (!pc->recv_frame(op, out) || op != part::kReply) {
        err = "pool: no answer to hello (" + pc->last_error() + ")";
        pc->close();
        return false;
    }
    part::Reader r(out);
    const int32_t st = r.get<int32_t>();
    const std::string msg = r.str();
    const int32_t K = r.get<int32_t>();
    if (st != 0 || r.bad || r.at != r.n || K <= 0 || K >= g.nl) {
        err = "pool: the part refused: " + msg;
        pc->close();
        return false;
    }
    if (front_only && K != part_hi) {
        err = "the part starts at layer " + std::to_string(K) + ", this front ends at " + std::to_string(part_hi);
        pc->close();
        return false;
    }
    part_k = K;
    part_hi = K;
    part_src_list(K);
    part_pending = false;
    part_failed = false;
    const uint8_t mask_short = part_hand_mask_for(0);
    const uint8_t mask_long = part_hand_mask_for(o.max_context > 0 ? o.max_context - 1 : 0);
    std::fprintf(stderr, "ds4 pool: layers 0-%d here, %d-%d, the head, sampling and the drafter on %s (%s); %zu KV "
                 "source(s) shipped, hand_trim=%s first_ix_src=%d tail_uses_cand=%d row_short=%zuB row_long=%zuB\n",
                 K - 1, K, g.nl - 1, pc->peer().c_str(), msg.c_str(), part_srcs.size(),
                 part_hand_trim_on() ? "on" : "off", part_first_ix_src ? 1 : 0, part_tail_uses_cand ? 1 : 0,
                 part_hand_row(mask_short), part_hand_row(mask_long));
    const part::RdmaMode rm = part::rdma_mode_from_env(std::getenv("MAYA_POOL_RDMA"), /*is_part=*/false);
    if (rm != part::RdmaMode::kOff) {
        std::string rdma_err;
        double rtt_ms = 0.0;
        if (!pc->upgrade_rdma_front(rdma_err, rm == part::RdmaMode::kRequire, &rtt_ms)) {
            err = "pool: RDMA required but failed: " + rdma_err;
            pc->close();
            return false;
        }
        if (pc->rdma_active()) {
            std::fprintf(stderr, "ds4 pool: RDMA RoCEv2 active (%s, ping %.3f ms)\n",
                         pc->rdma_summary().c_str(), rtt_ms);
        } else {
            std::fprintf(stderr, "ds4 pool: RDMA unavailable (%s) - continuing over TCP\n", rdma_err.c_str());
        }
    }
    return true;
}
// forward()'s end on a front: the window's frame (its tokens, vl_win mask, sources' new rows, hand-off) built - sent as
// kWin, or kept for verify (part_defer)
bool part_window_out(int64_t p0, int T, const int* tk, int logits_rows, int seed_rows, std::string& err) {
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    cudaSetDevice(d.id);
    uint32_t vl_win = 0;
    for (int t = 0; t < T && !imgs.empty() && t < 32; ++t)
        if (in_image(p0 + t)) vl_win |= 1u << t;
    part::Writer w;
    w.put<int64_t>(p0);
    w.put<int32_t>(T);
    w.put<int32_t>(logits_rows);
    w.put<int32_t>(seed_rows);
    w.put<uint32_t>(vl_win);
    w.put_bytes(tk, (size_t) T * 4);
    const size_t tap_nr = part_front_taps.empty() ? 0u : (size_t) T;
    const size_t tap_bytes = tap_nr * part_front_taps.size() * (size_t) g.dim * sizeof(float);
    const uint8_t hmask = part_hand_mask_for(p0 + T - 1);
    const size_t raw = part_rows_hdr(w, p0, T, true, dl, 0, (int) tap_nr, nullptr, hmask);
    if (!part_ensure_out_pin(raw, err)) return false;
    const Xfer x = hand_xfer(nullptr, d, T, true);
    Xfer hx = x;   // (the device side of the hand-off: x.src)
    if (!part_rows_d2h(part_out_pin, p0, T, &hx, dl, d.st, err, 0, hmask)) return false;
    CK(cudaStreamSynchronize(d.st));
    if (tap_bytes > 0) {
        for (int j : part_front_taps) {
            const int td = L[(size_t) g.d_targets[(size_t) j]].dev;
            if (td != dl) {
                CK(cudaSetDevice(devs[(size_t) td].id));
                CK(cudaStreamSynchronize(devs[(size_t) td].st));
            }
        }
        CK(cudaSetDevice(d.id));
        part_taps_pack(part_out_pin + (raw - tap_bytes), (int) tap_nr);
    }
    part_local_ms += 0;
    if (part_defer) {
        part_w = std::move(w);
        part_w_raw = raw;
        return true;
    }
    if (!part_send_3(part::kWin, w.b.data(), w.b.size(), part_out_pin, raw)) {
        err = "pool: the link failed";
        return false;
    }
    return true;
}
bool part_verify(int y, const std::vector<int>& drafts, float temperature, float top_p, int top_k, float min_p,
                 uint64_t seed, uint64_t counter, int& accepted, int& next, std::string& err) {
    const int n = (int) std::min<size_t>(drafts.size(), (size_t) kWin - 1);
    const int T = n + 1;
    const int64_t p0 = pos;
    int tk[kWin];
    tk[0] = y;
    for (int i = 0; i < n; ++i) tk[i + 1] = drafts[(size_t) i];
    part_defer = true;
    spec_win = true;
    graphs_step = true;
    const double tv = now_ms();
    const bool ok = forward(tk, T, T, err, 0);
    graphs_step = false;
    spec_win = false;
    part_defer = false;
    if (!ok) return false;
    part_local_ms += now_ms() - tv;
    part::Writer w;
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    if (!part_send_3(part::kVerify, w.b.data(), w.b.size(), part_w.b.data(), part_w.b.size(), part_out_pin,
                     part_w_raw)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> out;
    if (!part_reply(out, err)) return false;
    part::Reader r(out);
    (void) r.get<int32_t>();
    const int m = r.get<int32_t>();
    next = r.get<int32_t>();
    part_take_pre(r, next);
    std::vector<LogprobRow> got_lp;
    if (!part::read_logprob_rows(r, got_lp)) {
        err = "pool: a bad verify logprobs payload";
        part_lost(err);
        return false;
    }
    if (r.bad || r.at != r.n || m < 0 || m > n || next < 0 || next >= g.vocab) {
        err = "pool: a bad verify answer";
        part_lost(err);
        return false;
    }
    if (lp_k >= 0) lp_rows = std::move(got_lp);
    st.verify_ms += now_ms() - tv;
    drafts_q = false;
    rollback(p0, T, m + 1);
    accepted = m;
    mg_round(m, n);
    ++part_rounds;
    st.drafts_offered += n;
    st.drafts_accepted += m;
    for (int i = 0; i < n && i <= m && i < 8; ++i) {
        ++st.draft_reached[i];
        if (i < m) ++st.draft_kept[i];
    }
    return true;
}
bool part_draft(int y, std::vector<int>& out, std::vector<float>& conf, std::string& err, float temperature,
                float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter, int max_n, float conf_min,
                float cum_min, int min_n) {
    DraftArgs a;
    a.set = true;
    a.t = temperature;
    a.tp = top_p;
    a.tk = top_k;
    a.mp = min_p;
    a.seed = seed;
    a.counter = counter;
    a.max_n = max_n;
    a.conf_min = conf_min;
    a.cum_min = cum_min;
    a.min_n = min_n;
    const double t0 = now_ms();
    const bool use_dice = dice_cfg.enabled && temperature > 0.0f;
    DraftArgs a_cut = a;   // (the pre-draft's: the whole block, cut here)
    a_cut.max_n = part_dargs.max_n;
    a_cut.conf_min = part_dargs.conf_min;
    a_cut.cum_min = part_dargs.cum_min;
    a_cut.min_n = part_dargs.min_n;
    const bool need_counter = part_pre.q || part_pre.dice || dice_cfg.enabled;
    const bool min_n_ok = !(min_n > 0 && part_pre.d.empty());
    bool pre_hit = false;
    if (part_pre.have && part_pre.y == y && a_cut.same(part_dargs, /*counter_too=*/false) &&
        (!need_counter || (part_pre.counter == a.counter && part_pre.dice == use_dice)) && min_n_ok) {
        pre_hit = true;
        out.clear();
        conf.clear();
        double cum = 1.0;
        for (size_t i = 0; i < part_pre.d.size(); ++i) {
            if (max_n > 0 && (int) i >= max_n) break;
            cum *= part_pre.c[i];
            if ((int) i >= min_n && (part_pre.c[i] < conf_min || cum < cum_min)) break;
            out.push_back(part_pre.d[i]);
            conf.push_back(part_pre.c[i]);
        }
        drafts_q = part_pre.q;
        part_pre.have = false;
        ++part_pre_hits;
    } else {
        part_pre.have = false;
        part::Writer w;
        w.put<int32_t>(y);
        w.put<float>(temperature);
        w.put<float>(top_p);
        w.put<int32_t>(top_k);
        w.put<float>(min_p);
        w.put<uint64_t>(seed);
        w.put<uint64_t>(counter);
        w.put<int32_t>(max_n);
        w.put<float>(conf_min);
        w.put<float>(cum_min);
        w.put<int32_t>(min_n);
        if (!part_send(part::kDraft, w)) {
            err = "pool: the link failed";
            return false;
        }
        std::vector<uint8_t> rep;
        if (!part_reply(rep, err)) return false;
        part::Reader r(rep);
        (void) r.get<int32_t>();
        const int nd = r.get<int32_t>();
        drafts_q = r.get<uint8_t>() != 0;
        if (r.bad || nd < 0 || nd > kWin) {
            err = "pool: a bad draft count";
            part_lost(err);
            return false;
        }
        out.resize((size_t) nd);
        conf.resize((size_t) nd);
        for (int& tok : out) {
            tok = r.get<int32_t>();
            if (tok < 0 || tok >= g.vocab) r.bad = true;
        }
        for (float& v : conf) v = r.get<float>();
        if (r.bad || r.at != r.n) {
            err = "pool: a bad draft answer";
            part_lost(err);
            return false;
        }
    }
    if (drafts_q) {
        dq_temp = temperature;
        dq_top_p = top_p;
        dq_top_k = top_k;
        dq_min_p = min_p;
        dq_seed = seed;
        dq_counter = counter;
    }
    part_dargs = a;
    if (max_drafts > 0 && (int) out.size() > max_drafts) {
        out.resize((size_t) max_drafts);
        conf.resize((size_t) max_drafts);
    }
    if (mg.on) mg_draft(y, pre_hit ? part_pre.d : out, out);
    st.draft_ms += now_ms() - t0;
    ++st.drafts_rounds;
    return true;
}
// sample() on a front: -2 when the link failed (Model::sample reads the conversation again and samples here)
int part_sample(float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter) {
    part::Writer w;
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    if (!part_send(part::kSample, w)) return -2;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return -2;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int t = r.get<int32_t>();
    part_take_pre(r, t);
    std::vector<LogprobRow> got_lp;
    if (!part::read_logprob_rows(r, got_lp) || r.bad || r.at != r.n || t < 0 || t >= g.vocab) {
        part_lost("pool: a bad sample answer");
        return -2;
    }
    if (lp_k >= 0) lp_rows = std::move(got_lp);
    return t;
}
// a simple call made on the part too (no answer: a failure there shows at the next answer)
void part_mirror(uint32_t op, const part::Writer& w) {
    if (part_link()) (void) part_send(op, w);
}
bool part_restore_check(int64_t limit, bool here, int64_t here_pos) {
    part::Writer w;
    w.put<int64_t>(limit);
    if (!part_send(part::kRestore, w)) return false;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const bool ok = r.get<int32_t>() != 0;
    const int64_t p = r.get<int64_t>();
    if (r.bad || r.at != r.n || ok != here || (ok && p != here_pos)) {
        part_lost("the part restored to " + std::to_string(ok ? p : -1) + ", this PC to " +
                  std::to_string(here ? here_pos : -1));
        return false;
    }
    return true;
}
bool part_copy_prefix(int src_seq, int64_t limit, int64_t here_pos, std::string& err) {
    part::Writer w;
    w.put<int32_t>(src_seq);
    w.put<int64_t>(limit);
    if (!part_send(part::kCopyPrefix, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int64_t their_pos = r.get<int64_t>();
    if (r.bad || r.at != r.n || their_pos != here_pos) {
        err = "pool: copy_prefix mismatch (part " + std::to_string(their_pos) + " vs front " +
              std::to_string(here_pos) + ")";
        part_lost(err);
        return false;
    }
    return true;
}
// build a multi-sequence step frame (kStepMulti / kVerifyMulti / kStepBatch payload) from the front's L[part_hi - 1]
bool part_step_runs_build(const int* sv, const int* tk, const int* lens, int n, int T, bool spec, part::Writer& w,
                          size_t& out_raw, std::string& err) {
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    CK(cudaSetDevice(d.id));
    w = part::Writer{};
    out_raw = 0;
    w.put<int32_t>(n);
    w.put<uint8_t>(spec ? 1 : 0);
    w.put<int32_t>(T);
    int64_t max_pos = 0;
    for (int i = 0; i < n; ++i) {
        const int64_t p0 = sqs[(size_t) sv[i]].pos;
        w.put<int32_t>(sv[i]);
        w.put<int32_t>(lens[i]);
        w.put<int64_t>(p0);
        if (lens[i] > 0) max_pos = std::max(max_pos, p0 + lens[i] - 1);
    }
    w.put_bytes(tk, (size_t) T * 4);
    const uint8_t hmask = part_hand_mask_for(max_pos);

    // Header: per-(seq, part_src) KV rows, T handoff rows, T front taps
    size_t raw = 0;
    struct SrcJob {
        int sidx, seq;
        int64_t gf;
        int ng;
        bool hc, hi;
    };
    std::vector<SrcJob> sjobs;
    sjobs.reserve((size_t) n * part_srcs.size());
    for (int i = 0; i < n; ++i) {
        const int sid = sv[i];
        const int64_t p0 = sqs[(size_t) sid].pos;
        const SeqState& q = sqs[(size_t) sid];
        for (const PartSrc& ps : part_srcs) {
            int64_t gf;
            int ng;
            part_src_rows(ps.sidx, p0, lens[i], gf, ng);
            const bool hc = (size_t) ps.sidx < q.ckv.size() && q.ckv[(size_t) ps.sidx][(size_t) dl] != nullptr;
            const bool hi = (size_t) ps.sidx < q.ik.size() && q.ik[(size_t) ps.sidx][(size_t) dl] != nullptr;
            sjobs.push_back({ps.sidx, sid, gf, ng, hc, hi});
            raw += (size_t) ng * ((hc ? ckv_rb() : 0) + (hi ? ik_rb() : 0));
        }
    }
    w.put<uint32_t>((uint32_t) sjobs.size());
    for (const SrcJob& sj : sjobs) {
        w.put<int32_t>(sj.sidx);
        w.put<int32_t>(sj.seq);
        w.put<int64_t>(sj.gf);
        w.put<int32_t>(sj.ng);
        w.put<uint8_t>(sj.hc ? 1 : 0);
        w.put<uint8_t>(sj.hi ? 1 : 0);
    }
    w.put<int32_t>(T);   // hand rows
    w.put<int32_t>(0);   // r0
    w.put<uint8_t>(hmask);
    const uint32_t nt_send = part_front_taps.empty() ? 0u : (uint32_t) part_front_taps.size();
    const int tap_nr = nt_send > 0 ? T : 0;
    w.put<uint32_t>(nt_send);
    w.put<int32_t>(tap_nr);
    for (uint32_t i = 0; i < nt_send; ++i) w.put<int32_t>(part_front_taps[i]);
    w.put<uint32_t>(0u);   // no vl_words for multi-seq decode
    const size_t hand_bytes = (size_t) T * part_hand_row(hmask);
    const size_t tap_bytes = (size_t) nt_send * (size_t) tap_nr * (size_t) g.dim * sizeof(float);
    raw += hand_bytes + tap_bytes;

    if (!part_ensure_out_pin(raw, err)) return false;
    uint8_t* dst = part_out_pin;
    for (const SrcJob& sj : sjobs) {
        if (sj.ng <= 0) continue;
        const SeqState& q = sqs[(size_t) sj.seq];
        if (sj.hc) {
            CK(cudaMemcpyAsync(dst, q.ckv[(size_t) sj.sidx][(size_t) dl] + (size_t) sj.gf * ckv_rb(),
                               (size_t) sj.ng * ckv_rb(), cudaMemcpyDeviceToHost, d.st));
            dst += (size_t) sj.ng * ckv_rb();
        }
        if (sj.hi) {
            CK(cudaMemcpyAsync(dst, q.ik[(size_t) sj.sidx][(size_t) dl] + (size_t) sj.gf * ik_rb(),
                               (size_t) sj.ng * ik_rb(), cudaMemcpyDeviceToHost, d.st));
            dst += (size_t) sj.ng * ik_rb();
        }
    }
    const Xfer hx = hand_xfer(nullptr, d, T, true);
    for (int i = 0; i < hx.n; ++i) {
        if ((hmask & (1u << i)) == 0) continue;
        CK(cudaMemcpyAsync(dst, hx.src[i], hx.bytes[i], cudaMemcpyDeviceToHost, d.st));
        dst += hx.bytes[i];
    }
    CK(cudaStreamSynchronize(d.st));
    if (tap_bytes > 0) {
        for (int j : part_front_taps) {
            const int td = L[(size_t) g.d_targets[(size_t) j]].dev;
            if (td != dl) {
                CK(cudaSetDevice(devs[(size_t) td].id));
                CK(cudaStreamSynchronize(devs[(size_t) td].st));
            }
        }
        CK(cudaSetDevice(d.id));
        part_taps_pack(dst, tap_nr);
    }
    out_raw = raw;
    return true;
}
bool part_step_runs_out(const int* sv, const int* tk, const int* lens, int n, int T, bool spec, std::string& err) {
    part::Writer w;
    size_t raw = 0;
    if (!part_step_runs_build(sv, tk, lens, n, T, spec, w, raw, err)) return false;
    if (!part_send_3(part::kStepMulti, w.b.data(), w.b.size(), part_out_pin, raw)) {
        err = "pool: the link failed";
        return false;
    }
    return part_ack(err, part_timeout_ms);
}
bool part_ack(std::string& err, int timeout_ms) {
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, timeout_ms)) return false;
    if (rep.size() == sizeof(int32_t)) return true;
    err = "pool: unexpected payload in acknowledgement";
    part_lost(err);
    return false;
}
bool part_verify_multi(int i, const std::vector<int>& drafts, float temperature, float top_p, int top_k, float min_p,
                       uint64_t seed, uint64_t counter, int& accepted, int& next, std::string& err) {
    if (i < 0 || i >= (int) mruns.size() || !mruns[(size_t) i].open) {
        err = "pool: invalid verify_multi run index";
        return false;
    }
    MRun& r_run = mruns[(size_t) i];
    part::Writer w;
    w.put<int32_t>(i);
    w.put<uint32_t>((uint32_t) drafts.size());
    for (int d : drafts) w.put<int32_t>(d);
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    if (!part_send(part::kVerifyMulti, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int acc = r.get<int32_t>();
    next = r.get<int32_t>();
    std::vector<LogprobRow> got_lp;
    if (!part::read_logprob_rows(r, got_lp) || r.bad || r.at != r.n || acc < 0 || acc >= r_run.n ||
        next < 0 || next >= g.vocab) {
        err = "pool: a bad verify_multi answer";
        part_lost(err);
        return false;
    }
    if (lp_k >= 0) lp_rows = std::move(got_lp);
    const int keep = acc + 1;
    r_run.open = false;
    seq_park();
    struct SeqUnparkGuard {
        Impl* p;
        ~SeqUnparkGuard() { p->seq_unpark(); }
    } unpark_guard_{this};
    if (!rollback_run(i, keep, err)) {
        part_lost(err);
        return false;
    }
    SeqState& q = sqs[(size_t) r_run.seq];
    q.pos = r_run.p0 + keep;
    q.toks.resize((size_t) q.pos);
    q.ctoks.resize((size_t) q.pos);
    q.slot_held = false;
    accepted = acc;
    ++part_rounds;
    st.drafts_offered += r_run.n - 1;
    st.drafts_accepted += acc;
    for (int k = 0; k < r_run.n - 1 && k <= acc && k < 8; ++k) {
        ++st.draft_reached[k];
        if (k < acc) ++st.draft_kept[k];
    }
    return true;
}
int part_sample_multi(int row, float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter) {
    part::Writer w;
    w.put<int32_t>(row);
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    if (!part_send(part::kSampleMulti, w)) return -1;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return -1;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int tok = r.get<int32_t>();
    std::vector<LogprobRow> got_lp;
    if (!part::read_logprob_rows(r, got_lp) || r.bad || r.at != r.n || tok < 0 || tok >= g.vocab) {
        part_lost("pool: a bad sample_multi answer");
        return -1;
    }
    if (lp_k >= 0) lp_rows = std::move(got_lp);
    return tok;
}
bool part_draft_multi(const int* sv, const int* ys, int n, std::vector<std::vector<int>>& out,
                      std::vector<std::vector<float>>& conf, std::string& err, const Model::DraftSample* sample) {
    if (n < 2 || n > kWin || n > (int) sqs.size()) {
        err = "pool: a bad draft_multi size";
        return false;
    }
    const double t0 = now_ms();
    out.assign((size_t) n, {});
    conf.assign((size_t) n, {});
    part::Writer w;
    w.put<int32_t>(n);
    for (int i = 0; i < n; ++i) {
        w.put<int32_t>(sv[i]);
        w.put<int32_t>(ys[i]);
    }
    part::write_draft_samples(w, sample, n);
    if (!part_send(part::kDraftMulti, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int rn = r.get<int32_t>();
    if (r.bad || rn != n) {
        err = "pool: a bad draft_multi answer";
        part_lost(err);
        return false;
    }
    for (int i = 0; i < n; ++i) {
        const int nd = r.get<int32_t>();
        if (r.bad || nd < 0 || nd > 64) {
            err = "pool: a bad draft_multi entry";
            part_lost(err);
            return false;
        }
        out[(size_t) i].resize((size_t) nd);
        conf[(size_t) i].resize((size_t) nd);
        for (int& tok : out[(size_t) i]) {
            tok = r.get<int32_t>();
            if (tok < 0 || tok >= g.vocab) r.bad = true;
        }
        for (int j = 0; j < nd; ++j) conf[(size_t) i][(size_t) j] = r.get<float>();
    }
    if (r.bad || r.at != r.n) {
        err = "pool: malformed draft_multi answer";
        part_lost(err);
        return false;
    }
    st.draft_ms += now_ms() - t0;
    st.drafts_rounds += n;
    return true;
}
// Front: after run_dev_chunks completed L[0..K) for a ragged prefill batch, send slices + flat_toks + per-slice part_srcs
// + T_total handoff rows + front taps to the part server in a single kFeedRagged frame.
bool part_feed_ragged_send(const std::vector<RaggedSlice>& slices, int T_total, int n_logits_rag, int n_snaps,
                           int tap_total, std::string& err) {
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    Chunk& c = *chunks[(size_t) dl];
    CK(cudaSetDevice(d.id));
    part::Writer w;
    w.put<uint32_t>((uint32_t) slices.size());
    for (const RaggedSlice& sl : slices) {
        w.put<int32_t>(sl.seq);
        w.put<int32_t>(sl.off);
        w.put<int32_t>(sl.n);
        w.put<int64_t>(sl.p0);
        w.put<uint8_t>(sl.want_logits ? 1 : 0);
        w.put<int32_t>(sl.snap_slot);
        w.put<int32_t>(sl.snap_ix);
        w.put<int32_t>(sl.tap_off);
        w.put<int32_t>(sl.tap_nr);
        w.put<int32_t>(sl.logit_row);
    }
    w.put<int32_t>(T_total);
    w.put<int32_t>(n_logits_rag);
    w.put<int32_t>(n_snaps);
    w.put<int32_t>(tap_total);
    w.put_bytes(ragged.flat_toks.data(), (size_t) T_total * 4);

    size_t raw = 0;
    struct SrcJob {
        int sidx, seq;
        int64_t gf;
        int ng;
        bool hc, hi;
    };
    std::vector<SrcJob> sjobs;
    for (const RaggedSlice& sl : slices) {
        const SeqState& q = sqs[(size_t) sl.seq];
        for (const PartSrc& ps : part_srcs) {
            int64_t gf;
            int ng;
            part_src_rows(ps.sidx, sl.p0, sl.n, gf, ng);
            const bool hc = (size_t) ps.sidx < q.ckv.size() && q.ckv[(size_t) ps.sidx][(size_t) dl] != nullptr;
            const bool hi = (size_t) ps.sidx < q.ik.size() && q.ik[(size_t) ps.sidx][(size_t) dl] != nullptr;
            sjobs.push_back({ps.sidx, sl.seq, gf, ng, hc, hi});
            raw += (size_t) ng * ((hc ? ckv_rb() : 0) + (hi ? ik_rb() : 0));
        }
    }
    w.put<uint32_t>((uint32_t) sjobs.size());
    for (const SrcJob& sj : sjobs) {
        w.put<int32_t>(sj.sidx);
        w.put<int32_t>(sj.seq);
        w.put<int64_t>(sj.gf);
        w.put<int32_t>(sj.ng);
        w.put<uint8_t>(sj.hc ? 1 : 0);
        w.put<uint8_t>(sj.hi ? 1 : 0);
    }
    w.put<int32_t>(T_total);
    w.put<int32_t>(0);
    int64_t max_pos = 0;
    for (const RaggedSlice& sl : slices)
        if (sl.n > 0) max_pos = std::max(max_pos, sl.p0 + sl.n - 1);
    const uint8_t hmask = part_hand_mask_for(max_pos);
    w.put<uint8_t>(hmask);
    const uint32_t nt_send = (tap_total > 0 && !part_front_taps.empty()) ? (uint32_t) part_front_taps.size() : 0u;
    const int tap_nr = nt_send > 0 ? tap_total : 0;
    w.put<uint32_t>(nt_send);
    w.put<int32_t>(tap_nr);
    for (uint32_t i = 0; i < nt_send; ++i) w.put<int32_t>(part_front_taps[i]);
    w.put<uint32_t>(0u);   // no vision in ragged prefill
    const size_t hand_bytes = (size_t) T_total * part_hand_row(hmask);
    const size_t tap_bytes = (size_t) nt_send * (size_t) tap_nr * (size_t) g.dim * sizeof(float);
    raw += hand_bytes + tap_bytes;

    if (!part_ensure_out_pin(raw, err)) return false;
    uint8_t* dst = part_out_pin;
    for (const SrcJob& sj : sjobs) {
        if (sj.ng <= 0) continue;
        const SeqState& q = sqs[(size_t) sj.seq];
        if (sj.hc) {
            CK(cudaMemcpyAsync(dst, q.ckv[(size_t) sj.sidx][(size_t) dl] + (size_t) sj.gf * ckv_rb(),
                               (size_t) sj.ng * ckv_rb(), cudaMemcpyDeviceToHost, d.st));
            dst += (size_t) sj.ng * ckv_rb();
        }
        if (sj.hi) {
            CK(cudaMemcpyAsync(dst, q.ik[(size_t) sj.sidx][(size_t) dl] + (size_t) sj.gf * ik_rb(),
                               (size_t) sj.ng * ik_rb(), cudaMemcpyDeviceToHost, d.st));
            dst += (size_t) sj.ng * ik_rb();
        }
    }
    const Xfer hx = chunk_xfer(nullptr, c, T_total, true);
    for (int i = 0; i < hx.n; ++i) {
        if ((hmask & (1u << i)) == 0) continue;
        CK(cudaMemcpyAsync(dst, hx.src[i], hx.bytes[i], cudaMemcpyDeviceToHost, d.st));
        dst += hx.bytes[i];
    }
    CK(cudaStreamSynchronize(d.st));
    if (tap_bytes > 0) part_taps_pack(dst, tap_nr, h_taps_rag);
    if (!part_send_3(part::kFeedRagged, w.b.data(), w.b.size(), part_out_pin, raw)) {
        err = "pool: the link failed";
        return false;
    }
    return part_ack(err, part_timeout_ms * 6);
}

// ---- 2-micro-batch cross-host speculative pipelining (front side, MAYA_POOL_PIPE=1)
bool pool_pipe_ready() const {
    return part_link() && !sqs.empty() && o.seqs > 1 && devs.size() >= 1 && L.size() > 0 && !away(0) &&
           L[0].ring_bak_slot[1] != nullptr;
}
bool pool_pipe_inflight() const { return ppipe.inflight_n > 0; }
bool pool_pipe_submit(int slot, const std::vector<Model::PoolBatchItem>& items, bool spec, std::string& err) {
    slot &= 1;
    if (!pool_pipe_ready() || items.empty()) {
        err = "pool pipe: not ready";
        return false;
    }
    if (ppipe.in_use[slot] || ppipe.inflight_n >= 2) {
        err = "pool pipe: slot busy";
        return false;
    }
    bak_point(slot);
    std::vector<int> sv, lens;
    std::vector<const int*> tkp;
    sv.reserve(items.size());
    lens.reserve(items.size());
    tkp.reserve(items.size());
    for (const auto& it : items) {
        sv.push_back(it.seq);
        lens.push_back((int) it.tokens.size());
        tkp.push_back(it.tokens.data());
    }
    part_defer = true;
    const double t0 = now_ms();
    const bool ok = step_runs(sv.data(), tkp.data(), lens.data(), (int) items.size(), spec, err);
    part_defer = false;
    if (!ok) return false;
    part_local_ms += now_ms() - t0;

    std::vector<part::PoolBatchItemWire> witems;
    witems.reserve(items.size());
    for (const auto& it : items) {
        part::PoolBatchItemWire wi;
        wi.seq = it.seq;
        wi.p0 = seq_pos(it.seq);
        if (!spec && wi.p0 >= (int64_t) it.tokens.size()) wi.p0 -= (int64_t) it.tokens.size();
        wi.tokens.assign(it.tokens.begin(), it.tokens.end());
        wi.temperature = it.temperature;
        wi.top_p = it.top_p;
        wi.min_p = it.min_p;
        wi.top_k = it.top_k;
        wi.seed = it.seed;
        wi.counter = it.counter;
        wi.pen_n = it.pen_n;
        wi.pen_repeat = it.pen_repeat;
        wi.pen_freq = it.pen_freq;
        wi.pen_present = it.pen_present;
        for (const auto& kv : it.bias) wi.bias.push_back({kv.first, kv.second});
        wi.lp_k = it.lp_k;
        wi.lp_force = it.lp_force;
        wi.want_predraft = it.want_predraft ? 1 : 0;
        wi.draft_conf_min = it.draft_conf_min;
        wi.draft_cum_min = it.draft_cum_min;
        wi.draft_max_n = it.draft_max_n;
        wi.draft_min_n = it.draft_min_n;
        witems.push_back(std::move(wi));
    }
    part::Writer w;
    if (!part::write_batch_items(w, witems)) {
        err = "pool pipe: failed to serialize batch items";
        return false;
    }

    // Immediate dispatch over RDMA/TCP so micro-batch B arrives in bailey's reader queue while bailey GPU finishes A.
    if (!part_send_3(part::kStepBatch, w.b.data(), w.b.size(), part_w.b.data(), part_w.b.size(), part_out_pin,
                     part_w_raw)) {
        err = "pool: the link failed";
        return false;
    }
    ppipe.spec[slot] = spec;
    ppipe.items[slot] = items;
    ppipe.submit_ms[slot] = t0;
    ppipe.in_use[slot] = true;
    ppipe.inflight_q[ppipe.inflight_n++] = slot;
    return true;
}
bool pool_pipe_complete(int slot, std::vector<Model::PoolBatchResult>& out, std::string& err) {
    slot &= 1;
    out.clear();
    if (ppipe.inflight_n <= 0 || ppipe.inflight_q[0] != slot) {
        err = "pool pipe: slot not at inflight head";
        return false;
    }
    ppipe.inflight_q[0] = ppipe.inflight_n > 1 ? ppipe.inflight_q[1] : -1;
    ppipe.inflight_q[1] = -1;
    --ppipe.inflight_n;
    ppipe.in_use[slot] = false;
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    std::vector<part::PoolBatchResultWire> wres;
    if (!part::read_batch_results(r, wres) || r.bad || r.at != r.n || wres.size() != ppipe.items[slot].size()) {
        err = "pool pipe: bad kStepBatch reply";
        part_lost(err);
        return false;
    }
    const bool spec = ppipe.spec[slot];
    bak_point(slot);
    if (spec && mruns.size() != wres.size()) {
        err = "pool pipe: mruns size mismatch";
        part_lost(err);
        return false;
    }
    // Validate the whole reply before rolling back any sequence.
    for (size_t i = 0; i < wres.size(); ++i) {
        const auto& wr = wres[i];
        if (wr.next < 0 || wr.next >= g.vocab || wr.accepted < 0 || wr.accepted >= (spec ? mruns[i].n : 1) ||
            std::any_of(wr.predrafts.begin(), wr.predrafts.end(), [&](int t) { return t < 0 || t >= g.vocab; })) {
            err = "pool pipe: invalid sample or accepted count";
            part_lost(err);
            return false;
        }
    }
    out.reserve(wres.size());
    seq_park();
    struct SeqUnparkGuard {
        Impl* p;
        ~SeqUnparkGuard() { p->seq_unpark(); }
    } unpark_guard_{this};
    for (size_t i = 0; i < wres.size(); ++i) {
        const auto& wr = wres[i];
        Model::PoolBatchResult res;
        res.accepted = wr.accepted;
        res.next = wr.next;
        res.lp = wr.lp;
        res.has_predraft = wr.has_predraft != 0;
        res.predrafts.assign(wr.predrafts.begin(), wr.predrafts.end());
        res.preconf = wr.preconf;
        if (spec) {
            MRun& rr = mruns[i];
            const int keep = wr.accepted + 1;
            rr.open = false;
            if (!rollback_run((int) i, keep, err)) {
                part_lost(err);
                return false;
            }
            SeqState& q = sqs[(size_t) rr.seq];
            q.pos = rr.p0 + keep;
            q.toks.resize((size_t) q.pos);
            q.ctoks.resize((size_t) q.pos);
            q.slot_held = false;
            st.drafts_offered += rr.n - 1;
            st.drafts_accepted += wr.accepted;
            for (int k = 0; k < rr.n - 1 && k <= wr.accepted && k < 8; ++k) {
                ++st.draft_reached[k];
                if (k < wr.accepted) ++st.draft_kept[k];
            }
            ++part_rounds;
        }
        out.push_back(std::move(res));
    }
    if (spec) st.verify_ms += now_ms() - ppipe.submit_ms[slot];
    ++part_pipe_batches;
    part_pipe_items += (int64_t) wres.size();
    return true;
}

// ---- slot_save / slot_load over the pool (produces/consumes exact DS4SLOT2 bytes)
uint64_t part_slot_save(std::vector<uint8_t>& out, std::string& err, const std::vector<PicMark>& pics) {
    if (is_drain_broken()) { err = kDrainBroken; return 0; }
    if (state_dirty) { err = kStateDirty; return 0; }
    if (slot_held) { err = "it is already set aside"; return 0; }
    if (pos <= 0 || (int64_t) toks.size() != pos) { err = "there is no valid conversation"; return 0; }
    if (g.dsp2.active) { err = "dspine2 slots are not supported over the pool"; return 0; }
    for (size_t i = 0; i < pics.size(); ++i) {
        const PicMark& k = pics[i];
        if (!slot_mark_ok(k.start, k.len, (uint64_t) pos) || (i > 0 && k.start <= pics[i - 1].start)) {
            err = "a picture's mark is invalid or out of order";
            return 0;
        }
    }
    part::Writer req;
    req.put<int64_t>(pos);
    if (!part_send(part::kSlotSave, req)) { err = "pool: the link failed"; return 0; }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 3)) return 0;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int64_t r_pos = r.get<int64_t>();
    if (r.bad || r_pos != pos) { err = "pool: slot position mismatch"; return 0; }

    // Pre-parse remote layer blobs indexed by layer index
    std::vector<std::pair<const uint8_t*, size_t>> rem_win(L.size(), {nullptr, 0});
    std::vector<std::pair<const uint8_t*, size_t>> rem_c(L.size(), {nullptr, 0});
    for (size_t i = 0; i < L.size(); ++i) {
        if (!part_layer_on_part(L[i])) continue;
        const uint64_t wb = r.get<uint64_t>();
        const uint8_t* wp = r.bytes((size_t) wb);
        const uint64_t cn = r.get<uint64_t>();
        const uint8_t* cp = cn > 0 ? r.bytes((size_t) cn * 8) : nullptr;
        if (r.bad || wb != (uint64_t) g.win * win_rb() || cn != (L[i].c_kv ? (uint64_t) L[i].ratio * g.hd : 0)) {
            err = "pool: remote slot layer mismatch";
            return 0;
        }
        rem_win[i] = {wp, (size_t) wb};
        rem_c[i] = {cp, (size_t) cn * 8};
    }
    std::vector<std::tuple<uint64_t, const uint8_t*, const uint8_t*>> rem_src(srcs.size(), {0, nullptr, nullptr});
    for (size_t s = 0; s < srcs.size(); ++s) {
        if (!away(srcs[s].layer)) continue;
        const uint64_t rows = r.get<uint64_t>();
        if (r.bad || rows != (uint64_t) src_rows(srcs[s])) { err = "pool: remote slot src mismatch"; return 0; }
        const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
        const uint8_t* ckvp = rows > 0 ? r.bytes(cb) : nullptr;
        const uint8_t* ikp = rows > 0 ? r.bytes(ib) : nullptr;
        if (r.bad) { err = "pool: remote slot src truncated"; return 0; }
        rem_src[s] = {rows, ckvp, ikp};
    }
    const uint64_t r_nc = r.get<uint64_t>();
    const std::vector<int> cs = slot_checks();
    if (r.bad || r_nc != (uint64_t) cs.size()) { err = "pool: remote slot check count mismatch"; return 0; }
    struct RemCk {
        uint64_t role, cp;
        std::vector<const uint8_t*> win, comp;
    };
    std::vector<RemCk> rcks(cs.size());
    for (size_t k = 0; k < cs.size(); ++k) {
        rcks[k].role = r.get<uint64_t>();
        rcks[k].cp = r.get<uint64_t>();
        rcks[k].win.assign(L.size(), nullptr);
        rcks[k].comp.assign(L.size(), nullptr);
        for (size_t i = 0; i < L.size(); ++i) {
            if (!part_layer_on_part(L[i])) continue;
            const size_t wb = (size_t) g.win * win_rb(), cb = L[i].c_kv ? (size_t) L[i].ratio * g.hd * 4 : 0;
            rcks[k].win[i] = r.bytes(wb);
            if (cb > 0) rcks[k].comp[i] = r.bytes(2 * cb);
        }
        if (r.bad) { err = "pool: remote slot check truncated"; return 0; }
    }

    const std::string id = slot_identity();
    out.assign(slot_bytes(pics.size()), 0);
    uint8_t* p = out.data();
    size_t off = 0;
    const auto put = [&](const void* s, size_t b) {
        if (b > 0) std::memcpy(p + off, s, b);
        off += b;
    };
    const uint64_t il = id.size(), n = (uint64_t) pos;
    put(&kSlotMagic, 8);
    put(&il, 8);
    put(id.data(), (size_t) il);
    put(&n, 8);
    put(toks.data(), (size_t) n * 4);
    const uint64_t np = pics.size();
    put(&np, 8);
    for (const PicMark& k : pics) { put(&k.start, 8); put(&k.hash, 8); put(&k.len, 8); }
    for (Dev& d : devs) { cudaSetDevice(d.id); cudaStreamSynchronize(d.st); }
    for (size_t i = 0; i < L.size(); ++i) {
        const Layer& l = L[i];
        const uint64_t wb = (uint64_t) g.win * win_rb();
        const uint64_t cn = l.c_kv ? (uint64_t) l.ratio * (uint64_t) g.hd : 0;
        put(&wb, 8);
        if (part_layer_on_part(l)) {
            put(rem_win[i].first, (size_t) wb);
            put(&cn, 8);
            if (cn > 0) put(rem_c[i].first, (size_t) cn * 8);
        } else {
            cudaSetDevice(devs[(size_t) l.dev].id);
            if (cudaMemcpy(p + off, l.win, (size_t) wb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = l.name + "window ring: " + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            off += (size_t) wb;
            put(&cn, 8);
            if (cn > 0) {
                const size_t cb = (size_t) cn * 4;
                if (cudaMemcpy(p + off, l.c_kv, cb, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(p + off + cb, l.c_score, cb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = l.name + "compressor group: " + cudaGetErrorString(cudaGetLastError());
                    return 0;
                }
                off += 2 * cb;
            }
        }
    }
    for (size_t s = 0; s < srcs.size(); ++s) {
        const Src& sr = srcs[s];
        const uint64_t rows = (uint64_t) src_rows(sr);
        put(&rows, 8);
        if (rows == 0) continue;
        const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
        if (away(sr.layer)) {
            put(std::get<1>(rem_src[s]), cb);
            put(std::get<2>(rem_src[s]), ib);
        } else {
            const int di = L[(size_t) sr.layer].dev;
            cudaSetDevice(devs[(size_t) di].id);
            if (cudaMemcpy(p + off, sr.ckv[(size_t) di], cb, cudaMemcpyDeviceToHost) != cudaSuccess ||
                (sr.ik[(size_t) di] != nullptr && cudaMemcpy(p + off + cb, sr.ik[(size_t) di], ib, cudaMemcpyDeviceToHost) != cudaSuccess)) {
                err = "source layer " + std::to_string(sr.layer) + " copy failed";
                return 0;
            }
            off += cb + ib;
        }
    }
    const uint64_t nc = cs.size();
    put(&nc, 8);
    for (size_t ki = 0; ki < cs.size(); ++ki) {
        const Check& c = check_at(cs[ki]);
        const uint64_t role = cs[ki] < 3 ? (uint64_t) cs[ki] : c.shared ? 4 : 3, cp = (uint64_t) c.pos;
        if (rcks[ki].role != role || rcks[ki].cp != cp) { err = "pool: slot check header mismatch"; return 0; }
        put(&role, 8);
        put(&cp, 8);
        for (size_t i = 0; i < L.size(); ++i) {
            const size_t wb = (size_t) g.win * win_rb(), cb = L[i].c_kv ? (size_t) L[i].ratio * g.hd * 4 : 0;
            if (part_layer_on_part(L[i])) {
                put(rcks[ki].win[i], wb);
                if (cb > 0) put(rcks[ki].comp[i], 2 * cb);
            } else {
                put(c.win[i].data(), wb);
                if (cb > 0) {
                    put(c.comp[2 * i].data(), cb);
                    put(c.comp[2 * i + 1].data(), cb);
                }
            }
        }
    }
    if (off + 8 != out.size()) { err = "the state's size does not add up"; return 0; }
    put(&kSlotMagic, 8);
    slot_held = true;
    return (uint64_t) off;
}
bool part_slot_load(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err, std::vector<PicMark>* pics) {
    taps_on_dev = false;
    if (is_drain_broken()) { err = kDrainBroken; return false; }
    if (g.dsp2.active) { err = "dspine2 slots are not supported over the pool"; return false; }
    size_t off = 0;
    bool wrote = false, ok = false;
    struct FailClosed {
        Impl& p;
        const bool& wrote;
        const bool& ok;
        ~FailClosed() { if (!ok && wrote) { p.reset(); if (p.part_link()) p.part_mirror(part::kReset, part::Writer()); } }
    } guard{*this, wrote, ok};
    const auto room = [&](size_t b) { return b <= bytes && off <= bytes - b; };
    uint64_t magic = 0, il = 0, n = 0;
    if (!room(16)) { err = "the slot is cut short"; return false; }
    std::memcpy(&magic, data + off, 8);
    std::memcpy(&il, data + off + 8, 8);
    off += 16;
    if (magic != kSlotMagic || il == 0 || il > (1u << 20) || !room((size_t) il + 8)) {
        err = "not a saved conversation";
        return false;
    }
    std::string id((size_t) il, '\0');
    std::memcpy(id.data(), data + off, (size_t) il);
    off += (size_t) il;
    std::memcpy(&n, data + off, 8);
    off += 8;
    if (id != slot_identity()) { err = "another model's, or another engine version's, conversation"; return false; }
    if (n != (uint64_t) n_pos || n_pos <= 0 || n_pos > o.max_context || !room((size_t) n * 4)) {
        err = "the conversation's position is not this prompt's";
        return false;
    }
    std::vector<int32_t> toks_in((size_t) n);
    std::memcpy(toks_in.data(), data + off, (size_t) n * 4);
    off += (size_t) n * 4;
    for (int32_t t : toks_in)
        if (!slot_token_ok(t, g.vocab)) { err = "a token in the slot is not this model's"; return false; }
    uint64_t np = 0;
    if (!room(8)) { err = "the slot is cut short"; return false; }
    std::memcpy(&np, data + off, 8);
    off += 8;
    if (np > 4096 || !room((size_t) np * 24) || (np > 0 && pics == nullptr)) {
        err = "the slot's pictures are damaged";
        return false;
    }
    std::vector<PicMark> marks((size_t) np);
    for (uint64_t k = 0; k < np; ++k) {
        std::memcpy(&marks[(size_t) k].start, data + off, 8);
        std::memcpy(&marks[(size_t) k].hash, data + off + 8, 8);
        std::memcpy(&marks[(size_t) k].len, data + off + 16, 8);
        off += 24;
        if (!slot_mark_ok(marks[(size_t) k].start, marks[(size_t) k].len, n) ||
            (k > 0 && marks[(size_t) k].start <= marks[(size_t) k - 1].start)) {
            err = "the slot's pictures are damaged";
            return false;
        }
    }
    if (kv_elastic && !ensure_kv_mapped(sqs.empty() ? 0 : sq_bound, n_pos + 16, err)) return false;
    for (Dev& d : devs) { cudaSetDevice(d.id); cudaStreamSynchronize(d.st); }

    part::Writer pw;
    pw.put<int64_t>(n_pos);
    pw.put_bytes(toks_in.data(), (size_t) n * 4);
    pw.put<uint64_t>(np);
    for (const PicMark& m : marks) { pw.put<uint64_t>(m.start); pw.put<uint64_t>(m.hash); pw.put<uint64_t>(m.len); }

    for (size_t i = 0; i < L.size(); ++i) {
        Layer& l = L[i];
        uint64_t wb = 0, cn = 0;
        if (!room(8)) { err = "the slot is cut short"; return false; }
        std::memcpy(&wb, data + off, 8); off += 8;
        if (wb != (uint64_t) g.win * win_rb() || !room((size_t) wb + 8)) { err = l.name + "window ring mismatch"; return false; }
        const uint8_t* wp = data + off; off += (size_t) wb;
        std::memcpy(&cn, data + off, 8); off += 8;
        if (cn != (l.c_kv ? (uint64_t) l.ratio * (uint64_t) g.hd : 0)) { err = l.name + "compressor mismatch"; return false; }
        const size_t cb = (size_t) cn * 4;
        if (cb > 0 && !room(2 * cb)) { err = "the slot is cut short"; return false; }
        const uint8_t* cp = data + off; off += 2 * cb;
        if (part_layer_on_part(l)) {
            pw.put<uint64_t>(wb);
            pw.put_bytes(wp, (size_t) wb);
            pw.put<uint64_t>(cn);
            if (cb > 0) pw.put_bytes(cp, 2 * cb);
        } else {
            wrote = true;
            cudaSetDevice(devs[(size_t) l.dev].id);
            for (int m = 0; m < l.nm; ++m) {
                Layer& lm = member(l, m);
                if (cudaMemcpy(lm.win, wp, (size_t) wb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = l.name + "window ring load failed";
                    return false;
                }
                if (cb > 0 && (cudaMemcpy(lm.c_kv, cp, cb, cudaMemcpyHostToDevice) != cudaSuccess ||
                               cudaMemcpy(lm.c_score, cp + cb, cb, cudaMemcpyHostToDevice) != cudaSuccess)) {
                    err = l.name + "compressor load failed";
                    return false;
                }
            }
        }
    }
    std::vector<const uint8_t*> src_ptrs(srcs.size(), nullptr);
    for (size_t si = 0; si < srcs.size(); ++si) {
        const Src& s = srcs[si];
        uint64_t rows = 0;
        if (!room(8)) { err = "the slot is cut short"; return false; }
        std::memcpy(&rows, data + off, 8); off += 8;
        if (rows != (uint64_t) (n_pos / std::max(1, s.ratio))) { err = "source rows mismatch"; return false; }
        const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
        if (rows > 0 && !room(cb + ib)) { err = "the slot is cut short"; return false; }
        const uint8_t* sp = data + off; off += cb + ib;
        src_ptrs[si] = sp;
        if (away(s.layer)) {
            pw.put<uint64_t>(rows);
            if (rows > 0) pw.put_bytes(sp, cb + ib);
        } else if (rows > 0) {
            wrote = true;
            for (size_t di = 0; di < devs.size(); ++di) {
                if (s.ckv[di] == nullptr && s.ik[di] == nullptr) continue;
                cudaSetDevice(devs[di].id);
                if (s.ckv[di] != nullptr && cudaMemcpy(s.ckv[di], sp, cb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "source ckv load failed"; return false;
                }
                if (s.ik[di] != nullptr && cudaMemcpy(s.ik[di], sp + cb, ib, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "source ik load failed"; return false;
                }
            }
        }
    }
    // Ship front-owned KV sources read by the part's layers so resumed conversations attend to exact KV/index rows.
    pw.put<uint32_t>((uint32_t) part_srcs.size());
    for (const PartSrc& ps : part_srcs) {
        const Src& s = srcs[(size_t) ps.sidx];
        const uint64_t rows = (uint64_t) (n_pos / std::max(1, s.ratio));
        const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
        pw.put<int32_t>(ps.sidx);
        pw.put<uint64_t>(rows);
        if (rows > 0) pw.put_bytes(src_ptrs[(size_t) ps.sidx], cb + ib);
    }
    uint64_t nc = 0;
    if (!room(8)) { err = "the slot is cut short"; return false; }
    std::memcpy(&nc, data + off, 8); off += 8;
    if (nc > 3 + (uint64_t) kMarksMax) { err = "slot checks damaged"; return false; }
    pw.put<uint64_t>(nc);
    Check got[3];
    std::vector<Check> got_mk;
    for (uint64_t k = 0; k < nc; ++k) {
        uint64_t role = 0, cp = 0;
        if (!room(16)) { err = "the slot is cut short"; return false; }
        std::memcpy(&role, data + off, 8);
        std::memcpy(&cp, data + off + 8, 8);
        off += 16;
        if (role > 4 || (role < 3 && got[role].pos >= 0) || cp == 0 || cp > (uint64_t) n_pos) {
            err = "slot checks damaged";
            return false;
        }
        pw.put<uint64_t>(role);
        pw.put<uint64_t>(cp);
        if (role >= 3) { got_mk.emplace_back(); got_mk.back().shared = role == 4; }
        Check& c = role < 3 ? got[role] : got_mk.back();
        c.pos = (int64_t) cp;
        c.win.resize(L.size());
        c.comp.resize(L.size() * 2);
        for (size_t i = 0; i < L.size(); ++i) {
            const size_t wb = (size_t) g.win * win_rb(), cb = L[i].c_kv ? (size_t) L[i].ratio * g.hd * 4 : 0;
            if (!room(wb + 2 * cb)) { err = "the slot is cut short"; return false; }
            if (part_layer_on_part(L[i])) {
                pw.put_bytes(data + off, wb + 2 * cb);
            } else {
                c.win[i].assign(data + off, data + off + wb);
                if (cb > 0) {
                    c.comp[2 * i].resize(cb / 4);
                    c.comp[2 * i + 1].resize(cb / 4);
                    std::memcpy(c.comp[2 * i].data(), data + off + wb, cb);
                    std::memcpy(c.comp[2 * i + 1].data(), data + off + wb + cb, cb);
                }
            }
            off += wb + 2 * cb;
        }
    }
    uint64_t end = 0;
    if (!room(8)) { err = "the slot is cut short"; return false; }
    std::memcpy(&end, data + off, 8); off += 8;
    if (end != kSlotMagic) { err = "the slot does not end where it should"; return false; }

    if (!part_send(part::kSlotLoad, pw)) { err = "pool: the link failed"; return false; }
    if (!part_ack(err, part_timeout_ms * 3)) return false;

    pos = n_pos;
    toks.swap(toks_in);
    ctoks.resize((size_t) pos);
    n_logits = 0;
    logits_all = false;
    chunk_logits.clear();
    state_dirty = false;
    for (size_t i = 0; i < (size_t) pos; ++i)
        ctoks[i] = img_tok >= 0 && toks[i] == img_tok ? -1 : (toks[i] < pk.eg_vocab ? pk.eg_map[(size_t) toks[i]] : 0);
    imgs.clear();
    if (pics != nullptr) *pics = std::move(marks);
    for (int k = 0; k < 3; ++k) ck[k] = std::move(got[k]);
    mk = std::move(got_mk);
    for (Check& x : mk) {
        x.used = ++mark_clock;
        if (freetoken_on) x.prio = x.shared ? (uint8_t) kAnchorShared : 0;
    }
    while ((int) mk.size() > marks_cap()) {
        std::vector<MarkUse> u;
        for (const Check& x : mk) u.push_back({x.pos, x.shared, x.used, x.prio});
        mk.erase(mk.begin() + (freetoken_on ? freetoken_mark_victim(u) : mark_victim(u)));
    }
    slot_held = false;
    ok = true;
    return true;
}

// the conversation's first keep tokens read again through every layer here (after the link failed); logits: the last
// row's, for a sample
bool part_recover(int64_t keep, bool logits, std::string& err) {
    if (front_only || sqs.size() > 1) {
        if (!front_dead) part_lost("cannot replay the split state");
        err = "the other engine is gone; split conversation state needs a fresh engine";
        return false;
    }
    std::vector<int> t(toks.begin(), toks.begin() + std::min<int64_t>(keep, (int64_t) toks.size()));
    if (pc != nullptr) pc->close();
    part_hi = 1 << 30;
    part_pending = false;
    part_failed = false;
    reset();
    if (t.empty()) return true;
    const double t0 = now_ms();
    halted = false;
    fed_n = (int) t.size();
    const int n = (int) t.size();
    bool ok;
    if (chunk > 0 && n >= chunk_min) ok = forward_chunks(t.data(), n, logits ? 1 : 0, err);
    else ok = feed_windows(t.data(), n, logits ? 1 : 0, err);
    std::fprintf(stderr, "ds4 pool: %d tokens read again here in %.0f ms (%s)\n", n, now_ms() - t0,
                 ok ? "ok" : err.c_str());
    return ok;
}
// a front whose part runs on this PC: a block both map, pinned here (the GPU writes the rows into it), opened there
bool part_shm_setup(size_t cap, std::string& why) {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_MIXED_SHM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!on || (part_host != "127.0.0.1" && part_host != "localhost")) return false;
    if (!pshm.create(cap, why)) return false;
    if (cudaHostRegister(pshm.base(), pshm.bytes(), cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        why = "the block could not be pinned";
        pshm.close();
        return false;
    }
    part::Writer w;
    w.put_str(pshm.name());
    w.put<uint64_t>((uint64_t) pshm.cap());
    std::vector<uint8_t> rep;
    std::string e;
    bool ok = part_send(part::kShm, w) && part_reply(rep, e);
    if (ok) {
        part::Reader r(rep);
        (void) r.get<int32_t>();
        ok = r.get<int32_t>() == 1;
        if (!ok) why = "the part could not open it";
    } else
        why = "the link failed";
    pshm.unlink();
    if (!ok) {
        cudaHostUnregister(pshm.base());
        pshm.close();
    }
    return ok;
}
// the front's run of chunks: the header (the plan, the call, the tokens) before the devices start
bool part_chunks_begin(const FeedPlan& fp, bool whole, int k0, int k1, const int* tk, int n, int logits_rows,
                       int snap_slot, int after, const std::vector<std::pair<int64_t, bool>>* inner, int per,
                       std::string& err) {
    part::Writer w;
    w.put<uint8_t>(whole ? 1 : 0);
    w.put<int64_t>(fp.at);
    w.put<int32_t>(fp.n);
    w.put<int32_t>(fp.logits_rows);
    w.put<int32_t>(fp.slot);
    w.put<int32_t>(fp.skip);
    w.put<int32_t>(fp.cut_k);
    w.put<int32_t>(fp.cut_r);
    w.put<uint32_t>((uint32_t) fp.ends.size());
    for (int e : fp.ends) w.put<int32_t>(e);
    w.put<uint32_t>((uint32_t) fp.cone.size());
    for (int c : fp.cone) w.put<int32_t>(c);
    w.put<int32_t>(k0);
    w.put<int32_t>(k1);
    w.put<int32_t>(n);
    w.put<int32_t>(logits_rows);
    w.put<int32_t>(snap_slot);
    w.put<int32_t>(after);
    w.put<int32_t>(inner != nullptr ? (int) inner->size() : -1);
    if (inner != nullptr)
        for (const auto& m : *inner) {
            w.put<int64_t>(m.first);
            w.put<uint8_t>(m.second ? 1 : 0);
        }
    const int rows = std::max(per, chunk);
    size_t need = (size_t) rows * part_hand_row();
    for (const PartSrc& ps : part_srcs) {
        (void) ps;
        need += (size_t) (rows + 2) * (ckv_rb() + ik_rb());
    }
    if (!part_front_taps.empty())
        need += part_front_taps.size() * (size_t) tap_cap * (size_t) g.dim * sizeof(float);
    const int dl = L[(size_t) part_hi - 1].dev;
    cudaSetDevice(devs[(size_t) dl].id);
    if (ptx.cap < need) {
        if (ptx.shm) {
            cudaHostUnregister(pshm.base());
            pshm.close();
        }
        if (ptx.rdma_bulk) {
            ptx_release_bulk();
            ptx.rdma_bulk_tried = false;
        }
        ptx.slot[0] = ptx.slot[1] = nullptr;
        ptx.cap = 0;
        ptx.shm = false;
        std::string why;
        if (part_shm_setup(need, why)) {
            ptx.slot[0] = pshm.slot(0);
            ptx.slot[1] = pshm.slot(1);
            ptx.shm = true;
            std::fprintf(stderr, "ds4 pool: a prompt's rows go to the part through %zu MB of shared pinned memory "
                         "(MAYA_MIXED_SHM=0: through the link)\n", pshm.bytes() >> 20);
        } else {
            if (!why.empty()) std::fprintf(stderr, "ds4 pool: no shared memory with the part (%s) - rows through the link\n", why.c_str());
            if (!part_link()) {
                err = "pool: the link failed";
                return false;
            }
            bool got_bulk = false;
            if (pc->rdma_active() && part_rdma_bulk_on() && !ptx.rdma_bulk_tried) {
                ptx.rdma_bulk_tried = true;
                const size_t slot_bytes = (need + 4095ull) & ~4095ull;
                const size_t seg_bytes = part::kRdmaBulkDefaultSegBytes;
                const uint64_t avail_ml = pc->rdma_avail_memlock_bytes();
                const uint64_t need_ml = 2ull * (uint64_t) slot_bytes + (256ull << 20);
                std::string bwhy;
                void* s0 = nullptr;
                void* s1 = nullptr;
                bool reg0 = false, reg1 = false;
                auto fail_bulk = [&](const std::string& reason) {
                    pc->clear_rdma_bulk_slots();
                    if (reg0) (void) cudaHostUnregister(s0);
                    if (reg1) (void) cudaHostUnregister(s1);
                    std::free(s0);
                    std::free(s1);
                    std::fprintf(stderr, "ds4 pool: RDMA bulk zero-copy skipped (%s) - using RDMA ring\n",
                                 reason.c_str());
                };
                if (avail_ml < need_ml) {
                    bwhy = "avail_memlock=" + std::to_string(avail_ml >> 20) + " MiB < need " +
                           std::to_string(need_ml >> 20) + " MiB";
                    fail_bulk(bwhy);
                } else if (::posix_memalign(&s0, 4096, slot_bytes) != 0 ||
                           ::posix_memalign(&s1, 4096, slot_bytes) != 0) {
                    fail_bulk("posix_memalign failed");
                } else {
                    std::memset(s0, 0, 4096);
                    std::memset(s1, 0, 4096);
                    if (cudaHostRegister(s0, slot_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                        fail_bulk("cudaHostRegister slot0 failed");
                    } else {
                        reg0 = true;
                        if (cudaHostRegister(s1, slot_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                            fail_bulk("cudaHostRegister slot1 failed");
                        } else {
                            reg1 = true;
                            if (!pc->register_rdma_bulk_slots(s0, s1, slot_bytes, seg_bytes, false, nullptr, bwhy)) {
                                fail_bulk(bwhy);
                            } else {
                                part::RdmaBulkSetupWire sw{1, (uint64_t) slot_bytes, (uint32_t) seg_bytes, 2};
                                part::Writer bw;
                                std::vector<uint8_t> brep;
                                if (!part::write_rdma_bulk_setup(bw, sw) || !part_send(part::kRdmaBulkSetup, bw) ||
                                    !part_reply(brep, bwhy)) {
                                    fail_bulk(bwhy.empty() ? "kRdmaBulkSetup RPC failed" : bwhy);
                                } else {
                                    part::Reader br(brep);
                                    (void) br.get<int32_t>();
                                    const int32_t ok_flag = br.get<int32_t>();
                                    if (br.bad || ok_flag != 1) {
                                        const std::string pwhy = br.str();
                                        fail_bulk(pwhy.empty() ? "part declined bulk RDMA" : pwhy);
                                    } else {
                                        part::RdmaBulkReplyWire rw{};
                                        if (!part::read_rdma_bulk_reply(br, rw) || br.at != br.n ||
                                            !pc->connect_rdma_bulk_remote(rw, bwhy)) {
                                            fail_bulk(bwhy.empty() ? "bad bulk reply" : bwhy);
                                        } else {
                                            ptx.slot[0] = (uint8_t*) s0;
                                            ptx.slot[1] = (uint8_t*) s1;
                                            ptx.cap = slot_bytes;
                                            ptx.rdma_bulk = true;
                                            ptx.bulk_gen[0] = ptx.bulk_gen[1] = 0;
                                            ptx.dev_id = devs[(size_t) dl].id;
                                            got_bulk = true;
                                            std::fprintf(stderr,
                                                         "ds4 pool: RDMA zero-copy bulk kChunk active (2x%zu MB, seg=%zu MB, %u MRs/slot)\n",
                                                         slot_bytes >> 20, seg_bytes >> 20, rw.n_segs);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!got_bulk) {
                if (!halloc(ptx.slot[0], need, err) || !halloc(ptx.slot[1], need, err)) return false;
                ptx.cap = need;
            }
        }
        if (!ptx.rdma_bulk) ptx.cap = need;
    }
    w.put<int64_t>(pos);
    w.put_bytes(tk, (size_t) n * 4);
    if (!part_send(part::kChunks, w)) {
        err = "pool: the link failed";
        return false;
    }
    for (auto& e : ptx.ev)
        if (e == nullptr) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    ptx.busy[0].store(0);
    ptx.busy[1].store(0);
    ptx.bad.store(false);
    ptx.done = false;
    ptx.err.clear();
    ptx.q.clear();
    ptx.hdr.clear();
    ptx.hdr.reserve(fp.ends.size() + 1);
    ptx.send_ms = 0;
    ptx.dev_id = devs[(size_t) dl].id;
    ptx.th = std::thread([this] { part_tx_loop(); });
    return true;
}
void part_tx_loop() {
    cudaSetDevice(ptx.dev_id);
    for (;;) {
        PartTxJob j;
        {
            std::unique_lock<std::mutex> lk(ptx.mu);
            ptx.cv.wait(lk, [this] { return !ptx.q.empty() || ptx.done; });
            if (ptx.q.empty()) return;
            j = ptx.q.front();
            ptx.q.pop_front();
        }
        const int sl = j.slot;
        if (!ptx.bad.load()) {
            const auto ev_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(part_timeout_ms * 6);
            cudaError_t ev_err = cudaErrorNotReady;
            for (;;) {
                ev_err = cudaEventQuery(ptx.ev[sl]);
                if (ev_err != cudaErrorNotReady) break;
                if (any_run_abort_signal() || std::chrono::steady_clock::now() >= ev_deadline) break;
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            if (ev_err != cudaSuccess) {
                if (ev_err != cudaErrorNotReady) (void) cudaGetLastError();
                ptx.err = "pool: a chunk's rows could not be read back";
                ptx.bad.store(true);
            } else {
                if (j.tap_nr > 0 && !part_front_taps.empty()) {
                    for (int tj : part_front_taps) {
                        const int td = L[(size_t) g.d_targets[(size_t) tj]].dev;
                        if (devs[(size_t) td].id != ptx.dev_id) {
                            (void) cudaSetDevice(devs[(size_t) td].id);
                            (void) cudaStreamSynchronize(devs[(size_t) td].st);
                        }
                    }
                    (void) cudaSetDevice(ptx.dev_id);
                    part_taps_pack(ptx.slot[sl] + j.tap_off, j.tap_nr);
                }
                std::vector<uint8_t> h;
                {
                    std::lock_guard<std::mutex> lk(ptx.mu);
                    h = ptx.hdr[j.hdr_idx];
                }
                const double t0 = now_ms();
                if (ptx.shm) {
                    pshm.set_full(sl, true);
                    part::Writer w;
                    w.put<int32_t>(sl);
                    w.put<uint64_t>((uint64_t) j.raw_bytes);
                    if (!pc->send_frame(part::kChunkShm, w.b.data(), w.b.size(), h.data(), h.size())) {
                        ptx.err = "pool: sending a chunk: " + pc->last_error();
                        ptx.bad.store(true);
                    }
                    const double t_end = t0 + (double) part_timeout_ms * 6;
                    while (!ptx.bad.load() && pshm.full(sl)) {
                        if (now_ms() > t_end || !pc->ok()) {
                            ptx.err = "pool: the part did not take a chunk's rows";
                            ptx.bad.store(true);
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                } else if (ptx.rdma_bulk) {
                    if (!pc->send_bulk_chunk(part::kChunkBulk, sl, j.raw_bytes, j.bulk_gen, h.data(), h.size())) {
                        ptx.err = "pool: sending bulk chunk: " + pc->last_error();
                        ptx.bad.store(true);
                    }
                } else if (!pc->send_frame(part::kChunk, h.data(), h.size(), ptx.slot[sl], j.raw_bytes)) {
                    ptx.err = "pool: sending a chunk: " + pc->last_error();
                    ptx.bad.store(true);
                }
                ptx.send_ms += now_ms() - t0;
                part_tx_bytes += (int64_t) (h.size() + (ptx.shm ? 0 : j.raw_bytes));
            }
        }
        ptx.busy[sl].store(0, std::memory_order_release);
    }
}
// run_dev_chunks on a front, after chunk k's layers here: its rows into slot k % 2 and on to the sender
bool part_chunk_out(Dev& d, int di, Chunk& c, const Run& run, int k, bool last_k, cudaStream_t s, std::string& err) {
    const int sl = k % 2;
    while (ptx.busy[sl].load(std::memory_order_acquire) != 0) {
        if (ptx.bad.load()) break;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (ptx.bad.load()) {
        err = ptx.err;
        return false;
    }
    const int64_t p0 = run.p0[(size_t) k];
    const int T = run.T[(size_t) k];
    const bool hand = run.runs(k, part_hi);
    const int r0 = hand ? std::max(0, std::min(run.r0(k, part_hi), T - 1)) : 0;
    const int tap_nr = (last_k && !part_front_taps.empty()) ? std::min(T, tap_cap) : 0;
    const size_t tap_bytes = (size_t) tap_nr * part_front_taps.size() * (size_t) g.dim * sizeof(float);
    std::vector<uint32_t> vl_words;
    if (!imgs.empty()) {
        std::vector<uint8_t> is_vl((size_t) T, 0);
        for (int t = 0; t < T; ++t) is_vl[(size_t) t] = in_image(p0 + t) ? 1 : 0;
        part::pack_vl_words(is_vl.data(), T, vl_words);
    }
    const uint8_t hmask = hand ? part_hand_mask_for(p0 + T - 1) : 0u;
    std::vector<uint8_t> h;
    size_t raw = 0;
    {
        part::Writer w;
        w.put<int32_t>(k);
        raw = part_rows_hdr(w, p0, T, hand, di, r0, tap_nr, vl_words.empty() ? nullptr : &vl_words, hmask);
        if (raw > ptx.cap) {
            err = "pool: a chunk larger than its slot";
            return false;
        }
        h = std::move(w.b);
    }
    const Xfer x = chunk_xfer(nullptr, c, T, true);
    if (!part_rows_d2h(ptx.slot[sl], p0, T, hand ? &x : nullptr, di, s, err, r0, hmask)) return false;
    CK(cudaEventRecord(ptx.ev[sl], s));
    ptx.busy[sl].store(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(ptx.mu);
        ptx.hdr.push_back(std::move(h));
        const uint64_t bgen = ptx.rdma_bulk ? ptx.bulk_gen[sl]++ : 0ull;
        ptx.q.push_back({k, sl, ptx.hdr.size() - 1, raw, raw - tap_bytes, tap_nr, bgen});
    }
    ptx.cv.notify_one();
    (void) d;
    return true;
}
bool part_chunks_flush(std::string& err) {
    {
        std::lock_guard<std::mutex> lk(ptx.mu);
        ptx.done = true;
    }
    ptx.cv.notify_one();
    if (ptx.th.joinable()) {
        ptx.th.join();
        part_net_ms += ptx.send_ms;
    }
    if (ptx.bad.load()) {
        err = ptx.err;
        part_lost(err);
        return false;
    }
    return true;
}
bool part_chunks_end(int took, bool ok_here, std::string& err) {
    if (!part_chunks_flush(err)) return false;
    part::Writer w;
    w.put<int32_t>(-1);
    w.put<int32_t>(ok_here ? took : -1);
    w.put<int32_t>(ok_here ? 1 : 0);
    if (!part_send(part::kChunk, w)) {
        part_failed = true;
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int32_t their = r.get<int32_t>();
    if (!part::validate_pool_chunk_reply(ok_here, their, r.bad, err, r.at != r.n)) {
        part_lost(err);
        return false;
    }
    return true;
}

// ---- the part server
bool part_chunk_in(int k, std::string& err) {
    std::unique_lock<std::mutex> lk(prx_mu);
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(part_timeout_ms * 6);
    const double tw = now_ms();
    while (prx_chunks.empty()) {
        if (prx_cv.wait_until(lk, t_end) == std::cv_status::timeout) {
            err = "pool: no chunk from the front in time";
            return false;
        }
    }
    prx_wait_ms += now_ms() - tw;
    if (prx_chunks.front()->k == -1) {
        std::fprintf(stderr, "ds4 pool: the front's run ended before its chunk %d\n", k);
        err = kHalted;
        return false;
    }
    if (prx_chunks.front()->k == -2) {
        err = "pool: the link closed";
        return false;
    }
    if (prx_chunks.front()->k == -3) {
        err = "pool: malformed chunk or end frame from the front";
        return false;
    }
    std::unique_ptr<PartRows> f = std::move(prx_chunks.front());
    prx_chunks.pop_front();
    if (f->k != k) {
        err = "pool: chunk " + std::to_string(f->k) + " where " + std::to_string(k) + " was due";
        return false;
    }
    prx_recycle(prx_hold[k % 2]);
    prx_hold[k % 2] = std::move(f);
    prx_cv.notify_all();
    return true;
}
void part_reader_loop() {
    auto recycle_buf = [&](std::vector<uint8_t>& buf) {
        if (buf.capacity() > (1u << 20) && prx_pool.size() < 4) prx_pool.push_back(std::move(buf));
    };
    for (;;) {
        uint32_t op = 0;
        std::vector<uint8_t> b;
        {
            std::lock_guard<std::mutex> lk(prx_mu);
            if (prx_run && !prx_pool.empty()) {
                b = std::move(prx_pool.back());
                prx_pool.pop_back();
            }
        }
        pc->set_timeout(0);
        const bool ok = pc->recv_frame(op, b);
        if (ok && op == part::kRdmaInit) {
            std::string rmsg;
            bool upgraded = false;
            if (!pc->handle_rdma_init_part(b, rmsg, upgraded)) {
                std::fprintf(stderr, "ds4 pool: RDMA upgrade failed (%s)\n", rmsg.c_str());
                std::lock_guard<std::mutex> lk(prx_mu);
                auto f = std::make_unique<PartRows>();
                f->k = -2;
                prx_chunks.push_back(std::move(f));
                prx_ops.push_back({part::kBye, {}});
                prx_run = false;
                prx_cv.notify_all();
                return;
            }
            if (upgraded)
                std::fprintf(stderr, "ds4 pool: RDMA RoCEv2 active (%s)\n", rmsg.c_str());
            else if (!rmsg.empty())
                std::fprintf(stderr, "ds4 pool: RDMA declined (%s) - staying on TCP\n", rmsg.c_str());
            std::fflush(stderr);
            {
                std::lock_guard<std::mutex> lk(prx_mu);
                recycle_buf(b);
            }
            continue;
        }
        if (ok && op == part::kChunkShm) {
            part::Reader r(b);
            const int sl = r.get<int32_t>();
            const uint64_t nraw = r.get<uint64_t>();
            auto f = std::make_unique<PartRows>();
            std::unique_lock<std::mutex> lk(prx_mu);
            prx_cv.wait(lk, [this] { return prx_chunks.size() < 2 || !prx_run; });
            if (r.bad || !pshm.ok() || sl < 0 || sl > 1 || nraw > pshm.cap()) f->k = -3;
            else {
                if (!prx_pool.empty()) {
                    f->buf = std::move(prx_pool.back());
                    prx_pool.pop_back();
                }
                lk.unlock();
                const double t0 = now_ms();
                const size_t nh = b.size() - r.at;
                f->buf.resize(nh + (size_t) nraw);
                std::memcpy(f->buf.data(), b.data() + r.at, nh);
                std::memcpy(f->buf.data() + nh, pshm.slot(sl), (size_t) nraw);
                pshm.set_full(sl, false);
                prx_copy_ms += now_ms() - t0;
                part::Reader q(f->buf);
                f->k = q.get<int32_t>();
                if (f->k < 0 || !part_rows_parse(q, *f)) f->k = -3;
                lk.lock();
            }
            prx_chunks.push_back(std::move(f));
            recycle_buf(b);
            prx_cv.notify_all();
            continue;
        }
        std::lock_guard<std::mutex> lk(prx_mu);
        if (!ok) {
            auto f = std::make_unique<PartRows>();
            f->k = -2;
            prx_chunks.push_back(std::move(f));
            prx_ops.push_back({part::kBye, {}});
            prx_run = false;
            prx_cv.notify_all();
            return;
        }
        if (op == part::kChunkBulk) {
            auto f = std::make_unique<PartRows>();
            part::Reader r(b);
            part::RdmaBulkChunkMeta meta{};
            if (!part::read_rdma_bulk_chunk_meta(r, meta) || prx_bulk.slot[meta.slot] == nullptr ||
                meta.raw_bytes > prx_bulk.cap) {
                f->k = -3;
                recycle_buf(b);
            } else {
                const size_t hdr_off = r.at;
                f->buf = std::move(b);
                part::Reader hr(f->buf.data() + hdr_off, f->buf.size() - hdr_off);
                f->k = hr.get<int32_t>();
                if (hr.bad || f->k < 0 ||
                    !part_rows_parse(hr, *f, prx_bulk.slot[meta.slot], (size_t) meta.raw_bytes)) {
                    f->k = -3;
                } else {
                    f->bulk_slot = meta.slot;
                    f->bulk_gen = meta.gen;
                }
            }
            prx_chunks.push_back(std::move(f));
        } else if (op == part::kChunk) {
            auto f = std::make_unique<PartRows>();
            if (b.size() <= (1u << 20) && b.capacity() > (1u << 20)) {
                f->buf.assign(b.begin(), b.end());
                recycle_buf(b);
            } else {
                f->buf = std::move(b);
            }
            part::Reader r(f->buf);
            f->k = r.get<int32_t>();
            if (r.bad) {
                f->k = -3;
            } else if (f->k >= 0) {
                if (!part_rows_parse(r, *f)) f->k = -3;
            } else if (f->k == -1) {
                if (!part::parse_chunk_end_frame(r, f->T, f->front_ok)) f->k = -3;
            } else {
                f->k = -3;
            }
            prx_chunks.push_back(std::move(f));
        } else {
            if (op == part::kChunks) prx_run = true;
            if (b.size() <= (1u << 20) && b.capacity() > (1u << 20)) {
                std::vector<uint8_t> small(b.begin(), b.end());
                recycle_buf(b);
                prx_ops.push_back({op, std::move(small)});
            } else {
                prx_ops.push_back({op, std::move(b)});
            }
        }
        prx_cv.notify_all();
    }
}
bool part_reply_send(int32_t st, const std::string& msg, const part::Writer* w = nullptr) {
    part::Writer h;
    h.put<int32_t>(st);
    if (st != 0) h.put_str(msg);
    else {
        h.put<double>(part_busy_ms);
        part_busy_ms = 0;
        if (w != nullptr) h.put_bytes(w->b.data(), w->b.size());
    }
    return pc->send_frame(part::kReply, h.b.data(), h.b.size());
}
bool part_serve(int port, std::string& err) {
    pc = std::make_unique<part::Conn>();
    if (!pc->listen(port, err)) return false;
    std::fprintf(stderr, "ds4 pool: part server on port %d, layers %d-%d, the head%s\n", port, part_lo, g.nl - 1,
                 g.n_mtp > 0 ? " and the drafter" : "");
    std::fflush(stderr);
    for (;;) {
        if (!pc->accept(err)) return false;
        std::fprintf(stderr, "ds4 pool: front %s connected\n", pc->peer().c_str());
        if (!sqs.empty()) {
            for (int s = 0; s < (int) sqs.size(); ++s) {
                seq_bind(s);
                reset();
            }
            seq_bind(0);
        } else {
            reset();
        }
        part_dargs = DraftArgs();
        prx_chunks.clear();
        prx_ops.clear();
        std::thread rd([this] { part_reader_loop(); });
        const Stats s0 = st;
        const double tb0 = part_busy_total;
        pp_on = std::getenv("DS4_POOL_PROF") != nullptr;
        for (int i = 0; i < 16; ++i) pp_ms[i] = 0, pp_n[i] = 0;
        pp_t = now_ms();
        std::string why = part_session();
        if (pp_on) {
            static const char* nm[16] = {"idle", "win fwd", "verify fwd", "verify pick", "rollback", "seed",
                                         "draft blocks", "draft head", "draft picks", "reply", "sample", "draft rest",
                                         "fwd layers", "prompt runs", "", ""};
            for (int i = 0; i < 16; ++i)
                if (pp_n[i] > 0)
                    std::fprintf(stderr, "ds4 pool prof: %-12s n=%6lld %9.1f ms %7.3f ms each\n", nm[i],
                                 (long long) pp_n[i], pp_ms[i], pp_ms[i] / (double) pp_n[i]);
        }
        std::fprintf(stderr, "ds4 pool: the session: busy %.0f ms; layers %.0f ms (head wait %.0f), %lld tokens; drafting "
                     "%.0f ms in %lld drafts; verify windows %.0f ms\n", part_busy_total - tb0, st.layer_ms - s0.layer_ms,
                     st.head_ms - s0.head_ms, (long long) (st.tokens - s0.tokens), st.draft_ms - s0.draft_ms,
                     (long long) (st.drafts_rounds - s0.drafts_rounds), st.verify_ms - s0.verify_ms);
        pc->close();
        if (rd.joinable()) rd.join();
        prx_chunks.clear();
        prx_ops.clear();
        prx_hold[0].reset();
        prx_hold[1].reset();
        prx_release_bulk();
        prx_pool.clear();
        std::fprintf(stderr, "ds4 pool: front gone (%s)\n", why.c_str());
        std::fflush(stderr);
    }
}
std::string part_session() {
    std::string fail;
    std::vector<std::pair<int, float>> session_bias;
    bool hello_ok = false;
    for (;;) {
        std::pair<uint32_t, std::vector<uint8_t>> m;
        {
            std::unique_lock<std::mutex> lk(prx_mu);
            prx_cv.wait(lk, [this] { return !prx_ops.empty(); });
            m = std::move(prx_ops.front());
            prx_ops.pop_front();
        }
        const uint32_t op = m.first;
        if (op == part::kBye) return "the link closed";
        if (hello_ok == (op == part::kHello)) return "expected exactly one initial pool hello";
        pp_mark(0);
        const double t_op = now_ms();
        part::Reader r(m.second);
        std::string err;
        part::Writer w;
        bool reply = false, ok = true;
        bool chunks_rollback_armed = false;
        int64_t chunks_pos_before = pos;
        auto invalidate_chunks_state = [&](int64_t p_before) {
            if (pos > p_before) pos = p_before;
            if (toks.size() > (size_t) p_before) toks.resize((size_t) p_before);
            if (ctoks.size() > (size_t) p_before) ctoks.resize((size_t) p_before);
            for (Check& o2 : ck)
                if (o2.pos > p_before) o2.pos = -1;
            mk.erase(std::remove_if(mk.begin(), mk.end(), [p_before](const Check& x) { return x.pos > p_before; }),
                     mk.end());
            n_logits = 0;
            logits_all = false;
            chunk_logits.clear();
            fed_n = 0;
            slot_held = false;
            state_dirty = true;
        };
        switch (op) {
        case part::kHello: {
            reply = true;
            const uint32_t ver = r.get<uint32_t>();
            const int nl = r.get<int32_t>(), dim = r.get<int32_t>(), vocab = r.get<int32_t>();
            const int64_t ctx = r.get<int64_t>();
            const int ch = r.get<int32_t>();
            const int mtp = r.get<int32_t>();
            const int seqs_front = r.get<int32_t>();
            const int block = r.get<int32_t>();
            const uint8_t dice = r.get<uint8_t>();
            const float alpha = r.get<float>(), sigma = r.get<float>();
            const int conf_mode = r.get<int32_t>();
            if (!part::validate_hello(ver, seqs_front, std::max(1, o.seqs), err)) ok = false;
            else if (r.bad || r.at != r.n) ok = false, err = "a malformed hello";
            else if (mtp != g.n_mtp || (mtp && block != g.d_block)) ok = false, err = "another drafter";
            else if (dice != (uint8_t) dice_cfg.enabled || (dice && (alpha != dice_cfg.alpha ||
                     sigma != dice_cfg.sigma || conf_mode != dice_cfg.conf_mode)))
                ok = false, err = "different DICE settings";
            else if (nl != g.nl || dim != g.dim || vocab != g.vocab) ok = false, err = "another model";
            else if (ctx > o.max_context) ok = false, err = "the front's context " + std::to_string(ctx) + " > " +
                                                         std::to_string(o.max_context);
            else if (ch > chunk) ok = false, err = "the front's prompt chunk " + std::to_string(ch) + " > " +
                                                      std::to_string(chunk);
            if (ok) {
                part_src_list(part_lo);
                char b[128];
                std::snprintf(b, sizeof b, "layers %d-%d, chunk %d, seqs %d", part_lo, g.nl - 1, chunk, std::max(1, o.seqs));
                part::Writer h;
                h.put<int32_t>(0);
                h.put_str(b);
                h.put<int32_t>(part_lo);
                if (!pc->send_frame(part::kReply, h.b.data(), h.b.size())) return "the link closed during hello";
                hello_ok = true;
                reply = false;
            }
            break;
        }
        case part::kWin: {
            const int64_t p0 = r.get<int64_t>();
            const int T = r.get<int32_t>(), lr = r.get<int32_t>(), sr = r.get<int32_t>();
            const uint32_t vl_win = r.get<uint32_t>();
            const uint8_t* tk = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tk == nullptr || !part_rows_parse(r, pr)) ok = false, err = "a bad window";
            else if (p0 != pos) ok = false, err = "a window at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                std::vector<int> t((size_t) T);
                std::memcpy(t.data(), tk, (size_t) T * 4);
                part_cur = &pr;
                part_cur_vl_win = vl_win;
                graphs_step = (lr > 0 && T <= kWin);
                ok = forward(t.data(), T, lr, err, sr);
                graphs_step = false;
                part_cur_vl_win = 0;
                part_cur = nullptr;
                pp_mark(1);
            }
            break;
        }
        case part::kVerify: {
            reply = true;
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            const int64_t p0 = r.get<int64_t>();
            const int T = r.get<int32_t>();
            (void) r.get<int32_t>();
            (void) r.get<int32_t>();
            const uint32_t vl_win = r.get<uint32_t>();
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tq == nullptr || T < 1 || !part_rows_parse(r, pr)) ok = false, err = "a bad verify";
            else if (p0 != pos) ok = false, err = "a verify at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                std::vector<int> ids((size_t) T);
                std::memcpy(ids.data(), tq, (size_t) T * 4);
                std::vector<int> d(ids.begin() + 1, ids.end());
                int acc = 0, next = 0;
                part_cur = &pr;
                part_cur_vl_win = vl_win;
                ok = verify(ids[0], d, t, tp, tk, mp, seed, counter, acc, next, err);
                part_cur_vl_win = 0;
                part_cur = nullptr;
                if (ok) {
                    w.put<int32_t>(acc);
                    w.put<int32_t>(next);
                    part_predraft(next, counter + (uint64_t) acc + 1, w, err);
                    part::write_logprob_rows(w, lp_k >= 0 ? lp_rows : std::vector<LogprobRow>{});
                }
            }
            break;
        }
        case part::kSample: {
            reply = true;
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            if (fail.empty()) {
                const int x = sample(t, tp, tk, mp, seed, counter);
                pp_mark(10);
                if (x < 0) ok = false, err = "the sample failed";
                w.put<int32_t>(x);
                part_predraft(x, counter + 1, w, err);
                part::write_logprob_rows(w, lp_k >= 0 ? lp_rows : std::vector<LogprobRow>{});
            }
            break;
        }
        case part::kDraft: {
            reply = true;
            const int y = r.get<int32_t>();
            DraftArgs a;
            a.set = true;
            a.t = r.get<float>();
            a.tp = r.get<float>();
            a.tk = r.get<int32_t>();
            a.mp = r.get<float>();
            a.seed = r.get<uint64_t>();
            a.counter = r.get<uint64_t>();
            a.max_n = r.get<int32_t>();
            a.conf_min = r.get<float>();
            a.cum_min = r.get<float>();
            a.min_n = r.get<int32_t>();
            part_dargs = a;
            if (fail.empty()) {
                std::vector<int> d;
                std::vector<float> c;
                ok = draft(y, d, c, err, a.t, a.tp, a.tk, a.mp, a.seed, a.counter, a.max_n, a.conf_min, a.cum_min,
                           a.min_n);
                if (ok) {
                    w.put<int32_t>((int32_t) d.size());
                    w.put<uint8_t>(drafts_q ? 1 : 0);
                    for (int x : d) w.put<int32_t>(x);
                    for (float x : c) w.put<float>(x);
                }
            }
            break;
        }
        case part::kBind: {
            const int s = r.get<int32_t>();
            if (!r.bad && !sqs.empty() && s >= 0 && s < (int) sqs.size()) seq_bind(s);
            break;
        }
        case part::kCopyPrefix: {
            reply = true;
            const int src_seq = r.get<int32_t>();
            const int64_t limit = r.get<int64_t>();
            if (r.bad || r.at != r.n) ok = false, err = "a bad copy_prefix";
            else if (fail.empty()) {
                const int64_t np = seq_copy_prefix(src_seq, limit, err);
                if (np <= 0) ok = false;
                else w.put<int64_t>(np);
            }
            break;
        }
        case part::kStepMulti: {
            reply = true;
            const int n = r.get<int32_t>();
            const bool spec = r.get<uint8_t>() != 0;
            const int T = r.get<int32_t>();
            if (r.bad || n < 1 || n > (int) sqs.size() || T < n || T > kWin) {
                ok = false;
                err = "bad step_multi dimensions";
                break;
            }
            std::vector<int> sv((size_t) n), lens((size_t) n);
            std::vector<int64_t> p0s((size_t) n);
            for (int i = 0; i < n && !r.bad; ++i) {
                sv[(size_t) i] = r.get<int32_t>();
                lens[(size_t) i] = r.get<int32_t>();
                p0s[(size_t) i] = r.get<int64_t>();
            }
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tq == nullptr || !part_rows_parse(r, pr) || r.at != r.n || pr.T != T || pr.r0 != 0)
                ok = false, err = "a bad step_multi";
            int rows = 0;
            for (int i = 0; ok && i < n; ++i) {
                if (sv[i] < 0 || sv[i] >= (int) sqs.size() || seq_pos(sv[i]) != p0s[i] ||
                    lens[i] < 1 || lens[i] > T - rows || (!spec && lens[i] != 1)) {
                    ok = false;
                    err = "step_multi sequence, position or length mismatch";
                    break;
                }
                rows += lens[i];
            }
            if (ok && rows != T) ok = false, err = "step_multi row count mismatch";
            if (ok && fail.empty()) {
                std::vector<int> tk((size_t) T);
                std::memcpy(tk.data(), tq, (size_t) T * 4);
                std::vector<const int*> tkp((size_t) n);
                int off = 0;
                for (int i = 0; i < n; ++i) { tkp[(size_t) i] = tk.data() + off; off += lens[(size_t) i]; }
                part_cur = &pr;
                ok = step_runs(sv.data(), tkp.data(), lens.data(), n, spec, err);
                part_cur = nullptr;
            }
            break;
        }
        case part::kVerifyMulti: {
            reply = true;
            const int idx = r.get<int32_t>();
            const uint32_t nd = r.get<uint32_t>();
            std::vector<int> drafts((size_t) std::min<uint32_t>(nd, 64u));
            for (uint32_t j = 0; j < drafts.size() && !r.bad; ++j) drafts[j] = r.get<int32_t>();
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            if (r.bad || nd > 64u) ok = false, err = "a bad verify_multi";
            else if (fail.empty()) {
                int acc = 0, next = 0;
                ok = verify_multi(idx, drafts, t, tp, tk, mp, seed, counter, acc, next, err);
                if (ok) {
                    w.put<int32_t>(acc);
                    w.put<int32_t>(next);
                    part::write_logprob_rows(w, lp_k >= 0 ? lp_rows : std::vector<LogprobRow>{});
                }
            }
            break;
        }
        case part::kSampleMulti: {
            reply = true;
            const int row = r.get<int32_t>();
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            if (r.bad) ok = false, err = "a bad sample_multi";
            else if (fail.empty()) {
                const int tok = sample_multi(row, t, tp, tk, mp, seed, counter);
                if (tok < 0) ok = false, err = "sample_multi failed";
                w.put<int32_t>(tok);
                part::write_logprob_rows(w, lp_k >= 0 ? lp_rows : std::vector<LogprobRow>{});
            }
            break;
        }
        case part::kDraftMulti: {
            reply = true;
            const int n = r.get<int32_t>();
            if (r.bad || n < 2 || n > kWin || n > (int) sqs.size()) {
                ok = false;
                err = "a bad draft_multi size";
                break;
            }
            int sv[kWin], ys[kWin];
            for (int i = 0; i < n && !r.bad; ++i) {
                sv[i] = r.get<int32_t>();
                ys[i] = r.get<int32_t>();
                if (ys[i] < 0 || ys[i] >= g.vocab) r.bad = true;
            }
            bool has_s = false;
            Model::DraftSample ds[kWin];
            if (!part::read_draft_samples(r, ds, n, has_s)) ok = false, err = "bad draft_multi samplers";
            else if (fail.empty()) {
                std::vector<std::vector<int>> d;
                std::vector<std::vector<float>> c;
                ok = draft_multi(sv, ys, n, d, c, err, has_s ? ds : nullptr);
                if (ok) {
                    w.put<int32_t>(n);
                    for (int i = 0; i < n; ++i) {
                        w.put<int32_t>((int32_t) d[(size_t) i].size());
                        for (int x : d[(size_t) i]) w.put<int32_t>(x);
                        for (float x : c[(size_t) i]) w.put<float>(x);
                    }
                }
            }
            break;
        }
        case part::kStepBatch: {
            reply = true;
            std::vector<part::PoolBatchItemWire> items;
            if (!part::read_batch_items(r, items)) { ok = false; err = "a bad kStepBatch items"; break; }
            const int n = r.get<int32_t>();
            const bool spec = r.get<uint8_t>() != 0;
            const int T = r.get<int32_t>();
            if (r.bad || n != (int) items.size() || n > (int) sqs.size() || T < n || T > kWin) {
                ok = false;
                err = "bad kStepBatch dimensions";
                break;
            }
            std::vector<int> sv((size_t) n), lens((size_t) n);
            std::vector<int64_t> p0s((size_t) std::max(0, n));
            for (int i = 0; i < n && !r.bad; ++i) {
                sv[(size_t) i] = r.get<int32_t>();
                lens[(size_t) i] = r.get<int32_t>();
                p0s[(size_t) i] = r.get<int64_t>();
            }
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tq == nullptr || !part_rows_parse(r, pr) || r.at != r.n || pr.T != T || pr.r0 != 0) {
                ok = false;
                err = "a bad kStepBatch frame";
                break;
            }
            int checked_rows = 0;
            for (int i = 0; i < n; ++i) {
                const auto& it = items[(size_t) i];
                if (sv[i] != it.seq || sv[i] < 0 || sv[i] >= (int) sqs.size() || p0s[i] != it.p0 ||
                    seq_pos(sv[i]) != it.p0 || lens[i] != (int) it.tokens.size() || (!spec && lens[i] != 1) ||
                    lens[i] > T - checked_rows || std::memcmp(tq + 4 * checked_rows, it.tokens.data(), 4 * it.tokens.size())) {
                    ok = false;
                    err = "kStepBatch sequence, position or tokens mismatch";
                    break;
                }
                checked_rows += lens[i];
            }
            if (ok && checked_rows != T) ok = false, err = "kStepBatch row count mismatch";
            if (ok && fail.empty()) {
                std::vector<int> tk((size_t) T);
                std::memcpy(tk.data(), tq, (size_t) T * 4);
                std::vector<const int*> tkp((size_t) n);
                int off = 0;
                for (int i = 0; i < n; ++i) { tkp[(size_t) i] = tk.data() + off; off += lens[(size_t) i]; }
                part_cur = &pr;
                ok = step_runs(sv.data(), tkp.data(), lens.data(), n, spec, err);
                part_cur = nullptr;
            }
            if (ok && fail.empty()) {
                const int saved_lp_k = lp_k, saved_lp_force = lp_force;
                const int saved_pen_n = pen_n;
                const float saved_pr = pen_repeat, saved_pf = pen_freq, saved_pp = pen_present;
                std::vector<part::PoolBatchResultWire> results((size_t) n);
                std::vector<int> pd_idx, pd_sv, pd_ys;
                for (int i = 0; i < n && ok; ++i) {
                    const auto& it = items[(size_t) i];
                    set_pen(it.pen_n, it.pen_repeat, it.pen_freq, it.pen_present);
                    if (!set_logit_bias(it.bias)) {
                        ok = false;
                        err = "kStepBatch logit_bias failed";
                        break;
                    }
                    lp_k = it.lp_k < 0 ? -1 : std::min(it.lp_k, kTopLogprobs);
                    lp_force = it.lp_k < 0 ? -1 : it.lp_force;
                    if (lp_k < 0) lp_rows.clear();
                    auto& res = results[(size_t) i];
                    if (spec) {
                        std::vector<int> drafts(it.tokens.begin() + 1, it.tokens.end());
                        int acc = 0, next = -1;
                        ok = verify_multi(i, drafts, it.temperature, it.top_p, it.top_k, it.min_p, it.seed, it.counter,
                                          acc, next, err);
                        res.accepted = acc;
                        res.next = next;
                    } else {
                        res.accepted = 0;
                        res.next = sample_multi(i, it.temperature, it.top_p, it.top_k, it.min_p, it.seed, it.counter);
                        if (res.next < 0) ok = false, err = "kStepBatch sample_multi failed";
                    }
                    if (lp_k >= 0) res.lp = lp_rows;
                    if (ok && it.want_predraft && g.n_mtp > 0 && res.next >= 0 &&
                        seq_pos(it.seq) + g.d_block <= o.max_context) {
                        pd_idx.push_back(i);
                        pd_sv.push_back(it.seq);
                        pd_ys.push_back(res.next);
                    }
                }
                set_pen(saved_pen_n, saved_pr, saved_pf, saved_pp);
                // A batch may have recycled the device row of the most recent kBias.
                if (ok && !set_logit_bias(session_bias)) ok = false, err = "restoring pool logit_bias failed";
                lp_k = saved_lp_k;
                lp_force = saved_lp_force;
                // Piggyback next-round predrafts: draft_multi for >= 2 eligible items, single-seq draft() fallback for 1
                if (ok && pd_idx.size() >= 2 && can_draft_multi(pd_sv.data(), (int) pd_sv.size())) {
                    std::vector<Model::DraftSample> dsamp;
                    if (dice_cfg.enabled) {
                        dsamp.reserve(pd_idx.size());
                        for (size_t k = 0; k < pd_idx.size(); ++k) {
                            const int idx = pd_idx[k];
                            const auto& it = items[(size_t) idx];
                            const auto& res = results[(size_t) idx];
                            const uint64_t next_counter = it.counter + (spec ? (uint64_t) res.accepted + 1 : 1);
                            dsamp.push_back({it.temperature, it.top_p, it.min_p, it.top_k, it.seed, next_counter});
                        }
                    }
                    std::vector<std::vector<int>> dm;
                    std::vector<std::vector<float>> cm;
                    std::string derr;
                    if (draft_multi(pd_sv.data(), pd_ys.data(), (int) pd_sv.size(), dm, cm, derr,
                                    dice_cfg.enabled ? dsamp.data() : nullptr)) {
                        for (size_t k = 0; k < pd_idx.size(); ++k) {
                            auto& res = results[(size_t) pd_idx[k]];
                            res.has_predraft = 1;
                            res.predrafts.assign(dm[k].begin(), dm[k].end());
                            res.preconf = cm[k];
                        }
                    }
                } else if (ok && pd_idx.size() == 1) {
                    const int i = pd_idx[0];
                    const auto& it = items[(size_t) i];
                    auto& res = results[(size_t) i];
                    const uint64_t next_counter = it.counter + (spec ? (uint64_t) res.accepted + 1 : 1);
                    const int saved_sq = sq_bound;
                    seq_bind(it.seq);
                    std::vector<int> d;
                    std::vector<float> c;
                    std::string derr;
                    const bool dok = dice_cfg.enabled
                                         ? draft(res.next, d, c, derr, it.temperature, it.top_p, it.top_k, it.min_p,
                                                 it.seed, next_counter, 0, 0.0f, 0.0f, 0)
                                         : draft(res.next, d, c, derr, 0.0f, 1.0f, 0, 0.0f, 0, 0, 0, 0.0f, 0.0f, 0);
                    if (dok) {
                        res.has_predraft = 1;
                        res.predrafts.assign(d.begin(), d.end());
                        res.preconf = c;
                    }
                    seq_bind(saved_sq);
                }
                if (ok && !part::write_batch_results(w, results)) ok = false, err = "failed to write kStepBatch results";
            }
            break;
        }
        case part::kFeedRagged: {
            reply = true;
            const uint32_t ns = r.get<uint32_t>();
            std::vector<Model::RaggedItem> rag_items;
            std::vector<std::vector<int32_t>> rag_toks_keep;
            rag_items.reserve(ns);
            rag_toks_keep.reserve(ns);
            struct WireSl {
                int seq, off, n, snap_slot, snap_ix, tap_off, tap_nr, logit_row;
                int64_t p0;
                bool want_logits;
            };
            std::vector<WireSl> wsl(ns);
            for (uint32_t i = 0; i < ns && !r.bad; ++i) {
                wsl[i].seq = r.get<int32_t>();
                wsl[i].off = r.get<int32_t>();
                wsl[i].n = r.get<int32_t>();
                wsl[i].p0 = r.get<int64_t>();
                wsl[i].want_logits = r.get<uint8_t>() != 0;
                wsl[i].snap_slot = r.get<int32_t>();
                wsl[i].snap_ix = r.get<int32_t>();
                wsl[i].tap_off = r.get<int32_t>();
                wsl[i].tap_nr = r.get<int32_t>();
                wsl[i].logit_row = r.get<int32_t>();
            }
            const int T_total = r.get<int32_t>();
            (void) r.get<int32_t>();   // n_logits_rag
            (void) r.get<int32_t>();   // n_snaps
            (void) r.get<int32_t>();   // tap_total
            const uint8_t* ft = r.bytes((size_t) std::max(0, T_total) * 4);
            PartRows pr;
            if (r.bad || ns < 1 || ft == nullptr || !part_rows_parse(r, pr)) {
                ok = false;
                err = "a bad kFeedRagged";
                break;
            }
            std::vector<int32_t> flat((size_t) T_total);
            std::memcpy(flat.data(), ft, (size_t) T_total * 4);
            for (uint32_t i = 0; i < ns; ++i) {
                if (wsl[i].off < 0 || wsl[i].n < 1 || wsl[i].off + wsl[i].n > T_total) {
                    ok = false;
                    err = "kFeedRagged slice out of bounds";
                    break;
                }
                rag_toks_keep.emplace_back(flat.begin() + wsl[i].off, flat.begin() + wsl[i].off + wsl[i].n);
                Model::RaggedItem it;
                it.seq = wsl[i].seq;
                it.tokens = rag_toks_keep.back().data();
                it.n = wsl[i].n;
                it.want_logits = wsl[i].want_logits;
                it.snap_slot = wsl[i].snap_slot;
                rag_items.push_back(it);
            }
            if (ok && fail.empty()) {
                part_cur = &pr;
                ok = feed_ragged(rag_items.data(), (int) rag_items.size(), err);
                part_cur = nullptr;
            }
            break;
        }
        case part::kSlotSave: {
            reply = true;
            const int64_t f_pos = r.get<int64_t>();
            if (r.bad || f_pos != pos || state_dirty || g.dsp2.active) {
                ok = false;
                err = "slot save state mismatch";
                break;
            }
            for (Dev& d : devs) { cudaSetDevice(d.id); cudaStreamSynchronize(d.st); }
            w.put<int64_t>(pos);
            for (size_t i = 0; i < L.size() && ok; ++i) {
                if (!part_layer_on_part(L[i])) continue;
                const Layer& l = L[i];
                cudaSetDevice(devs[(size_t) l.dev].id);
                const uint64_t wb = (uint64_t) g.win * win_rb();
                const uint64_t cn = l.c_kv ? (uint64_t) l.ratio * (uint64_t) g.hd : 0;
                w.put<uint64_t>(wb);
                const size_t wo = w.b.size(); w.b.resize(wo + (size_t) wb);
                if (cudaMemcpy(w.b.data() + wo, l.win, (size_t) wb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    ok = false; err = "part slot win read failed"; break;
                }
                w.put<uint64_t>(cn);
                if (cn > 0) {
                    const size_t cb = (size_t) cn * 4, co = w.b.size();
                    w.b.resize(co + 2 * cb);
                    if (cudaMemcpy(w.b.data() + co, l.c_kv, cb, cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaMemcpy(w.b.data() + co + cb, l.c_score, cb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        ok = false; err = "part slot comp read failed"; break;
                    }
                }
            }
            for (size_t s = 0; s < srcs.size() && ok; ++s) {
                if (away(srcs[s].layer)) continue;
                const Src& sr = srcs[s];
                const uint64_t rows = (uint64_t) src_rows(sr);
                w.put<uint64_t>(rows);
                if (rows == 0) continue;
                const int di = L[(size_t) sr.layer].dev;
                const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb(), so = w.b.size();
                w.b.resize(so + cb + ib);
                cudaSetDevice(devs[(size_t) di].id);
                if (cudaMemcpy(w.b.data() + so, sr.ckv[(size_t) di], cb, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    (sr.ik[(size_t) di] != nullptr && cudaMemcpy(w.b.data() + so + cb, sr.ik[(size_t) di], ib, cudaMemcpyDeviceToHost) != cudaSuccess)) {
                    ok = false; err = "part slot src read failed"; break;
                }
            }
            if (ok) {
                const std::vector<int> cs = slot_checks();
                w.put<uint64_t>((uint64_t) cs.size());
                for (int k : cs) {
                    const Check& c = check_at(k);
                    const uint64_t role = k < 3 ? (uint64_t) k : c.shared ? 4 : 3, cp = (uint64_t) c.pos;
                    w.put<uint64_t>(role);
                    w.put<uint64_t>(cp);
                    for (size_t i = 0; i < L.size(); ++i) {
                        if (!part_layer_on_part(L[i])) continue;
                        w.put_bytes(c.win[i].data(), (size_t) g.win * win_rb());
                        if (L[i].c_kv) {
                            const size_t cb = (size_t) L[i].ratio * g.hd * 4;
                            w.put_bytes(c.comp[2 * i].data(), cb);
                            w.put_bytes(c.comp[2 * i + 1].data(), cb);
                        }
                    }
                }
            }
            break;
        }
        case part::kSlotLoad: {
            reply = true;
            const int64_t n_pos = r.get<int64_t>();
            const uint8_t* tq = r.bytes((size_t) std::max<int64_t>(0, n_pos) * 4);
            const uint64_t np = r.get<uint64_t>();
            for (uint64_t k = 0; k < np && !r.bad; ++k) { (void) r.get<uint64_t>(); (void) r.get<uint64_t>(); (void) r.get<uint64_t>(); }
            if (r.bad || n_pos <= 0 || n_pos > o.max_context || tq == nullptr) {
                ok = false;
                err = "a bad kSlotLoad";
                break;
            }
            if (kv_elastic && !ensure_kv_mapped(sqs.empty() ? 0 : sq_bound, n_pos + 16, err)) { ok = false; break; }
            std::vector<int32_t> toks_in((size_t) n_pos);
            std::memcpy(toks_in.data(), tq, (size_t) n_pos * 4);
            for (Dev& d : devs) { cudaSetDevice(d.id); cudaStreamSynchronize(d.st); }
            for (size_t i = 0; i < L.size() && ok; ++i) {
                if (!part_layer_on_part(L[i])) continue;
                Layer& l = L[i];
                const uint64_t wb = r.get<uint64_t>();
                const uint8_t* wp = r.bytes((size_t) wb);
                const uint64_t cn = r.get<uint64_t>();
                const uint8_t* cp = cn > 0 ? r.bytes((size_t) cn * 8) : nullptr;
                if (r.bad || wb != (uint64_t) g.win * win_rb() || cn != (l.c_kv ? (uint64_t) l.ratio * g.hd : 0)) {
                    ok = false; err = "part slot load layer mismatch"; break;
                }
                cudaSetDevice(devs[(size_t) l.dev].id);
                for (int m = 0; m < l.nm; ++m) {
                    Layer& lm = member(l, m);
                    if (cudaMemcpy(lm.win, wp, (size_t) wb, cudaMemcpyHostToDevice) != cudaSuccess ||
                        (cn > 0 && (cudaMemcpy(lm.c_kv, cp, (size_t) cn * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                                    cudaMemcpy(lm.c_score, cp + (size_t) cn * 4, (size_t) cn * 4, cudaMemcpyHostToDevice) != cudaSuccess))) {
                        ok = false; err = "part slot load cudaMemcpy failed"; break;
                    }
                }
            }
            for (const Src& s : srcs) {
                if (!ok || away(s.layer)) continue;
                const uint64_t rows = r.get<uint64_t>();
                if (r.bad || rows != (uint64_t) (n_pos / std::max(1, s.ratio))) {
                    ok = false; err = "part slot load src mismatch"; break;
                }
                if (rows == 0) continue;
                const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
                const uint8_t* sp = r.bytes(cb + ib);
                if (r.bad) { ok = false; err = "part slot load src truncated"; break; }
                for (size_t di = 0; di < devs.size(); ++di) {
                    if (s.ckv[di] == nullptr && s.ik[di] == nullptr) continue;
                    cudaSetDevice(devs[di].id);
                    if ((s.ckv[di] != nullptr && cudaMemcpy(s.ckv[di], sp, cb, cudaMemcpyHostToDevice) != cudaSuccess) ||
                        (s.ik[di] != nullptr && cudaMemcpy(s.ik[di], sp + cb, ib, cudaMemcpyHostToDevice) != cudaSuccess)) {
                        ok = false; err = "part slot load src cudaMemcpy failed"; break;
                    }
                }
            }
            const uint32_t n_psrc = ok ? r.get<uint32_t>() : 0u;
            for (uint32_t psi = 0; ok && psi < n_psrc; ++psi) {
                const int32_t sidx = r.get<int32_t>();
                const uint64_t rows = r.get<uint64_t>();
                if (r.bad || sidx < 0 || sidx >= (int32_t) srcs.size()) {
                    ok = false; err = "part slot load part_src invalid"; break;
                }
                const Src& s = srcs[(size_t) sidx];
                if (rows != (uint64_t) (n_pos / std::max(1, s.ratio))) {
                    ok = false; err = "part slot load part_src rows mismatch"; break;
                }
                if (rows == 0) continue;
                const size_t cb = (size_t) rows * ckv_rb(), ib = (size_t) rows * ik_rb();
                const uint8_t* sp = r.bytes(cb + ib);
                if (r.bad) { ok = false; err = "part slot load part_src truncated"; break; }
                for (size_t di = 0; di < devs.size(); ++di) {
                    if (s.ckv[di] == nullptr && s.ik[di] == nullptr) continue;
                    cudaSetDevice(devs[di].id);
                    if ((s.ckv[di] != nullptr && cudaMemcpy(s.ckv[di], sp, cb, cudaMemcpyHostToDevice) != cudaSuccess) ||
                        (s.ik[di] != nullptr && cudaMemcpy(s.ik[di], sp + cb, ib, cudaMemcpyHostToDevice) != cudaSuccess)) {
                        ok = false; err = "part slot load part_src cudaMemcpy failed"; break;
                    }
                }
            }
            const uint64_t nc = ok ? r.get<uint64_t>() : 0;
            Check got[3];
            std::vector<Check> got_mk;
            for (uint64_t k = 0; ok && k < nc; ++k) {
                const uint64_t role = r.get<uint64_t>(), cp = r.get<uint64_t>();
                if (r.bad || role > 4 || (role < 3 && got[role].pos >= 0)) { ok = false; err = "part slot checks damaged"; break; }
                if (role >= 3) { got_mk.emplace_back(); got_mk.back().shared = role == 4; }
                Check& c = role < 3 ? got[role] : got_mk.back();
                c.pos = (int64_t) cp;
                c.win.resize(L.size());
                c.comp.resize(L.size() * 2);
                for (size_t i = 0; i < L.size(); ++i) {
                    if (!part_layer_on_part(L[i])) continue;
                    const size_t wb = (size_t) g.win * win_rb(), cb = L[i].c_kv ? (size_t) L[i].ratio * g.hd * 4 : 0;
                    const uint8_t* wp = r.bytes(wb);
                    const uint8_t* cmp = cb > 0 ? r.bytes(2 * cb) : nullptr;
                    if (r.bad) { ok = false; err = "part slot check truncated"; break; }
                    c.win[i].assign(wp, wp + wb);
                    if (cb > 0) {
                        c.comp[2 * i].resize(cb / 4);
                        c.comp[2 * i + 1].resize(cb / 4);
                        std::memcpy(c.comp[2 * i].data(), cmp, cb);
                        std::memcpy(c.comp[2 * i + 1].data(), cmp + cb, cb);
                    }
                }
            }
            if (ok) {
                pos = n_pos;
                toks.swap(toks_in);
                ctoks.resize((size_t) pos);
                for (size_t i = 0; i < (size_t) pos; ++i)
                    ctoks[i] = img_tok >= 0 && toks[i] == img_tok ? -1 : (toks[i] < pk.eg_vocab ? pk.eg_map[(size_t) toks[i]] : 0);
                for (int k = 0; k < 3; ++k) ck[k] = std::move(got[k]);
                mk = std::move(got_mk);
                for (Check& x : mk) {
                    x.used = ++mark_clock;
                    if (freetoken_on) x.prio = x.shared ? (uint8_t) kAnchorShared : 0;
                }
                while ((int) mk.size() > marks_cap()) {
                    std::vector<MarkUse> u;
                    for (const Check& x : mk) u.push_back({x.pos, x.shared, x.used, x.prio});
                    mk.erase(mk.begin() + (freetoken_on ? freetoken_mark_victim(u) : mark_victim(u)));
                }
                n_logits = 0;
                logits_all = false;
                chunk_logits.clear();
                state_dirty = false;
                slot_held = false;
            } else {
                reset();
            }
            break;
        }
        case part::kChunks: {
            pp_redirect = 13;
            FeedPlan fp;
            const bool whole = r.get<uint8_t>() != 0;
            fp.at = r.get<int64_t>();
            fp.n = r.get<int32_t>();
            fp.logits_rows = r.get<int32_t>();
            fp.slot = r.get<int32_t>();
            fp.skip = r.get<int32_t>();
            fp.cut_k = r.get<int32_t>();
            fp.cut_r = r.get<int32_t>();
            const uint32_t ne = r.get<uint32_t>();
            for (uint32_t i = 0; i < ne && !r.bad; ++i) fp.ends.push_back(r.get<int32_t>());
            const uint32_t nc = r.get<uint32_t>();
            for (uint32_t i = 0; i < nc && !r.bad; ++i) fp.cone.push_back(r.get<int32_t>());
            const int k0 = r.get<int32_t>(), k1 = r.get<int32_t>(), n = r.get<int32_t>(), lr = r.get<int32_t>();
            const int snap = r.get<int32_t>(), after = r.get<int32_t>(), ni = r.get<int32_t>();
            std::vector<std::pair<int64_t, bool>> inner;
            for (int i = 0; i < ni && !r.bad; ++i) {
                const int64_t a = r.get<int64_t>();
                inner.push_back({a, r.get<uint8_t>() != 0});
            }
            const int64_t p0 = r.get<int64_t>();
            const int64_t pos_before = pos;
            chunks_pos_before = pos_before;
            const uint8_t* tq = r.bytes((size_t) std::max(0, n) * 4);
            bool run_ok = false;
            if (r.bad || tq == nullptr) ok = false, err = "a bad run of chunks";
            else if (p0 != pos) ok = false, err = "a run at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                std::vector<int> t((size_t) n);
                std::memcpy(t.data(), tq, (size_t) n * 4);
                halted = false;
                fed_n = n;
                if (whole) run_ok = forward_chunks(t.data(), n, lr, err, snap, &fp, k0, k1, after, nullptr);
                else {
                    part_plan_force = &fp;
                    run_ok = forward_chunks(t.data(), n, lr, err, snap, nullptr, 0, 0, after, ni >= 0 ? &inner : nullptr);
                    part_plan_force = nullptr;
                }
                if (!run_ok && !halted) ok = false;
            }
            {
                std::lock_guard<std::mutex> lk(prx_mu);
                prx_run = false;
                prx_cv.notify_all();
            }
            if (part_trace())
                std::fprintf(stderr, "ds4 pool: a run of %d tokens in %zu chunk(s): %.0f ms here, %.0f ms of it waiting for "
                             "the front's rows (%.0f ms copying them out of the shared memory)\n", n, fp.ends.size(),
                             now_ms() - t_op, prx_wait_ms, prx_copy_ms);
            prx_wait_ms = prx_copy_ms = 0;
            int took = -1, front_ok = 0;
            part::PoolChunkEndEvent end_ev = part::PoolChunkEndEvent::kTimeout;
            for (;;) {
                std::unique_lock<std::mutex> lk(prx_mu);
                const bool got = prx_cv.wait_for(lk, std::chrono::milliseconds(part_timeout_ms * 6),
                                                 [this] { return !prx_chunks.empty(); });
                if (!got) {
                    end_ev = part::PoolChunkEndEvent::kTimeout;
                    if (ok) ok = false, err = "pool: no end of the run from the front";
                    break;
                }
                std::unique_ptr<PartRows> f = std::move(prx_chunks.front());
                prx_chunks.pop_front();
                if (f->k == -1) {
                    took = f->T;
                    front_ok = f->front_ok;
                    end_ev = part::PoolChunkEndEvent::kValidEnd;
                    break;
                }
                if (f->k == -2) {
                    end_ev = part::PoolChunkEndEvent::kDisconnect;
                    break;
                }
                if (f->k == -3) {
                    end_ev = part::PoolChunkEndEvent::kMalformed;
                    if (ok) ok = false, err = "pool: malformed chunk or end frame from the front";
                    break;
                }
            }
            if (end_ev != part::PoolChunkEndEvent::kDisconnect && !pc->ok())
                end_ev = part::PoolChunkEndEvent::kDisconnect;
            const part::PoolChunkEndDecision dec =
                part::decide_pool_chunk_end(end_ev, took, front_ok, n, run_ok, ok && fail.empty());
            if (dec.invalidate) {
                invalidate_chunks_state(pos_before);
                run_ok = false;
            } else {
                chunks_rollback_armed = true;
            }
            {
                std::lock_guard<std::mutex> lk(prx_mu);
                prx_recycle(prx_hold[0]);
                prx_recycle(prx_hold[1]);
            }
            if (dec.disconnect) return "the link closed";
            if (!dec.session_error) {
                w.put<int32_t>(dec.reply_value);
            }
            reply = true;
            break;
        }
        case part::kReset:
            reset();
            fail.clear();
            break;
        case part::kCheckpoint:
            checkpoint(r.get<int32_t>());
            break;
        case part::kRestore: {
            reply = true;
            const bool b = restore(r.get<int64_t>());
            w.put<int32_t>(b ? 1 : 0);
            w.put<int64_t>(pos);
            break;
        }
        case part::kPin:
            pin();
            break;
        case part::kMark:
            mark(r.get<uint8_t>() != 0);
            break;
        case part::kBegin:
            begin_request();
            part_dargs = DraftArgs();
            break;
        case part::kPenalties: {
            const int n = r.get<int32_t>();
            const float a = r.get<float>(), b = r.get<float>(), c = r.get<float>();
            set_pen(n, a, b, c);
            break;
        }
        case part::kBias: {
            const uint32_t n = r.get<uint32_t>();
            session_bias.clear();
            for (uint32_t i = 0; i < n && !r.bad; ++i) {
                const int id = r.get<int32_t>();
                session_bias.emplace_back(id, r.get<float>());
            }
            if (r.bad || r.at != r.n || !set_logit_bias(session_bias)) ok = false, err = "pool logit_bias failed";
            break;
        }
        case part::kLogprobs: {
            const int k = r.get<int32_t>();
            const int force = r.get<int32_t>();
            if (!r.bad) {
                lp_k = k < 0 ? -1 : std::min(k, kTopLogprobs);
                lp_force = k < 0 ? -1 : force;
                if (lp_k < 0) lp_rows.clear();
            }
            break;
        }
        case part::kSync:
            reply = true;
            break;
        case part::kShm: {
            reply = true;
            const std::string name = r.str();
            const uint64_t cap = r.get<uint64_t>();
            std::string e;
            const bool got = !r.bad && pshm.open(name, (size_t) cap, e);
            if (!got) std::fprintf(stderr, "ds4 pool: the front's shared memory: %s\n", e.empty() ? "a bad frame" : e.c_str());
            w.put<int32_t>(got ? 1 : 0);
            break;
        }
        case part::kRdmaBulkSetup: {
            reply = true;
            part::RdmaBulkSetupWire sw{};
            auto decline = [&](const std::string& why) {
                std::fprintf(stderr, "ds4 pool: RDMA bulk zero-copy declined (%s) - using RDMA ring\n", why.c_str());
                w.put<int32_t>(0);
                w.put_str(why);
            };
            if (!part::read_rdma_bulk_setup(r, sw) || r.at != r.n) {
                decline("bad kRdmaBulkSetup payload");
            } else if (!pc->rdma_active() || !part_rdma_bulk_on()) {
                decline(!pc->rdma_active() ? "RDMA not active" : "MAYA_POOL_RDMA_BULK=0");
            } else {
                const uint64_t avail_ml = pc->rdma_avail_memlock_bytes();
                const uint64_t need_ml = 2ull * sw.slot_bytes + (256ull << 20);
                if (avail_ml < need_ml) {
                    decline("avail_memlock=" + std::to_string(avail_ml >> 20) + " MiB < need " +
                            std::to_string(need_ml >> 20) + " MiB");
                } else {
                    prx_release_bulk();
                    const int dev_idx = (part_lo < g.nl) ? L[(size_t) part_lo].dev : 0;
                    const int dev_id = devs[(size_t) dev_idx].id;
                    (void) cudaSetDevice(dev_id);
                    void* s0 = nullptr;
                    void* s1 = nullptr;
                    bool reg0 = false, reg1 = false;
                    auto fail_rx = [&](const std::string& why) {
                        pc->clear_rdma_bulk_slots();
                        if (reg0) (void) cudaHostUnregister(s0);
                        if (reg1) (void) cudaHostUnregister(s1);
                        std::free(s0);
                        std::free(s1);
                        decline(why);
                    };
                    if (::posix_memalign(&s0, 4096, (size_t) sw.slot_bytes) != 0 ||
                        ::posix_memalign(&s1, 4096, (size_t) sw.slot_bytes) != 0) {
                        fail_rx("posix_memalign failed");
                    } else {
                        std::memset(s0, 0, 4096);
                        std::memset(s1, 0, 4096);
                        if (cudaHostRegister(s0, (size_t) sw.slot_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                            fail_rx("cudaHostRegister slot0 failed");
                        } else {
                            reg0 = true;
                            if (cudaHostRegister(s1, (size_t) sw.slot_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                                fail_rx("cudaHostRegister slot1 failed");
                            } else {
                                reg1 = true;
                                part::RdmaBulkReplyWire rw{};
                                std::string rerr;
                                if (!pc->register_rdma_bulk_slots(s0, s1, (size_t) sw.slot_bytes,
                                                                  (size_t) sw.seg_bytes, true, &rw, rerr)) {
                                    fail_rx(rerr);
                                } else {
                                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                                    if (cudaEventCreateWithFlags(&e0, cudaEventDisableTiming) != cudaSuccess ||
                                        cudaEventCreateWithFlags(&e1, cudaEventDisableTiming) != cudaSuccess) {
                                        if (e0) (void) cudaEventDestroy(e0);
                                        if (e1) (void) cudaEventDestroy(e1);
                                        fail_rx("cudaEventCreateWithFlags failed");
                                    } else {
                                        prx_bulk.slot[0] = (uint8_t*) s0;
                                        prx_bulk.slot[1] = (uint8_t*) s1;
                                        prx_bulk.cap = (size_t) sw.slot_bytes;
                                        prx_bulk.ev[0] = e0;
                                        prx_bulk.ev[1] = e1;
                                        prx_bulk.ev_armed[0] = prx_bulk.ev_armed[1] = false;
                                        prx_bulk.dev_id = dev_id;
                                        w.put<int32_t>(1);
                                        (void) part::write_rdma_bulk_reply(w, rw);
                                        std::fprintf(stderr,
                                                     "ds4 pool: RDMA zero-copy bulk RX active (2x%zu MB, seg=%zu MB, %u MRs/slot)\n",
                                                     prx_bulk.cap >> 20, (size_t) sw.seg_bytes >> 20, rw.n_segs);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
        default:
            ok = false;
            err = "an unknown frame " + std::to_string(op);
            reply = true;
        }
        part_busy_ms += now_ms() - t_op;
        part_busy_total += now_ms() - t_op;
        if (!ok && fail.empty()) {
            fail = err.empty() ? "a call failed" : err;
            std::fprintf(stderr, "ds4 pool: %s\n", fail.c_str());
            std::fflush(stderr);
        }
        if (reply && !pc->ok()) {
            if (chunks_rollback_armed) invalidate_chunks_state(chunks_pos_before);
            return "the link closed";
        }
        if (reply && !part_reply_send(fail.empty() ? 0 : 1, fail, fail.empty() ? &w : nullptr)) {
            if (chunks_rollback_armed) invalidate_chunks_state(chunks_pos_before);
            return "the link closed while answering";
        }
        if (reply) pp_mark(9);
        pp_redirect = -1;
    }
}
// the part: the next round's drafts after token y, with the last draft call's arguments, into an answer (n -1: none)
void part_predraft(int y, uint64_t next_counter, part::Writer& w, std::string& err) {
    std::vector<int> nd;
    std::vector<float> nc;
    DraftArgs a = part_dargs;
    if (a.set) {
        a.counter = next_counter;
        part_dargs.counter = next_counter;
    }
    static const bool full = std::getenv("MAYA_POOL_FULL_DRAFT") != nullptr;
    if (a.set && g.n_mtp > 0 && y >= 0 &&
        (full ? draft(y, nd, nc, err, a.t, a.tp, a.tk, a.mp, a.seed, next_counter, 0, 0.0f, 0.0f, 0)
              : draft(y, nd, nc, err, a.t, a.tp, a.tk, a.mp, a.seed, next_counter, a.max_n, a.conf_min, a.cum_min,
                      a.min_n))) {
        const uint8_t flags = (uint8_t) ((drafts_q ? 1 : 0) | ((dice_cfg.enabled && a.t > 0.0f) ? 2 : 0));
        w.put<int32_t>((int32_t) nd.size());
        w.put<uint8_t>(flags);
        w.put<uint64_t>(next_counter);
        for (int x : nd) w.put<int32_t>(x);
        for (float x : nc) w.put<float>(x);
    } else {
        err.clear();
        w.put<int32_t>(-1);
        w.put<uint8_t>(0);
        w.put<uint64_t>(next_counter);
    }
}
// the front: an answer's drafts for the round after token y
void part_take_pre(part::Reader& r, int y) {
    const int nd = r.get<int32_t>();
    if (r.bad || nd < -1 || nd > kWin) {
        r.bad = true;
        part_pre.have = false;
        return;
    }
    const uint8_t flags = r.get<uint8_t>();
    part_pre.have = nd >= 0;
    part_pre.y = y;
    part_pre.q = (flags & 1) != 0;
    part_pre.dice = (flags & 2) != 0;
    part_pre.counter = r.get<uint64_t>();
    part_pre.d.assign((size_t) std::max(0, nd), 0);
    part_pre.c.assign((size_t) std::max(0, nd), 0.0f);
    for (int& tok : part_pre.d) {
        tok = r.get<int32_t>();
        if (tok < 0 || tok >= g.vocab) r.bad = true;
    }
    for (int i = 0; i < nd; ++i) part_pre.c[(size_t) i] = r.get<float>();
    if (r.bad) part_pre.have = false;
}
void set_pen(int last_n, float repeat, float freq, float present) {
    const bool on = last_n > 0 && (repeat != 1.0f || freq != 0.0f || present != 0.0f);
    pen_n = on ? last_n : 0;
    pen_repeat = repeat;
    pen_freq = freq;
    pen_present = present;
}
struct GuessStats {
    bool on = std::getenv("MAYA_MIXED_GUESS_STATS") != nullptr;
    bool pending = false, all = false;
    std::vector<int> block;
    int n = 0;
    int64_t rounds = 0, all_kept = 0, next_hit = 0, win_hit = 0;
} mg;
void mg_round(int m, int n) {
    if (!mg.on) return;
    ++mg.rounds;
    mg.pending = true;
    mg.all = m == n;
}
void mg_draft(int y, const std::vector<int>& whole, const std::vector<int>& out) {
    if (!mg.on) return;
    if (mg.pending && mg.all) {
        ++mg.all_kept;
        const size_t c = (size_t) mg.n;
        if (mg.block.size() > c && mg.block[c] == y) {
            ++mg.next_hit;
            bool w = mg.block.size() >= c + 1 + out.size();
            for (size_t i = 0; w && i < out.size(); ++i) w = mg.block[c + 1 + i] == out[i];
            if (w) ++mg.win_hit;
        }
    }
    mg.pending = false;
    mg.block = whole;
    mg.n = (int) out.size();
}
std::string part_stats() const {
    char b[560];
    int k = std::snprintf(b, sizeof b, "pool: %lld verify rounds, %lld answers, %lld drafts from answers; own layers (verify) %.0f ms, sending %.0f ms, "
                  "waiting for answers %.0f ms (the part busy %.0f ms of it, the link the rest), %.1f MB sent",
                  (long long) part_rounds, (long long) part_waits, (long long) part_pre_hits, part_local_ms, part_net_ms, part_wait_ms,
                  part_remote_ms, part_tx_bytes / 1e6);
    if (part_pipe_batches > 0 && k > 0 && k < (int) sizeof b)
        k += std::snprintf(b + k, sizeof b - (size_t) k, "; pipe: %lld batches (%lld items)",
                           (long long) part_pipe_batches, (long long) part_pipe_items);
    if (mg.on && k > 0 && k < (int) sizeof b)
        std::snprintf(b + k, sizeof b - (size_t) k, "; guess: %lld rounds, %lld all kept, %lld next = the block's, %lld "
                      "whole window guessed", (long long) mg.rounds, (long long) mg.all_kept, (long long) mg.next_hit,
                      (long long) mg.win_hit);
    return b;
}
