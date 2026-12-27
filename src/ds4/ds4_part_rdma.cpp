// src/ds4/ds4_part_rdma.cpp - self-contained RoCEv2 RDMA transport using dlopen("libibverbs.so.1").
// Struct layouts match rdma-core v64.0 (libibverbs.so.1.17.64.0, IBVERBS_1.1 ABI).
#include "ds4_part_rdma.hpp"
#include "ds4_part_net.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::ds4::part {

namespace {

std::string to_lower_trim(const char* s) {
    if (!s) return {};
    while (*s && std::isspace((unsigned char) *s)) ++s;
    std::string out(s);
    while (!out.empty() && std::isspace((unsigned char) out.back())) out.pop_back();
    for (char& c : out) c = (char) std::tolower((unsigned char) c);
    return out;
}

uint32_t parse_u32_env(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return 0;
    char* end = nullptr;
    unsigned long x = std::strtoul(v, &end, 10);
    if (end == v || x > 0xFFFFFFFFul) return 0;
    return (uint32_t) x;
}

uint32_t round_down_4k(uint32_t n) {
    return n & ~4095u;
}

}  // namespace

RdmaMode rdma_mode_from_env(const char* val, bool is_part) {
    const std::string s = to_lower_trim(val);
    if (s.empty()) return is_part ? RdmaMode::kAuto : RdmaMode::kOff;
    if (s == "0" || s == "off" || s == "false" || s == "no") return RdmaMode::kOff;
    if (s == "2" || s == "require" || s == "required") return RdmaMode::kRequire;
    if (s == "1" || s == "on" || s == "auto" || s == "true" || s == "yes") return RdmaMode::kAuto;
    return is_part ? RdmaMode::kAuto : RdmaMode::kOff;
}

RdmaRingGeometry choose_rdma_ring_geometry(bool is_front, uint64_t avail_memlock_bytes,
                                           uint32_t env_slot_kb, uint32_t env_slots) {
    constexpr uint64_t kMiB = 1024ull * 1024ull;
    constexpr uint64_t kMargin = 5ull * kMiB / 2ull;  // 2.5 MiB reserve for QP/CQ/margin
    constexpr uint64_t kCredBytes = 4096ull;

    const uint64_t mr_budget =
        avail_memlock_bytes > (3ull * kMiB + 512ull * 1024ull) ? (avail_memlock_bytes - kMargin) : kMiB;

    RdmaRingGeometry g{};
    if (mr_budget < 256ull * 1024ull) {
        if (is_front) {
            g.tx_slots = 2;
            g.tx_slot_bytes = 64u * 1024u;
            g.rx_slots = 2;
            g.rx_slot_bytes = 32u * 1024u;
        } else {
            g.tx_slots = 2;
            g.tx_slot_bytes = 32u * 1024u;
            g.rx_slots = 2;
            g.rx_slot_bytes = 64u * 1024u;
        }
        return g;
    }

    uint32_t big_slots = env_slots > 0 ? std::clamp<uint32_t>(env_slots, 2u, 32u) : 8u;
    uint32_t small_slots = is_front ? 8u : 4u;
    uint32_t small_bytes = 64u * 1024u;

    uint32_t big_bytes = 0;
    if (env_slot_kb > 0) {
        big_bytes = round_down_4k(std::clamp<uint32_t>(env_slot_kb, 16u, 4096u) * 1024u);
    } else if (mr_budget < 6ull * kMiB) {
        big_bytes = 256u * 1024u;
    } else if (mr_budget < 24ull * kMiB) {
        big_bytes = 512u * 1024u;
    } else {
        big_bytes = 1024u * 1024u;
    }

    auto total_bytes = [&](uint32_t bs, uint32_t bn, uint32_t ss, uint32_t sn) -> uint64_t {
        return (uint64_t) bs * bn + (uint64_t) ss * sn + kCredBytes;
    };

    while (big_bytes > 64u * 1024u && total_bytes(big_bytes, big_slots, small_bytes, small_slots) > mr_budget) {
        big_bytes = round_down_4k(big_bytes / 2u);
        if (big_bytes < 64u * 1024u) big_bytes = 64u * 1024u;
    }
    while (big_slots > 2u && total_bytes(big_bytes, big_slots, small_bytes, small_slots) > mr_budget) {
        --big_slots;
    }
    while (small_bytes > 4096u && total_bytes(big_bytes, big_slots, small_bytes, small_slots) > mr_budget) {
        small_bytes = std::max<uint32_t>(4096u, round_down_4k(small_bytes / 2u));
    }
    while (small_slots > 2u && total_bytes(big_bytes, big_slots, small_bytes, small_slots) > mr_budget) {
        --small_slots;
    }
    while (big_bytes > 4096u && total_bytes(big_bytes, big_slots, small_bytes, small_slots) > mr_budget) {
        big_bytes = std::max<uint32_t>(4096u, round_down_4k(big_bytes / 2u));
    }

    if (is_front) {
        g.tx_slots = big_slots;
        g.tx_slot_bytes = big_bytes;
        g.rx_slots = small_slots;
        g.rx_slot_bytes = small_bytes;
    } else {
        g.tx_slots = small_slots;
        g.tx_slot_bytes = small_bytes;
        g.rx_slots = big_slots;
        g.rx_slot_bytes = big_bytes;
    }
    return g;
}

bool write_rdma_bootstrap(Writer& w, const RdmaBootstrapWire& b) {
    if (b.version != 1 || b.mtu < 1 || b.mtu > 5 || b.rx_slot_bytes < 4096u ||
        b.rx_slot_bytes > (16u << 20) || b.rx_n_slots < 2u || b.rx_n_slots > 64u ||
        b.rx_addr == 0 || b.cred_addr == 0) {
        return false;
    }
    w.put<uint32_t>(b.version);
    w.put<uint32_t>(b.tx_qpn);
    w.put<uint32_t>(b.tx_psn);
    w.put<uint32_t>(b.rx_qpn);
    w.put<uint32_t>(b.rx_psn);
    w.put_bytes(b.gid, sizeof(b.gid));
    w.put<uint32_t>(b.mtu);
    w.put<uint64_t>(b.rx_addr);
    w.put<uint32_t>(b.rx_rkey);
    w.put<uint32_t>(b.rx_slot_bytes);
    w.put<uint32_t>(b.rx_n_slots);
    w.put<uint64_t>(b.cred_addr);
    w.put<uint32_t>(b.cred_rkey);
    return true;
}

bool read_rdma_bootstrap(Reader& r, RdmaBootstrapWire& b) {
    RdmaBootstrapWire tmp{};
    tmp.version = r.get<uint32_t>();
    tmp.tx_qpn = r.get<uint32_t>();
    tmp.tx_psn = r.get<uint32_t>();
    tmp.rx_qpn = r.get<uint32_t>();
    tmp.rx_psn = r.get<uint32_t>();
    const uint8_t* gp = r.bytes(sizeof(tmp.gid));
    if (gp) std::memcpy(tmp.gid, gp, sizeof(tmp.gid));
    tmp.mtu = r.get<uint32_t>();
    tmp.rx_addr = r.get<uint64_t>();
    tmp.rx_rkey = r.get<uint32_t>();
    tmp.rx_slot_bytes = r.get<uint32_t>();
    tmp.rx_n_slots = r.get<uint32_t>();
    tmp.cred_addr = r.get<uint64_t>();
    tmp.cred_rkey = r.get<uint32_t>();
    if (r.bad) return false;
    if (tmp.version != 1 || tmp.mtu < 1 || tmp.mtu > 5 || tmp.rx_slot_bytes < 4096u ||
        tmp.rx_slot_bytes > (16u << 20) || tmp.rx_n_slots < 2u || tmp.rx_n_slots > 64u ||
        tmp.rx_addr == 0 || tmp.cred_addr == 0) {
        return false;
    }
    b = tmp;
    return true;
}

bool write_rdma_bulk_setup(Writer& w, const RdmaBulkSetupWire& s) {
    if (s.version != 1 || s.slot_bytes == 0 || s.seg_bytes < 4096u || s.seg_bytes > (256u << 20) ||
        s.n_slots != 2u) {
        return false;
    }
    const uint64_t n_segs = (s.slot_bytes + s.seg_bytes - 1u) / s.seg_bytes;
    if (n_segs == 0 || n_segs > kRdmaBulkMaxSegs) return false;
    w.put<uint32_t>(s.version);
    w.put<uint64_t>(s.slot_bytes);
    w.put<uint32_t>(s.seg_bytes);
    w.put<uint32_t>(s.n_slots);
    return true;
}

bool read_rdma_bulk_setup(Reader& r, RdmaBulkSetupWire& s) {
    RdmaBulkSetupWire tmp{};
    tmp.version = r.get<uint32_t>();
    tmp.slot_bytes = r.get<uint64_t>();
    tmp.seg_bytes = r.get<uint32_t>();
    tmp.n_slots = r.get<uint32_t>();
    if (r.bad) return false;
    if (tmp.version != 1 || tmp.slot_bytes == 0 || tmp.seg_bytes < 4096u ||
        tmp.seg_bytes > (256u << 20) || tmp.n_slots != 2u) {
        return false;
    }
    const uint64_t n_segs = (tmp.slot_bytes + tmp.seg_bytes - 1u) / tmp.seg_bytes;
    if (n_segs == 0 || n_segs > kRdmaBulkMaxSegs) return false;
    s = tmp;
    return true;
}

bool write_rdma_bulk_reply(Writer& w, const RdmaBulkReplyWire& b) {
    if (b.version != 1 || b.slot_bytes == 0 || b.seg_bytes < 4096u || b.seg_bytes > (256u << 20) ||
        b.n_segs == 0 || b.n_segs > kRdmaBulkMaxSegs) {
        return false;
    }
    const uint64_t expect = (b.slot_bytes + b.seg_bytes - 1u) / b.seg_bytes;
    if (expect != b.n_segs) return false;
    for (int i = 0; i < 2; ++i) {
        if (b.addr[i] == 0 || b.rkeys[i].size() != b.n_segs) return false;
        for (uint32_t rk : b.rkeys[i])
            if (rk == 0) return false;
    }
    w.put<uint32_t>(b.version);
    w.put<uint64_t>(b.slot_bytes);
    w.put<uint32_t>(b.seg_bytes);
    w.put<uint32_t>(b.n_segs);
    for (int i = 0; i < 2; ++i) {
        w.put<uint64_t>(b.addr[i]);
        for (uint32_t rk : b.rkeys[i]) w.put<uint32_t>(rk);
    }
    return true;
}

bool read_rdma_bulk_reply(Reader& r, RdmaBulkReplyWire& b) {
    RdmaBulkReplyWire tmp{};
    tmp.version = r.get<uint32_t>();
    tmp.slot_bytes = r.get<uint64_t>();
    tmp.seg_bytes = r.get<uint32_t>();
    tmp.n_segs = r.get<uint32_t>();
    if (r.bad || tmp.version != 1 || tmp.slot_bytes == 0 || tmp.seg_bytes < 4096u ||
        tmp.seg_bytes > (256u << 20) || tmp.n_segs == 0 || tmp.n_segs > kRdmaBulkMaxSegs) {
        return false;
    }
    const uint64_t expect = (tmp.slot_bytes + tmp.seg_bytes - 1u) / tmp.seg_bytes;
    if (expect != tmp.n_segs) return false;
    for (int i = 0; i < 2; ++i) {
        tmp.addr[i] = r.get<uint64_t>();
        if (r.bad || tmp.addr[i] == 0) return false;
        tmp.rkeys[i].resize(tmp.n_segs);
        for (uint32_t j = 0; j < tmp.n_segs; ++j) {
            tmp.rkeys[i][j] = r.get<uint32_t>();
            if (r.bad || tmp.rkeys[i][j] == 0) return false;
        }
    }
    b = std::move(tmp);
    return true;
}

bool write_rdma_bulk_chunk_meta(Writer& w, const RdmaBulkChunkMeta& m) {
    if (m.slot != 0 && m.slot != 1) return false;
    w.put<int32_t>(m.slot);
    w.put<uint64_t>(m.raw_bytes);
    w.put<uint64_t>(m.gen);
    return true;
}

bool read_rdma_bulk_chunk_meta(Reader& r, RdmaBulkChunkMeta& m) {
    RdmaBulkChunkMeta tmp{};
    tmp.slot = r.get<int32_t>();
    tmp.raw_bytes = r.get<uint64_t>();
    tmp.gen = r.get<uint64_t>();
    if (r.bad || (tmp.slot != 0 && tmp.slot != 1)) return false;
    m = tmp;
    return true;
}

}  // namespace maya::ds4::part

#if !defined(__linux__)

namespace maya::ds4::part {

struct RdmaTransport::Impl {};

RdmaTransport::RdmaTransport() = default;
RdmaTransport::~RdmaTransport() = default;

bool RdmaTransport::library_available(std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}

bool RdmaTransport::init_local(bool, int, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}

bool RdmaTransport::connect_peer(const RdmaBootstrapWire&, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}

uint64_t RdmaTransport::avail_memlock_bytes() const { return 0; }
bool RdmaTransport::register_bulk_slots(void*, void*, size_t, size_t, bool, RdmaBulkReplyWire*, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}
bool RdmaTransport::connect_bulk_remote(const RdmaBulkReplyWire&, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}
void RdmaTransport::clear_bulk_slots() {}
bool RdmaTransport::send_bulk_chunk(uint32_t, int, size_t, uint64_t, const void*, size_t, int, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}
bool RdmaTransport::release_bulk_slot(int, uint64_t, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}

bool RdmaTransport::send_frame(uint32_t, const void*, size_t, const void*, size_t,
                               const void*, size_t, int, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}

bool RdmaTransport::recv_frame(uint32_t&, std::vector<uint8_t>&, int, std::string& err) {
    err = "RDMA is only supported on Linux";
    return false;
}

void RdmaTransport::shutdown() { closed_.store(true, std::memory_order_release); }
std::string RdmaTransport::summary() const { return "unavailable"; }

}  // namespace maya::ds4::part

#else  // defined(__linux__)

#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstddef>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>

namespace maya::ds4::part {

namespace {

// ---- Minimal rdma-core v64.0 ABI definitions (copied verbatim from libibverbs/verbs.h) ----

enum IbvPortState : int {
    kIbvPortNop = 0,
    kIbvPortDown = 1,
    kIbvPortInit = 2,
    kIbvPortArmed = 3,
    kIbvPortActive = 4,
    kIbvPortActiveDefer = 5,
};

enum IbvLinkLayer : uint8_t {
    kIbvLinkLayerUnspecified = 0,
    kIbvLinkLayerInfiniband = 1,
    kIbvLinkLayerEthernet = 2,
};

enum IbvMtu : int {
    kIbvMtu256 = 1,
    kIbvMtu512 = 2,
    kIbvMtu1024 = 3,
    kIbvMtu2048 = 4,
    kIbvMtu4096 = 5,
};

enum IbvMigState : int {
    kIbvMigMigrated = 0,
    kIbvMigRearm = 1,
    kIbvMigArmed = 2,
};

enum IbvWcStatus : int {
    kIbvWcSuccess = 0,
};

enum IbvWcOpcode : int {
    kIbvWcSend = 0,
    kIbvWcRdmaWrite = 1,
    kIbvWcRecv = 1 << 7,
    kIbvWcRecvRdmaWithImm = (1 << 7) + 1,
};

enum IbvWcFlags : unsigned int {
    kIbvWcGrh = 1u << 0,
    kIbvWcWithImm = 1u << 1,
};

enum IbvAccessFlags : unsigned int {
    kIbvAccessLocalWrite = 1u << 0,
    kIbvAccessRemoteWrite = 1u << 1,
    kIbvAccessRemoteRead = 1u << 2,
};

enum IbvQpType : int {
    kIbvQptRc = 2,
};

enum IbvQpState : int {
    kIbvQpsReset = 0,
    kIbvQpsInit = 1,
    kIbvQpsRtr = 2,
    kIbvQpsRts = 3,
};

enum IbvQpAttrMask : int {
    kIbvQpState = 1 << 0,
    kIbvQpAccessFlags = 1 << 3,
    kIbvQpPkeyIndex = 1 << 4,
    kIbvQpPort = 1 << 5,
    kIbvQpAv = 1 << 7,
    kIbvQpPathMtu = 1 << 8,
    kIbvQpTimeout = 1 << 9,
    kIbvQpRetryCnt = 1 << 10,
    kIbvQpRnrRetry = 1 << 11,
    kIbvQpRqPsn = 1 << 12,
    kIbvQpMaxQpRdAtomic = 1 << 13,
    kIbvQpMinRnrTimer = 1 << 15,
    kIbvQpSqPsn = 1 << 16,
    kIbvQpMaxDestRdAtomic = 1 << 17,
    kIbvQpDestQpn = 1 << 20,
};

enum IbvWrOpcode : int {
    kIbvWrRdmaWrite = 0,
    kIbvWrRdmaWriteWithImm = 1,
};

enum IbvSendFlags : unsigned int {
    kIbvSendFence = 1u << 0,
    kIbvSendSignaled = 1u << 1,
    kIbvSendSolicited = 1u << 2,
    kIbvSendInline = 1u << 3,
};

struct IbvDevice;
struct IbvContext;
struct IbvPd;
struct IbvSrq;
struct IbvAh;
struct IbvMw;
struct IbvMwBind;
struct IbvDeviceAttr;
struct IbvCq;
struct IbvQp;
enum IbvMwType : int { kIbvMwType1 = 1 };

union IbvGid {
    uint8_t raw[16];
    struct {
        uint64_t subnet_prefix;
        uint64_t interface_id;
    } global;
};

struct IbvPortAttr {
    IbvPortState state;
    IbvMtu max_mtu;
    IbvMtu active_mtu;
    int gid_tbl_len;
    uint32_t port_cap_flags;
    uint32_t max_msg_sz;
    uint32_t bad_pkey_cntr;
    uint32_t qkey_viol_cntr;
    uint16_t pkey_tbl_len;
    uint16_t lid;
    uint16_t sm_lid;
    uint8_t lmc;
    uint8_t max_vl_num;
    uint8_t sm_sl;
    uint8_t subnet_timeout;
    uint8_t init_type_reply;
    uint8_t active_width;
    uint8_t active_speed;
    uint8_t phys_state;
    uint8_t link_layer;
    uint8_t flags;
};

struct IbvWc {
    uint64_t wr_id;
    IbvWcStatus status;
    IbvWcOpcode opcode;
    uint32_t vendor_err;
    uint32_t byte_len;
    union {
        uint32_t imm_data;
        uint32_t invalidated_rkey;
    };
    uint32_t qp_num;
    uint32_t src_qp;
    unsigned int wc_flags;
    uint16_t pkey_index;
    uint16_t slid;
    uint8_t sl;
    uint8_t dlid_path_bits;
};

struct IbvMr {
    IbvContext* context;
    IbvPd* pd;
    void* addr;
    size_t length;
    uint32_t handle;
    uint32_t lkey;
    uint32_t rkey;
};

struct IbvMwBindInfo {
    IbvMr* mr;
    uint64_t addr;
    uint64_t length;
    unsigned int mw_access_flags;
};

struct IbvGlobalRoute {
    IbvGid dgid;
    uint32_t flow_label;
    uint8_t sgid_index;
    uint8_t hop_limit;
    uint8_t traffic_class;
};

struct IbvAhAttr {
    IbvGlobalRoute grh;
    uint16_t dlid;
    uint8_t sl;
    uint8_t src_path_bits;
    uint8_t static_rate;
    uint8_t is_global;
    uint8_t port_num;
};

struct IbvQpCap {
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
};

struct IbvQpInitAttr {
    void* qp_context;
    IbvCq* send_cq;
    IbvCq* recv_cq;
    IbvSrq* srq;
    IbvQpCap cap;
    IbvQpType qp_type;
    int sq_sig_all;
};

struct IbvQpAttr {
    IbvQpState qp_state;
    IbvQpState cur_qp_state;
    IbvMtu path_mtu;
    IbvMigState path_mig_state;
    uint32_t qkey;
    uint32_t rq_psn;
    uint32_t sq_psn;
    uint32_t dest_qp_num;
    unsigned int qp_access_flags;
    IbvQpCap cap;
    IbvAhAttr ah_attr;
    IbvAhAttr alt_ah_attr;
    uint16_t pkey_index;
    uint16_t alt_pkey_index;
    uint8_t en_sqd_async_notify;
    uint8_t sq_draining;
    uint8_t max_rd_atomic;
    uint8_t max_dest_rd_atomic;
    uint8_t min_rnr_timer;
    uint8_t port_num;
    uint8_t timeout;
    uint8_t retry_cnt;
    uint8_t rnr_retry;
    uint8_t alt_port_num;
    uint8_t alt_timeout;
    uint32_t rate_limit;
};

struct IbvSge {
    uint64_t addr;
    uint32_t length;
    uint32_t lkey;
};

struct IbvSendWr {
    uint64_t wr_id;
    IbvSendWr* next;
    IbvSge* sg_list;
    int num_sge;
    IbvWrOpcode opcode;
    unsigned int send_flags;
    union {
        uint32_t imm_data;
        uint32_t invalidate_rkey;
    };
    union {
        struct {
            uint64_t remote_addr;
            uint32_t rkey;
        } rdma;
        struct {
            uint64_t remote_addr;
            uint64_t compare_add;
            uint64_t swap;
            uint32_t rkey;
        } atomic;
        struct {
            IbvAh* ah;
            uint32_t remote_qpn;
            uint32_t remote_qkey;
        } ud;
    } wr;
    union {
        struct {
            uint32_t remote_srqn;
        } xrc;
    } qp_type;
    union {
        struct {
            IbvMw* mw;
            uint32_t rkey;
            IbvMwBindInfo bind_info;
        } bind_mw;
        struct {
            void* hdr;
            uint16_t hdr_sz;
            uint16_t mss;
        } tso;
    };
};

struct IbvRecvWr {
    uint64_t wr_id;
    IbvRecvWr* next;
    IbvSge* sg_list;
    int num_sge;
};

struct IbvCompChannel {
    IbvContext* context;
    int fd;
    int refcnt;
};

struct IbvQp {
    IbvContext* context;
    void* qp_context;
    IbvPd* pd;
    IbvCq* send_cq;
    IbvCq* recv_cq;
    IbvSrq* srq;
    uint32_t handle;
    uint32_t qp_num;
    IbvQpState state;
    IbvQpType qp_type;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    uint32_t events_completed;
};

struct IbvCq {
    IbvContext* context;
    IbvCompChannel* channel;
    void* cq_context;
    uint32_t handle;
    int cqe;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    uint32_t comp_events_completed;
    uint32_t async_events_completed;
};

struct IbvContextOps {
    int (*_compat_query_device)(IbvContext*, IbvDeviceAttr*);
    int (*_compat_query_port)(IbvContext*, uint8_t, IbvPortAttr*);
    void* (*_compat_alloc_pd)(void);
    void* (*_compat_dealloc_pd)(void);
    void* (*_compat_reg_mr)(void);
    void* (*_compat_rereg_mr)(void);
    void* (*_compat_dereg_mr)(void);
    IbvMw* (*alloc_mw)(IbvPd*, IbvMwType);
    int (*bind_mw)(IbvQp*, IbvMw*, IbvMwBind*);
    int (*dealloc_mw)(IbvMw*);
    void* (*_compat_create_cq)(void);
    int (*poll_cq)(IbvCq*, int, IbvWc*);
    int (*req_notify_cq)(IbvCq*, int);
    void* (*_compat_cq_event)(void);
    void* (*_compat_resize_cq)(void);
    void* (*_compat_destroy_cq)(void);
    void* (*_compat_create_srq)(void);
    void* (*_compat_modify_srq)(void);
    void* (*_compat_query_srq)(void);
    void* (*_compat_destroy_srq)(void);
    int (*post_srq_recv)(IbvSrq*, IbvRecvWr*, IbvRecvWr**);
    void* (*_compat_create_qp)(void);
    void* (*_compat_query_qp)(void);
    void* (*_compat_modify_qp)(void);
    void* (*_compat_destroy_qp)(void);
    int (*post_send)(IbvQp*, IbvSendWr*, IbvSendWr**);
    int (*post_recv)(IbvQp*, IbvRecvWr*, IbvRecvWr**);
    void* (*_compat_create_ah)(void);
    void* (*_compat_destroy_ah)(void);
    void* (*_compat_attach_mcast)(void);
    void* (*_compat_detach_mcast)(void);
    void* (*_compat_async_event)(void);
};

struct IbvContext {
    IbvDevice* device;
    IbvContextOps ops;
    int cmd_fd;
    int async_fd;
    int num_comp_vectors;
    pthread_mutex_t mutex;
    void* abi_compat;
};

#if defined(__x86_64__) && defined(__GLIBC__)
static_assert(sizeof(IbvPortAttr) == 0x30, "IbvPortAttr compat size mismatch");
static_assert(offsetof(IbvQp, state) == 0x38, "IbvQp::state offset mismatch");
static_assert(offsetof(IbvCompChannel, fd) == 0x08, "IbvCompChannel::fd offset mismatch");
static_assert(offsetof(IbvCq, mutex) == 0x20, "IbvCq::mutex offset mismatch");
static_assert(offsetof(IbvCq, cond) == 0x48, "IbvCq::cond offset mismatch");
static_assert(offsetof(IbvCq, comp_events_completed) == 0x78,
              "IbvCq::comp_events_completed offset mismatch");
#endif
static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t), "atomic<uint64_t> size mismatch");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "atomic<uint64_t> must be lock-free");

// ---- Dynamic libibverbs.so.1 table ----

struct IbvApi {
    void* handle = nullptr;
    IbvDevice** (*get_device_list)(int* num_devices) = nullptr;
    void (*free_device_list)(IbvDevice** list) = nullptr;
    const char* (*get_device_name)(IbvDevice* dev) = nullptr;
    IbvContext* (*open_device)(IbvDevice* dev) = nullptr;
    int (*close_device)(IbvContext* ctx) = nullptr;
    IbvPd* (*alloc_pd)(IbvContext* ctx) = nullptr;
    int (*dealloc_pd)(IbvPd* pd) = nullptr;
    IbvCompChannel* (*create_comp_channel)(IbvContext* ctx) = nullptr;
    int (*destroy_comp_channel)(IbvCompChannel* ch) = nullptr;
    IbvCq* (*create_cq)(IbvContext* ctx, int cqe, void* cq_ctx, IbvCompChannel* ch, int comp_vec) = nullptr;
    int (*destroy_cq)(IbvCq* cq) = nullptr;
    int (*get_cq_event)(IbvCompChannel* ch, IbvCq** cq, void** cq_ctx) = nullptr;
    void (*ack_cq_events)(IbvCq* cq, unsigned int nevents) = nullptr;
    IbvQp* (*create_qp)(IbvPd* pd, IbvQpInitAttr* attr) = nullptr;
    int (*modify_qp)(IbvQp* qp, IbvQpAttr* attr, int attr_mask) = nullptr;
    int (*destroy_qp)(IbvQp* qp) = nullptr;
    IbvMr* (*reg_mr)(IbvPd* pd, void* addr, size_t length, int access) = nullptr;
    int (*dereg_mr)(IbvMr* mr) = nullptr;
    int (*query_port)(IbvContext* ctx, uint8_t port_num, IbvPortAttr* attr) = nullptr;
    int (*query_gid)(IbvContext* ctx, uint8_t port_num, int index, IbvGid* gid) = nullptr;
    const char* (*wc_status_str)(IbvWcStatus status) = nullptr;

    std::mutex mu;
    bool tried = false;
    bool ok = false;
    std::string load_err;

    bool ensure(std::string& err) {
        std::lock_guard<std::mutex> lk(mu);
        if (tried) {
            if (!ok) err = load_err;
            return ok;
        }
        tried = true;
        handle = ::dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            const char* e = ::dlerror();
            load_err = std::string("dlopen(libibverbs.so.1) failed: ") + (e ? e : "unknown");
            err = load_err;
            return false;
        }
        auto load_sym = [&](auto& fn, const char* sym) -> bool {
            void* p = ::dlsym(handle, sym);
            if (!p) {
                load_err = std::string("dlsym(") + sym + ") failed in libibverbs.so.1";
                return false;
            }
            std::memcpy(&fn, &p, sizeof(fn));
            return true;
        };
        const bool all_ok =
            load_sym(get_device_list, "ibv_get_device_list") &&
            load_sym(free_device_list, "ibv_free_device_list") &&
            load_sym(get_device_name, "ibv_get_device_name") &&
            load_sym(open_device, "ibv_open_device") &&
            load_sym(close_device, "ibv_close_device") &&
            load_sym(alloc_pd, "ibv_alloc_pd") &&
            load_sym(dealloc_pd, "ibv_dealloc_pd") &&
            load_sym(create_comp_channel, "ibv_create_comp_channel") &&
            load_sym(destroy_comp_channel, "ibv_destroy_comp_channel") &&
            load_sym(create_cq, "ibv_create_cq") &&
            load_sym(destroy_cq, "ibv_destroy_cq") &&
            load_sym(get_cq_event, "ibv_get_cq_event") &&
            load_sym(ack_cq_events, "ibv_ack_cq_events") &&
            load_sym(create_qp, "ibv_create_qp") &&
            load_sym(modify_qp, "ibv_modify_qp") &&
            load_sym(destroy_qp, "ibv_destroy_qp") &&
            load_sym(reg_mr, "ibv_reg_mr") &&
            load_sym(dereg_mr, "ibv_dereg_mr") &&
            load_sym(query_port, "ibv_query_port") &&
            load_sym(query_gid, "ibv_query_gid") &&
            load_sym(wc_status_str, "ibv_wc_status_str");
        if (!all_ok) {
            err = load_err;
            return false;
        }
        ok = true;
        return true;
    }
};

IbvApi& ibv_api() {
    static IbvApi api;
    return api;
}

inline int ibv_poll_cq_inline(IbvCq* cq, int n, IbvWc* wc) {
    return cq->context->ops.poll_cq(cq, n, wc);
}
inline int ibv_req_notify_cq_inline(IbvCq* cq, int solicited_only) {
    return cq->context->ops.req_notify_cq(cq, solicited_only);
}
inline int ibv_post_send_inline(IbvQp* qp, IbvSendWr* wr, IbvSendWr** bad) {
    return qp->context->ops.post_send(qp, wr, bad);
}
inline int ibv_post_recv_inline(IbvQp* qp, IbvRecvWr* wr, IbvRecvWr** bad) {
    return qp->context->ops.post_recv(qp, wr, bad);
}

// Immediate data encoding for RDMA_WRITE_WITH_IMM (host byte order before htonl).
constexpr uint32_t kImmLenMask = 0x00FFFFFFu;
constexpr uint32_t kImmFirst = 1u << 24;
constexpr uint32_t kImmLast = 1u << 25;
constexpr uint64_t kMaxFrameLen = (uint64_t) 8 << 30;

std::string read_small_file(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) return {};
    std::string s;
    std::getline(f, s);
    while (!s.empty() && std::isspace((unsigned char) s.back())) s.pop_back();
    return s;
}

bool is_ipv4_mapped_gid(const uint8_t gid[16], uint32_t& ipv4_net) {
    static const uint8_t kPrefix[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    if (std::memcmp(gid, kPrefix, 12) != 0) return false;
    std::memcpy(&ipv4_net, gid + 12, 4);
    return true;
}

bool is_zero_gid(const uint8_t gid[16]) {
    for (int i = 0; i < 16; ++i)
        if (gid[i] != 0) return false;
    return true;
}

bool find_rocev2_gid(const std::string& dev_name, IbvApi& api, IbvContext* ctx,
                     int gid_tbl_len, const char* env_gid_idx, const char* env_ip,
                     int& out_idx, IbvGid& out_gid, std::string& err) {
    if (env_gid_idx && *env_gid_idx) {
        char* end = nullptr;
        long idx = std::strtol(env_gid_idx, &end, 10);
        if (end == env_gid_idx || idx < 0 || idx >= gid_tbl_len) {
            err = "invalid MAYA_POOL_RDMA_GID_IDX=" + std::string(env_gid_idx);
            return false;
        }
        IbvGid g{};
        if (api.query_gid(ctx, 1, (int) idx, &g) != 0 || is_zero_gid(g.raw)) {
            err = "failed to query GID index " + std::to_string(idx) + " on " + dev_name;
            return false;
        }
        out_idx = (int) idx;
        out_gid = g;
        return true;
    }

    uint32_t want_ip = 0;
    bool have_want_ip = false;
    if (env_ip && *env_ip) {
        in_addr a{};
        if (::inet_pton(AF_INET, env_ip, &a) == 1) {
            want_ip = a.s_addr;
            have_want_ip = true;
        }
    }

    const std::string base = "/sys/class/infiniband/" + dev_name + "/ports/1/gid_attrs/types";
    int best_idx = -1;
    int best_rank = -1;
    IbvGid best_gid{};
    const int limit = std::min(gid_tbl_len, 256);
    for (int i = 0; i < limit; ++i) {
        const std::string t = read_small_file(base + "/" + std::to_string(i));
        if (t != "RoCE v2") continue;
        IbvGid g{};
        if (api.query_gid(ctx, 1, i, &g) != 0 || is_zero_gid(g.raw)) continue;
        uint32_t ip_net = 0;
        int rank = 1;  // link-local RoCE v2
        if (is_ipv4_mapped_gid(g.raw, ip_net)) {
            const uint32_t ip_host = ntohl(ip_net);
            if ((ip_host >> 24) == 127) continue;  // skip loopback
            rank = 2;
            if (have_want_ip && ip_net == want_ip) rank = 3;
        }
        if (rank > best_rank) {
            best_rank = rank;
            best_idx = i;
            best_gid = g;
        }
    }
    if (best_idx < 0) {
        err = "no RoCE v2 GID found on " + dev_name + "/1";
        return false;
    }
    if (have_want_ip && best_rank < 3) {
        err = "MAYA_POOL_RDMA_IP=" + std::string(env_ip) + " not found in RoCE v2 GIDs on " + dev_name;
        return false;
    }
    out_idx = best_idx;
    out_gid = best_gid;
    return true;
}

uint64_t read_available_memlock_bytes() {
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return 8ull * 1024ull * 1024ull;
    if (rl.rlim_cur == RLIM_INFINITY) return 64ull * 1024ull * 1024ull * 1024ull;

    uint64_t locked_bytes = 0;
    uint64_t pinned_bytes = 0;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmLck:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kb = 0;
            if (iss >> kb) locked_bytes = kb * 1024ull;
        } else if (line.rfind("VmPin:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kb = 0;
            if (iss >> kb) pinned_bytes = kb * 1024ull;
        }
    }
    const uint64_t used = locked_bytes + pinned_bytes;
    return rl.rlim_cur > used ? (rl.rlim_cur - used) : 0ull;
}

uint32_t random_psn() {
    static thread_local std::mt19937 rng{std::random_device{}()};
    return rng() & 0x00FFFFFFu;
}

int mtu_to_bytes(uint32_t mtu) {
    switch (mtu) {
    case kIbvMtu256: return 256;
    case kIbvMtu512: return 512;
    case kIbvMtu1024: return 1024;
    case kIbvMtu2048: return 2048;
    case kIbvMtu4096: return 4096;
    default: return 0;
    }
}

bool set_nonblock(int fd, std::string& err) {
    int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0 || ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
        err = "fcntl(O_NONBLOCK) failed (errno " + std::to_string(errno) + ")";
        return false;
    }
    return true;
}

bool tcp_peer_dead(int tcp_fd, bool& check_pollin) {
    if (tcp_fd < 0) return false;
    short ev = POLLHUP | POLLERR;
#if defined(POLLRDHUP)
    ev |= POLLRDHUP;
#endif
    if (check_pollin) ev |= POLLIN;
    pollfd p{tcp_fd, ev, 0};
    int r = ::poll(&p, 1, 0);
    if (r <= 0) return false;
    if ((p.revents & (POLLHUP | POLLERR
#if defined(POLLRDHUP)
                      | POLLRDHUP
#endif
                      )) != 0) {
        return true;
    }
    if (check_pollin && (p.revents & POLLIN) != 0) {
        char c = 0;
        ssize_t n = ::recv(tcp_fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) return true;
        if (n > 0) check_pollin = false;  // unexpected data; stop spinning on POLLIN
    }
    return false;
}

}  // namespace

struct RdmaTransport::Impl {
    IbvApi* api = nullptr;
    IbvContext* ctx = nullptr;
    IbvPd* pd = nullptr;
    IbvCompChannel* rx_ch = nullptr;
    IbvCq* tx_cq = nullptr;
    IbvCq* rx_cq = nullptr;
    IbvCq* rx_cred_cq = nullptr;
    IbvQp* tx_qp = nullptr;
    IbvQp* rx_qp = nullptr;

    uint8_t* tx_buf = nullptr;
    uint8_t* rx_buf = nullptr;
    uint8_t* cred_buf = nullptr;
    size_t tx_buf_bytes = 0;
    size_t rx_buf_bytes = 0;
    size_t cred_buf_bytes = 0;

    IbvMr* tx_mr = nullptr;
    IbvMr* rx_mr = nullptr;
    IbvMr* cred_mr = nullptr;

    int wake_pipe[2] = {-1, -1};
    int tcp_fd = -1;
    std::atomic<bool> wake_sent{false};

    std::string dev_name;
    int gid_idx = -1;
    IbvGid local_gid{};
    uint32_t local_mtu = 0;
    uint32_t neg_mtu = 0;
    uint32_t tx_psn = 0;
    uint32_t rx_psn = 0;
    uint32_t tx_max_inline = 0;
    uint32_t rx_max_inline = 0;

    uint32_t tx_n_slots = 0;
    uint32_t tx_slot_bytes = 0;
    uint32_t tx_max_wr = 0;
    uint32_t rx_n_slots = 0;
    uint32_t rx_slot_bytes = 0;
    uint32_t local_max_msg_sz = 0;

    // Peer parameters (populated by connect_peer).
    uint64_t remote_rx_addr = 0;
    uint32_t remote_rx_rkey = 0;
    uint32_t remote_rx_slot_bytes = 0;
    uint32_t remote_rx_n_slots = 0;
    uint64_t remote_cred_addr = 0;
    uint32_t remote_cred_rkey = 0;
    uint32_t chunk_max = 0;

    // Zero-copy bulk kChunk MR state (optional; negotiated via kRdmaBulkSetup).
    std::vector<IbvMr*> local_bulk_mrs[2];
    uint64_t local_bulk_addr[2] = {};
    size_t local_bulk_slot_bytes = 0;
    size_t local_bulk_seg_bytes = 0;
    uint64_t remote_bulk_addr[2] = {};
    std::vector<uint32_t> remote_bulk_rkeys[2];
    bool bulk_ready = false;

    // Tuning
    uint32_t spin_us = 100;
    uint8_t traffic_class = 0;

    // TX state (used only by sender thread)
    uint64_t tx_wr_posted = 0;
    uint64_t tx_wr_completed = 0;
    uint64_t tx_ring_seq = 0;
    uint64_t tx_ring_completed = 0;
    uint64_t tx_bulk_wr_posted = 0;
    uint64_t tx_bulk_wr_completed = 0;
    bool tx_check_pollin = true;

    // RX state (used only by receiver thread)
    uint64_t rx_consumed = 0;
    uint64_t last_cred_sent = 0;
    std::mutex cred_mu;
    uint32_t cred_unsignaled = 0;
    uint32_t cred_signaled_pending = 0;
    uint64_t next_recv_wr_id = 1;
    bool rx_check_pollin = true;

    std::atomic<uint64_t>* peer_rx_consumed() const {
        return reinterpret_cast<std::atomic<uint64_t>*>(cred_buf);
    }
    uint64_t* local_cred_src() const {
        return reinterpret_cast<uint64_t*>(cred_buf + 64);
    }
    std::atomic<uint64_t>* peer_bulk_free(int slot) const {
        return reinterpret_cast<std::atomic<uint64_t>*>(cred_buf + 128 + (size_t) (slot & 1) * 8);
    }
    uint64_t* local_bulk_free_src(int slot) const {
        return reinterpret_cast<uint64_t*>(cred_buf + 192 + (size_t) (slot & 1) * 8);
    }

    void clear_bulk_mrs() {
        if (api && api->ok) {
            for (int s = 0; s < 2; ++s) {
                for (IbvMr* m : local_bulk_mrs[s])
                    if (m) api->dereg_mr(m);
                local_bulk_mrs[s].clear();
                local_bulk_addr[s] = 0;
                remote_bulk_addr[s] = 0;
                remote_bulk_rkeys[s].clear();
            }
        } else {
            for (int s = 0; s < 2; ++s) {
                local_bulk_mrs[s].clear();
                local_bulk_addr[s] = 0;
                remote_bulk_addr[s] = 0;
                remote_bulk_rkeys[s].clear();
            }
        }
        local_bulk_slot_bytes = 0;
        local_bulk_seg_bytes = 0;
        bulk_ready = false;
    }

    ~Impl() {
        clear_bulk_mrs();
        if (api && api->ok) {
            if (tx_qp) api->destroy_qp(tx_qp);
            if (rx_qp) api->destroy_qp(rx_qp);
            if (tx_cq) api->destroy_cq(tx_cq);
            if (rx_cq) api->destroy_cq(rx_cq);
            if (rx_cred_cq) api->destroy_cq(rx_cred_cq);
            if (rx_ch) api->destroy_comp_channel(rx_ch);
            if (tx_mr) api->dereg_mr(tx_mr);
            if (rx_mr) api->dereg_mr(rx_mr);
            if (cred_mr) api->dereg_mr(cred_mr);
            if (pd) api->dealloc_pd(pd);
            if (ctx) api->close_device(ctx);
        }
        std::free(tx_buf);
        std::free(rx_buf);
        std::free(cred_buf);
        if (wake_pipe[0] >= 0) ::close(wake_pipe[0]);
        if (wake_pipe[1] >= 0) ::close(wake_pipe[1]);
    }

    bool post_one_empty_recv(std::string& err) {
        IbvRecvWr wr{};
        wr.wr_id = next_recv_wr_id++;
        wr.next = nullptr;
        wr.sg_list = nullptr;
        wr.num_sge = 0;
        IbvRecvWr* bad = nullptr;
        const int rc = ibv_post_recv_inline(rx_qp, &wr, &bad);
        if (rc != 0) {
            err = "ibv_post_recv failed (" + std::to_string(rc) + ")";
            return false;
        }
        return true;
    }

    bool drain_tx_cq(std::string& err) {
        IbvWc wc[16];
        for (;;) {
            const int n = ibv_poll_cq_inline(tx_cq, 16, wc);
            if (n < 0) {
                err = "tx ibv_poll_cq failed";
                return false;
            }
            if (n == 0) return true;
            for (int i = 0; i < n; ++i) {
                if (wc[i].status != kIbvWcSuccess) {
                    const char* st = api->wc_status_str(wc[i].status);
                    err = std::string("RDMA tx failed: ") + (st ? st : std::to_string((int) wc[i].status)) +
                          " (vendor_err=" + std::to_string(wc[i].vendor_err) + ")";
                    return false;
                }
                ++tx_wr_completed;
                if ((wc[i].wr_id & (1ull << 63)) != 0) ++tx_bulk_wr_completed;
                else ++tx_ring_completed;
            }
        }
    }

    bool drain_cred_cq(bool wait_one, const std::atomic<bool>& closed, std::string& err) {
        for (;;) {
            IbvWc wc[8];
            const int n = ibv_poll_cq_inline(rx_cred_cq, 8, wc);
            if (n < 0) {
                err = "credit ibv_poll_cq failed";
                return false;
            }
            for (int i = 0; i < n; ++i) {
                if (wc[i].status != kIbvWcSuccess) {
                    const char* st = api->wc_status_str(wc[i].status);
                    err = std::string("RDMA credit write failed: ") + (st ? st : std::to_string((int) wc[i].status));
                    return false;
                }
                if (cred_signaled_pending > 0) --cred_signaled_pending;
            }
            if (n > 0) wait_one = false;
            if (!wait_one) return true;
            if (closed.load(std::memory_order_acquire)) {
                err = "the link closed";
                return false;
            }
            std::this_thread::yield();
        }
    }

    bool send_cred_u64(uint64_t* local_src, uint64_t remote_off, uint64_t val,
                       const std::atomic<bool>& closed, std::string& err) {
        std::lock_guard<std::mutex> lk(cred_mu);
        if (!drain_cred_cq(cred_signaled_pending >= 2, closed, err)) return false;
        *local_src = val;
        const bool sig = (cred_unsignaled >= 15);
        IbvSge sge{};
        sge.addr = (uintptr_t) local_src;
        sge.length = sizeof(uint64_t);
        sge.lkey = cred_mr->lkey;

        IbvSendWr wr{};
        wr.wr_id = val;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = kIbvWrRdmaWrite;
        wr.send_flags = (rx_max_inline >= sizeof(uint64_t) ? kIbvSendInline : 0u) | (sig ? kIbvSendSignaled : 0u);
        wr.wr.rdma.remote_addr = remote_cred_addr + remote_off;
        wr.wr.rdma.rkey = remote_cred_rkey;

        IbvSendWr* bad = nullptr;
        const int rc = ibv_post_send_inline(rx_qp, &wr, &bad);
        if (rc != 0) {
            err = "RDMA credit ibv_post_send failed (" + std::to_string(rc) + ")";
            return false;
        }
        if (sig) {
            cred_unsignaled = 0;
            ++cred_signaled_pending;
        } else {
            ++cred_unsignaled;
        }
        return true;
    }

    bool send_credit(uint64_t val, const std::atomic<bool>& closed, std::string& err) {
        if (!send_cred_u64(local_cred_src(), 0, val, closed, err)) return false;
        last_cred_sent = val;
        return true;
    }

    bool send_bulk_credit(int slot, uint64_t val, const std::atomic<bool>& closed, std::string& err) {
        const int sl = slot & 1;
        return send_cred_u64(local_bulk_free_src(sl), 128ull + (uint64_t) sl * 8ull, val, closed, err);
    }

    bool modify_qp_to_init(IbvQp* qp, std::string& err) {
        IbvQpAttr attr{};
        attr.qp_state = kIbvQpsInit;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = kIbvAccessRemoteWrite;
        const int mask = kIbvQpState | kIbvQpPkeyIndex | kIbvQpPort | kIbvQpAccessFlags;
        const int rc = api->modify_qp(qp, &attr, mask);
        if (rc != 0) {
            err = "ibv_modify_qp(INIT) failed (" + std::to_string(rc) + ")";
            return false;
        }
        return true;
    }

    bool modify_qp_to_rtr_rts(IbvQp* qp, uint32_t local_psn, uint32_t dest_qpn, uint32_t dest_psn,
                              const uint8_t dgid[16], uint32_t mtu, std::string& err) {
        IbvQpAttr rtr{};
        rtr.qp_state = kIbvQpsRtr;
        rtr.path_mtu = (IbvMtu) mtu;
        rtr.dest_qp_num = dest_qpn;
        rtr.rq_psn = dest_psn;
        rtr.max_dest_rd_atomic = 1;
        rtr.min_rnr_timer = 12;
        rtr.ah_attr.is_global = 1;
        std::memcpy(rtr.ah_attr.grh.dgid.raw, dgid, 16);
        rtr.ah_attr.grh.flow_label = 0;
        rtr.ah_attr.grh.sgid_index = (uint8_t) gid_idx;
        rtr.ah_attr.grh.hop_limit = 64;
        rtr.ah_attr.grh.traffic_class = traffic_class;
        rtr.ah_attr.dlid = 0;
        rtr.ah_attr.sl = 0;
        rtr.ah_attr.src_path_bits = 0;
        rtr.ah_attr.port_num = 1;
        const int rtr_mask = kIbvQpState | kIbvQpAv | kIbvQpPathMtu | kIbvQpDestQpn |
                             kIbvQpRqPsn | kIbvQpMaxDestRdAtomic | kIbvQpMinRnrTimer;
        int rc = api->modify_qp(qp, &rtr, rtr_mask);
        if (rc != 0) {
            err = "ibv_modify_qp(RTR) failed (" + std::to_string(rc) + ")";
            return false;
        }

        IbvQpAttr rts{};
        rts.qp_state = kIbvQpsRts;
        rts.timeout = 14;
        rts.retry_cnt = 7;
        rts.rnr_retry = 7;
        rts.sq_psn = local_psn;
        rts.max_rd_atomic = 1;
        const int rts_mask = kIbvQpState | kIbvQpTimeout | kIbvQpRetryCnt |
                             kIbvQpRnrRetry | kIbvQpSqPsn | kIbvQpMaxQpRdAtomic;
        rc = api->modify_qp(qp, &rts, rts_mask);
        if (rc != 0) {
            err = "ibv_modify_qp(RTS) failed (" + std::to_string(rc) + ")";
            return false;
        }
        return true;
    }

    IbvQp* create_qp_with_inline_fallback(IbvCq* send_cq, IbvCq* recv_cq, uint32_t max_send_wr,
                                          uint32_t max_recv_wr, const uint32_t* tries, size_t ntries,
                                          uint32_t& got_inline, std::string& err) {
        for (size_t i = 0; i < ntries; ++i) {
            IbvQpInitAttr qa{};
            qa.send_cq = send_cq;
            qa.recv_cq = recv_cq;
            qa.qp_type = kIbvQptRc;
            qa.cap.max_send_wr = max_send_wr;
            qa.cap.max_recv_wr = max_recv_wr;
            qa.cap.max_send_sge = 1;
            qa.cap.max_recv_sge = 1;
            qa.cap.max_inline_data = tries[i];
            qa.sq_sig_all = 0;
            IbvQp* qp = api->create_qp(pd, &qa);
            if (qp) {
                got_inline = qa.cap.max_inline_data;
                return qp;
            }
        }
        err = "ibv_create_qp failed (errno " + std::to_string(errno) + ")";
        return nullptr;
    }
};

RdmaTransport::RdmaTransport() = default;
RdmaTransport::~RdmaTransport() { shutdown(); }

bool RdmaTransport::library_available(std::string& err) {
    return ibv_api().ensure(err);
}

void RdmaTransport::shutdown() {
    closed_.store(true, std::memory_order_release);
    if (impl_ && impl_->wake_pipe[1] >= 0) {
        bool expected = false;
        if (impl_->wake_sent.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            uint8_t b = 1;
            ssize_t r = ::write(impl_->wake_pipe[1], &b, 1);
            (void) r;
        }
    }
}

std::string RdmaTransport::summary() const {
    if (!impl_) return "uninitialized";
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s gid=%d mtu=%d tx=%ux%uKB rx=%ux%uKB",
                  impl_->dev_name.c_str(), impl_->gid_idx,
                  mtu_to_bytes(impl_->neg_mtu ? impl_->neg_mtu : impl_->local_mtu),
                  impl_->tx_n_slots, impl_->tx_slot_bytes >> 10,
                  impl_->rx_n_slots, impl_->rx_slot_bytes >> 10);
    return buf;
}

bool RdmaTransport::init_local(bool is_front, int tcp_fd, std::string& err) {
    if (ready_) {
        err = "RDMA transport already initialized";
        return false;
    }
    IbvApi& api = ibv_api();
    if (!api.ensure(err)) return false;

    auto im = std::make_unique<Impl>();
    im->api = &api;
    im->tcp_fd = tcp_fd;
    if (const char* sp = std::getenv("MAYA_POOL_RDMA_SPIN_US"); sp && *sp) {
        im->spin_us = std::min<uint32_t>(5000u, parse_u32_env("MAYA_POOL_RDMA_SPIN_US"));
    }
    im->traffic_class = (uint8_t) std::min<uint32_t>(255u, parse_u32_env("MAYA_POOL_RDMA_TC"));

    if (::pipe2(im->wake_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        err = "pipe2 failed (errno " + std::to_string(errno) + ")";
        return false;
    }

    int ndevs = 0;
    IbvDevice** list = api.get_device_list(&ndevs);
    if (!list || ndevs <= 0) {
        if (list) api.free_device_list(list);
        err = "no RDMA devices available (is ib_uverbs loaded and /dev/infiniband/uverbs* accessible?)";
        return false;
    }

    const char* env_dev = std::getenv("MAYA_POOL_RDMA_DEV");
    const char* env_gid = std::getenv("MAYA_POOL_RDMA_GID_IDX");
    const char* env_ip = std::getenv("MAYA_POOL_RDMA_IP");
    const bool want_specific_dev = env_dev && *env_dev;

    IbvContext* chosen_ctx = nullptr;
    std::string chosen_name;
    IbvPortAttr chosen_pa{};
    int chosen_gid_idx = -1;
    IbvGid chosen_gid{};
    int chosen_rank = -1;
    std::string last_reason = "no active Ethernet RoCEv2 port found";

    for (int i = 0; i < ndevs; ++i) {
        const char* nm = api.get_device_name(list[i]);
        if (!nm) continue;
        if (want_specific_dev && std::strcmp(nm, env_dev) != 0) continue;

        IbvContext* c = api.open_device(list[i]);
        if (!c) {
            last_reason = "open_device(" + std::string(nm) + ") failed (errno " + std::to_string(errno) + ")";
            continue;
        }
        IbvPortAttr pa{};
        if (api.query_port(c, 1, &pa) != 0 || pa.state != kIbvPortActive ||
            pa.link_layer != kIbvLinkLayerEthernet) {
            last_reason = std::string(nm) + "/1 is not an active Ethernet port";
            api.close_device(c);
            continue;
        }
        int gidx = -1;
        IbvGid gid{};
        std::string gerr;
        if (!find_rocev2_gid(nm, api, c, pa.gid_tbl_len, env_gid, env_ip, gidx, gid, gerr)) {
            last_reason = gerr;
            api.close_device(c);
            continue;
        }
        const int rank = (std::strcmp(nm, "mlx5_0") == 0) ? 2 : 1;
        if (rank > chosen_rank) {
            if (chosen_ctx) api.close_device(chosen_ctx);
            chosen_ctx = c;
            chosen_name = nm;
            chosen_pa = pa;
            chosen_gid_idx = gidx;
            chosen_gid = gid;
            chosen_rank = rank;
        } else {
            api.close_device(c);
        }
    }
    api.free_device_list(list);

    if (!chosen_ctx) {
        err = last_reason;
        return false;
    }

    im->ctx = chosen_ctx;
    im->dev_name = chosen_name;
    im->gid_idx = chosen_gid_idx;
    im->local_gid = chosen_gid;
    im->local_mtu = (uint32_t) chosen_pa.active_mtu;
    im->local_max_msg_sz = chosen_pa.max_msg_sz;
    if (im->local_mtu < kIbvMtu256 || im->local_mtu > kIbvMtu4096) {
        err = "unexpected active_mtu=" + std::to_string(im->local_mtu) + " on " + im->dev_name;
        return false;
    }

    const uint64_t avail_memlock = read_available_memlock_bytes();
    const RdmaRingGeometry geo = choose_rdma_ring_geometry(
        is_front, avail_memlock, parse_u32_env("MAYA_POOL_RDMA_SLOT_KB"),
        parse_u32_env("MAYA_POOL_RDMA_SLOTS"));
    im->tx_n_slots = geo.tx_slots;
    im->tx_slot_bytes = geo.tx_slot_bytes;
    im->rx_n_slots = geo.rx_slots;
    im->rx_slot_bytes = geo.rx_slot_bytes;
    im->tx_buf_bytes = (size_t) geo.tx_slots * geo.tx_slot_bytes;
    im->rx_buf_bytes = (size_t) geo.rx_slots * geo.rx_slot_bytes;
    im->cred_buf_bytes = 4096;

    if (::posix_memalign((void**) &im->tx_buf, 4096, im->tx_buf_bytes) != 0 ||
        ::posix_memalign((void**) &im->rx_buf, 4096, im->rx_buf_bytes) != 0 ||
        ::posix_memalign((void**) &im->cred_buf, 4096, im->cred_buf_bytes) != 0) {
        err = "RDMA buffer allocation failed";
        return false;
    }
    std::memset(im->tx_buf, 0, im->tx_buf_bytes);
    std::memset(im->rx_buf, 0, im->rx_buf_bytes);
    std::memset(im->cred_buf, 0, im->cred_buf_bytes);

    im->pd = api.alloc_pd(im->ctx);
    if (!im->pd) {
        err = "ibv_alloc_pd failed (errno " + std::to_string(errno) + ")";
        return false;
    }

    im->tx_mr = api.reg_mr(im->pd, im->tx_buf, im->tx_buf_bytes, kIbvAccessLocalWrite);
    im->rx_mr = api.reg_mr(im->pd, im->rx_buf, im->rx_buf_bytes, kIbvAccessLocalWrite | kIbvAccessRemoteWrite);
    im->cred_mr = api.reg_mr(im->pd, im->cred_buf, im->cred_buf_bytes, kIbvAccessLocalWrite | kIbvAccessRemoteWrite);
    if (!im->tx_mr || !im->rx_mr || !im->cred_mr) {
        err = "ibv_reg_mr failed (errno " + std::to_string(errno) +
              ", avail_memlock=" + std::to_string(avail_memlock) +
              ", requested=" + std::to_string(im->tx_buf_bytes + im->rx_buf_bytes + im->cred_buf_bytes) + ")";
        return false;
    }

    im->rx_ch = api.create_comp_channel(im->ctx);
    if (!im->rx_ch) {
        err = "ibv_create_comp_channel failed (errno " + std::to_string(errno) + ")";
        return false;
    }
    if (!set_nonblock(im->rx_ch->fd, err)) return false;

    im->tx_max_wr = std::max<uint32_t>(im->tx_n_slots + 8u, 64u);
    const int tx_cqe = (int) im->tx_max_wr * 2 + 16;
    const int rx_cqe = (int) im->rx_n_slots * 2 + 16;
    im->tx_cq = api.create_cq(im->ctx, tx_cqe, nullptr, nullptr, 0);
    im->rx_cq = api.create_cq(im->ctx, rx_cqe, nullptr, im->rx_ch, 0);
    im->rx_cred_cq = api.create_cq(im->ctx, 16, nullptr, nullptr, 0);
    if (!im->tx_cq || !im->rx_cq || !im->rx_cred_cq) {
        err = "ibv_create_cq failed (errno " + std::to_string(errno) + ")";
        return false;
    }

    const uint32_t tx_inline_tries[3] = {256u, 64u, 0u};
    const uint32_t rx_inline_tries[2] = {64u, 0u};
    im->tx_qp = im->create_qp_with_inline_fallback(im->tx_cq, im->tx_cq, im->tx_max_wr, 1u,
                                                     tx_inline_tries, 3, im->tx_max_inline, err);
    if (!im->tx_qp) return false;
    im->rx_qp = im->create_qp_with_inline_fallback(im->rx_cred_cq, im->rx_cq, 32u, im->rx_n_slots * 2u + 4u,
                                                     rx_inline_tries, 2, im->rx_max_inline, err);
    if (!im->rx_qp) return false;

    if (!im->modify_qp_to_init(im->tx_qp, err) || !im->modify_qp_to_init(im->rx_qp, err)) return false;

    // Pre-post 2 * rx_n_slots empty receive WRs before peer transitions to RTS.
    for (uint32_t i = 0; i < im->rx_n_slots * 2u; ++i) {
        if (!im->post_one_empty_recv(err)) return false;
    }

    im->tx_psn = random_psn();
    im->rx_psn = random_psn();

    local_ = RdmaBootstrapWire{};
    local_.version = 1;
    local_.tx_qpn = im->tx_qp->qp_num;
    local_.tx_psn = im->tx_psn;
    local_.rx_qpn = im->rx_qp->qp_num;
    local_.rx_psn = im->rx_psn;
    std::memcpy(local_.gid, im->local_gid.raw, 16);
    local_.mtu = im->local_mtu;
    local_.rx_addr = (uint64_t) (uintptr_t) im->rx_buf;
    local_.rx_rkey = im->rx_mr->rkey;
    local_.rx_slot_bytes = im->rx_slot_bytes;
    local_.rx_n_slots = im->rx_n_slots;
    local_.cred_addr = (uint64_t) (uintptr_t) im->cred_buf;
    local_.cred_rkey = im->cred_mr->rkey;

    impl_ = std::move(im);
    return true;
}

bool RdmaTransport::connect_peer(const RdmaBootstrapWire& remote, std::string& err) {
    if (!impl_) {
        err = "RDMA transport not initialized";
        return false;
    }
    const uint32_t mtu = std::min(impl_->local_mtu, remote.mtu);
    if (mtu < kIbvMtu256 || mtu > kIbvMtu4096) {
        err = "invalid negotiated RDMA MTU";
        return false;
    }
    if (!impl_->modify_qp_to_rtr_rts(impl_->tx_qp, impl_->tx_psn, remote.rx_qpn, remote.rx_psn,
                                      remote.gid, mtu, err)) {
        return false;
    }
    if (!impl_->modify_qp_to_rtr_rts(impl_->rx_qp, impl_->rx_psn, remote.tx_qpn, remote.tx_psn,
                                      remote.gid, mtu, err)) {
        return false;
    }
    impl_->neg_mtu = mtu;
    impl_->remote_rx_addr = remote.rx_addr;
    impl_->remote_rx_rkey = remote.rx_rkey;
    impl_->remote_rx_slot_bytes = remote.rx_slot_bytes;
    impl_->remote_rx_n_slots = remote.rx_n_slots;
    impl_->remote_cred_addr = remote.cred_addr;
    impl_->remote_cred_rkey = remote.cred_rkey;
    impl_->chunk_max = std::min({impl_->tx_slot_bytes, remote.rx_slot_bytes, kImmLenMask});
    if (impl_->chunk_max < 16u) {
        err = "RDMA chunk size too small";
        return false;
    }
    ready_ = true;
    return true;
}

uint64_t RdmaTransport::avail_memlock_bytes() const {
    return read_available_memlock_bytes();
}

void RdmaTransport::clear_bulk_slots() {
    if (impl_) impl_->clear_bulk_mrs();
}

bool RdmaTransport::register_bulk_slots(void* slot0, void* slot1, size_t slot_bytes, size_t seg_bytes,
                                        bool remote_write, RdmaBulkReplyWire* out_wire, std::string& err) {
    if (!impl_ || !impl_->pd || !impl_->api || !impl_->api->ok) {
        err = "RDMA transport not ready";
        return false;
    }
    if (!slot0 || !slot1 || slot_bytes == 0 || seg_bytes < 4096u || seg_bytes > (256u << 20)) {
        err = "invalid RDMA bulk slot arguments";
        return false;
    }
    const size_t n_segs = (slot_bytes + seg_bytes - 1u) / seg_bytes;
    if (n_segs == 0 || n_segs > kRdmaBulkMaxSegs) {
        err = "RDMA bulk segment count out of bounds (" + std::to_string(n_segs) + ")";
        return false;
    }
    impl_->clear_bulk_mrs();
    const int access = (int) (kIbvAccessLocalWrite | (remote_write ? kIbvAccessRemoteWrite : 0u));
    void* ptrs[2] = {slot0, slot1};
    for (int s = 0; s < 2; ++s) {
        impl_->local_bulk_mrs[s].reserve(n_segs);
        for (size_t off = 0; off < slot_bytes; off += seg_bytes) {
            const size_t len = std::min(seg_bytes, slot_bytes - off);
            IbvMr* mr = impl_->api->reg_mr(impl_->pd, (uint8_t*) ptrs[s] + off, len, access);
            if (!mr) {
                err = "bulk ibv_reg_mr failed (slot=" + std::to_string(s) + ", off=" +
                      std::to_string(off >> 20) + "MiB, errno=" + std::to_string(errno) +
                      ", avail_memlock=" + std::to_string(read_available_memlock_bytes()) + ")";
                impl_->clear_bulk_mrs();
                return false;
            }
            impl_->local_bulk_mrs[s].push_back(mr);
        }
        impl_->local_bulk_addr[s] = (uint64_t) (uintptr_t) ptrs[s];
        impl_->peer_bulk_free(s)->store(0, std::memory_order_release);
    }
    impl_->local_bulk_slot_bytes = slot_bytes;
    impl_->local_bulk_seg_bytes = seg_bytes;
    if (out_wire != nullptr) {
        RdmaBulkReplyWire w{};
        w.version = 1;
        w.slot_bytes = slot_bytes;
        w.seg_bytes = (uint32_t) seg_bytes;
        w.n_segs = (uint32_t) n_segs;
        for (int s = 0; s < 2; ++s) {
            w.addr[s] = impl_->local_bulk_addr[s];
            w.rkeys[s].reserve(n_segs);
            for (IbvMr* mr : impl_->local_bulk_mrs[s]) w.rkeys[s].push_back(mr->rkey);
        }
        *out_wire = std::move(w);
    }
    return true;
}

bool RdmaTransport::connect_bulk_remote(const RdmaBulkReplyWire& remote, std::string& err) {
    if (!impl_ || !ready_) {
        err = "RDMA transport not ready";
        return false;
    }
    if (impl_->local_bulk_slot_bytes == 0 || remote.slot_bytes != impl_->local_bulk_slot_bytes ||
        remote.seg_bytes != impl_->local_bulk_seg_bytes || remote.n_segs != impl_->local_bulk_mrs[0].size() ||
        remote.n_segs != impl_->local_bulk_mrs[1].size()) {
        err = "RDMA bulk geometry mismatch with peer";
        return false;
    }
    for (int s = 0; s < 2; ++s) {
        if (remote.addr[s] == 0 || remote.rkeys[s].size() != remote.n_segs) {
            err = "RDMA bulk remote descriptor invalid";
            return false;
        }
        impl_->remote_bulk_addr[s] = remote.addr[s];
        impl_->remote_bulk_rkeys[s] = remote.rkeys[s];
        impl_->peer_bulk_free(s)->store(0, std::memory_order_release);
    }
    impl_->bulk_ready = true;
    return true;
}

bool RdmaTransport::release_bulk_slot(int slot, uint64_t next_gen, std::string& err) {
    if (!ok() || (slot != 0 && slot != 1)) {
        err = "no link";
        return false;
    }
    return impl_->send_bulk_credit(slot, next_gen, closed_, err);
}

bool RdmaTransport::send_bulk_chunk(uint32_t op, int slot, size_t raw_bytes, uint64_t gen,
                                    const void* hdr, size_t hdr_len, int timeout_ms, std::string& err) {
    if (!ok() || !impl_->bulk_ready || (slot != 0 && slot != 1) || raw_bytes > impl_->local_bulk_slot_bytes) {
        err = "RDMA bulk send not ready or exceeds slot size";
        return false;
    }
    const bool has_deadline = timeout_ms > 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    // Step A: wait for receiver to release this bulk slot (credit >= gen).
    {
        const auto wait_start = std::chrono::steady_clock::now();
        for (;;) {
            if (!impl_->drain_tx_cq(err)) {
                shutdown();
                return false;
            }
            if (impl_->peer_bulk_free(slot)->load(std::memory_order_acquire) >= gen) break;
            if (closed_.load(std::memory_order_acquire)) {
                err = "the link closed";
                return false;
            }
            const auto now = std::chrono::steady_clock::now();
            if (has_deadline && now >= deadline) {
                err = "bulk slot credit timeout (RDMA)";
                shutdown();
                return false;
            }
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - wait_start).count();
            if (elapsed_us < (int64_t) impl_->spin_us) continue;
            if (tcp_peer_dead(impl_->tcp_fd, impl_->tx_check_pollin)) {
                err = "the link closed";
                shutdown();
                return false;
            }
            pollfd pfds[2] = {
                {impl_->wake_pipe[0], POLLIN, 0},
                {impl_->tcp_fd, (short) (POLLHUP | POLLERR
#if defined(POLLRDHUP)
                                         | POLLRDHUP
#endif
                                         ), 0},
            };
            const int pr = ::poll(pfds, impl_->tcp_fd >= 0 ? 2 : 1, 1);
            if (pr > 0 && ((pfds[0].revents & POLLIN) != 0 ||
                           (impl_->tcp_fd >= 0 && (pfds[1].revents & (POLLHUP | POLLERR
#if defined(POLLRDHUP)
                                                                      | POLLRDHUP
#endif
                                                                      )) != 0))) {
                err = "the link closed";
                shutdown();
                return false;
            }
        }
    }

    // Step B: post one-sided segmented RDMA_WRITEs directly from ptx.slot[slot] to prx_bulk.slot[slot].
    const uint64_t target_bulk_wr = [&]() -> uint64_t {
        size_t off = 0;
        size_t seg_i = 0;
        const size_t seg_bytes = impl_->local_bulk_seg_bytes;
        const size_t max_msg = impl_->local_max_msg_sz > 0 ? (size_t) impl_->local_max_msg_sz : seg_bytes;
        const size_t step_cap = std::min(seg_bytes, max_msg);
        while (off < raw_bytes) {
            const size_t seg_rem = seg_bytes - (off % seg_bytes);
            const size_t len = std::min({raw_bytes - off, seg_rem, step_cap});
            seg_i = off / seg_bytes;
            const auto wait_start = std::chrono::steady_clock::now();
            for (;;) {
                if (!impl_->drain_tx_cq(err)) {
                    shutdown();
                    return UINT64_MAX;
                }
                if ((impl_->tx_wr_posted - impl_->tx_wr_completed) < impl_->tx_max_wr) break;
                if (closed_.load(std::memory_order_acquire)) {
                    err = "the link closed";
                    return UINT64_MAX;
                }
                const auto now = std::chrono::steady_clock::now();
                if (has_deadline && now >= deadline) {
                    err = "bulk TX CQ full timeout (RDMA)";
                    shutdown();
                    return UINT64_MAX;
                }
                const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - wait_start).count();
                if (elapsed_us >= (int64_t) impl_->spin_us) std::this_thread::yield();
            }

            const uint64_t bseq = ++impl_->tx_bulk_wr_posted;
            IbvSge sge{};
            sge.addr = impl_->local_bulk_addr[slot] + off;
            sge.length = (uint32_t) len;
            sge.lkey = impl_->local_bulk_mrs[slot][seg_i]->lkey;

            IbvSendWr wr{};
            wr.wr_id = (1ull << 63) | bseq;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = kIbvWrRdmaWrite;
            wr.send_flags = kIbvSendSignaled;
            wr.wr.rdma.remote_addr = impl_->remote_bulk_addr[slot] + off;
            wr.wr.rdma.rkey = impl_->remote_bulk_rkeys[slot][seg_i];

            IbvSendWr* bad = nullptr;
            const int rc = ibv_post_send_inline(impl_->tx_qp, &wr, &bad);
            if (rc != 0) {
                err = "RDMA bulk ibv_post_send failed (" + std::to_string(rc) + ")";
                shutdown();
                return UINT64_MAX;
            }
            ++impl_->tx_wr_posted;
            off += len;
        }
        return impl_->tx_bulk_wr_posted;
    }();
    if (target_bulk_wr == UINT64_MAX) return false;

    // Step C: send ordered kChunkBulk control frame on the SAME RC tx_qp (arrives strictly after writes).
    Writer meta_w;
    RdmaBulkChunkMeta meta{slot, (uint64_t) raw_bytes, gen};
    if (!write_rdma_bulk_chunk_meta(meta_w, meta)) {
        err = "failed to serialize bulk chunk meta";
        return false;
    }
    if (!send_frame(op, meta_w.b.data(), meta_w.b.size(), hdr, hdr_len, nullptr, 0, timeout_ms, err)) {
        return false;
    }

    // Step D: wait for all bulk RDMA_WRITE CQEs so NIC is guaranteed done reading local slot before reuse.
    if (raw_bytes > 0) {
        const auto wait_start = std::chrono::steady_clock::now();
        for (;;) {
            if (!impl_->drain_tx_cq(err)) {
                shutdown();
                return false;
            }
            if (impl_->tx_bulk_wr_completed >= target_bulk_wr) break;
            if (closed_.load(std::memory_order_acquire)) {
                err = "the link closed";
                return false;
            }
            const auto now = std::chrono::steady_clock::now();
            if (has_deadline && now >= deadline) {
                err = "bulk TX write completion timeout (RDMA)";
                shutdown();
                return false;
            }
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - wait_start).count();
            if (elapsed_us < (int64_t) impl_->spin_us) continue;
            if (tcp_peer_dead(impl_->tcp_fd, impl_->tx_check_pollin)) {
                err = "the link closed";
                shutdown();
                return false;
            }
            std::this_thread::yield();
        }
    }
    return true;
}

bool RdmaTransport::send_frame(uint32_t op, const void* a, size_t na, const void* b, size_t nb,
                               const void* c, size_t nc, int timeout_ms, std::string& err) {
    if (!ok()) {
        err = "no link";
        return false;
    }
    const uint64_t payload_len = (uint64_t) na + nb + nc;
    if (payload_len > kMaxFrameLen) {
        err = "a frame of " + std::to_string(payload_len) + " bytes";
        return false;
    }
    const uint64_t total = 16ull + payload_len;
    uint8_t hdr[16];
    const uint32_t h[2] = {op, 0u};
    std::memcpy(hdr, h, 8);
    std::memcpy(hdr + 8, &payload_len, 8);

    const bool has_deadline = timeout_ms > 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    struct Seg {
        const uint8_t* ptr;
        size_t len;
    };
    const Seg segs[4] = {
        {hdr, sizeof(hdr)},
        {(const uint8_t*) a, na},
        {(const uint8_t*) b, nb},
        {(const uint8_t*) c, nc},
    };
    int si = 0;
    size_t so = 0;
    uint64_t sent = 0;

    while (sent < total) {
        if (closed_.load(std::memory_order_acquire)) {
            err = "the link closed";
            return false;
        }
        const uint64_t seq = impl_->tx_ring_seq;
        const auto wait_start = std::chrono::steady_clock::now();
        for (;;) {
            if (!impl_->drain_tx_cq(err)) {
                shutdown();
                return false;
            }
            const uint64_t peer_done = impl_->peer_rx_consumed()->load(std::memory_order_acquire);
            if ((impl_->tx_wr_posted - impl_->tx_wr_completed) < impl_->tx_max_wr &&
                (seq - impl_->tx_ring_completed) < impl_->tx_n_slots &&
                (seq - peer_done) < impl_->remote_rx_n_slots) {
                break;
            }
            if (closed_.load(std::memory_order_acquire)) {
                err = "the link closed";
                return false;
            }
            const auto now = std::chrono::steady_clock::now();
            if (has_deadline && now >= deadline) {
                err = "send failed or timed out (RDMA)";
                shutdown();
                return false;
            }
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - wait_start).count();
            if (elapsed_us < (int64_t) impl_->spin_us) {
                continue;
            }
            if (tcp_peer_dead(impl_->tcp_fd, impl_->tx_check_pollin)) {
                err = "the link closed";
                shutdown();
                return false;
            }
            pollfd pfds[2] = {
                {impl_->wake_pipe[0], POLLIN, 0},
                {impl_->tcp_fd, (short) (POLLHUP | POLLERR
#if defined(POLLRDHUP)
                                         | POLLRDHUP
#endif
                                         ), 0},
            };
            int pms = 1;
            if (has_deadline) {
                const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                pms = (int) std::max<int64_t>(0, std::min<int64_t>(rem, 1));
            }
            const int pr = ::poll(pfds, impl_->tcp_fd >= 0 ? 2 : 1, pms);
            if (pr > 0) {
                if ((pfds[0].revents & POLLIN) != 0 ||
                    (impl_->tcp_fd >= 0 && (pfds[1].revents & (POLLHUP | POLLERR
#if defined(POLLRDHUP)
                                                               | POLLRDHUP
#endif
                                                               )) != 0)) {
                    err = "the link closed";
                    shutdown();
                    return false;
                }
            }
        }

        const uint32_t chunk_len = (uint32_t) std::min<uint64_t>(total - sent, impl_->chunk_max);
        uint8_t* dst = impl_->tx_buf + (size_t) (seq % impl_->tx_n_slots) * impl_->tx_slot_bytes;
        size_t copied = 0;
        while (copied < chunk_len) {
            while (si < 4 && so >= segs[si].len) {
                ++si;
                so = 0;
            }
            const size_t take = std::min(chunk_len - copied, segs[si].len - so);
            std::memcpy(dst + copied, segs[si].ptr + so, take);
            copied += take;
            so += take;
        }

        uint32_t imm = chunk_len & kImmLenMask;
        if (sent == 0) imm |= kImmFirst;
        if (sent + chunk_len == total) imm |= kImmLast;

        const uint64_t remote_off = (seq % impl_->remote_rx_n_slots) * (uint64_t) impl_->remote_rx_slot_bytes;
        IbvSge sge{};
        sge.addr = (uintptr_t) dst;
        sge.length = chunk_len;
        sge.lkey = impl_->tx_mr->lkey;

        IbvSendWr wr{};
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = kIbvWrRdmaWriteWithImm;
        wr.send_flags = kIbvSendSignaled | (chunk_len <= impl_->tx_max_inline ? kIbvSendInline : 0u);
        wr.imm_data = htonl(imm);
        wr.wr.rdma.remote_addr = impl_->remote_rx_addr + remote_off;
        wr.wr.rdma.rkey = impl_->remote_rx_rkey;

        IbvSendWr* bad = nullptr;
        const int rc = ibv_post_send_inline(impl_->tx_qp, &wr, &bad);
        if (rc != 0) {
            err = "RDMA ibv_post_send failed (" + std::to_string(rc) + ")";
            shutdown();
            return false;
        }
        ++impl_->tx_wr_posted;
        ++impl_->tx_ring_seq;
        sent += chunk_len;
    }
    return true;
}

bool RdmaTransport::recv_frame(uint32_t& op, std::vector<uint8_t>& out, int timeout_ms, std::string& err) {
    if (!ok()) {
        err = "no link";
        return false;
    }
    const bool has_deadline = timeout_ms > 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    bool in_frame = false;
    uint64_t expected_len = 0;
    uint64_t offset = 0;
    const uint32_t cred_batch = std::max<uint32_t>(1u, impl_->rx_n_slots / 4u);

    for (;;) {
        IbvWc wc{};
        bool got = false;
        const auto wait_start = std::chrono::steady_clock::now();

        // Phase 1: short spin poll for ultra-low decode RTT.
        for (;;) {
            const int n = ibv_poll_cq_inline(impl_->rx_cq, 1, &wc);
            if (n < 0) {
                err = "rx ibv_poll_cq failed";
                shutdown();
                return false;
            }
            if (n > 0) {
                got = true;
                break;
            }
            if (closed_.load(std::memory_order_acquire)) {
                err = "the link closed";
                return false;
            }
            const auto now = std::chrono::steady_clock::now();
            if (has_deadline && now >= deadline) {
                err = "receive failed or timed out (RDMA)";
                shutdown();
                return false;
            }
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - wait_start).count();
            if (elapsed_us >= (int64_t) impl_->spin_us) break;
        }

        // Phase 2: arm completion notification and block in poll().
        while (!got) {
            if (ibv_req_notify_cq_inline(impl_->rx_cq, 0) != 0) {
                err = "ibv_req_notify_cq failed";
                shutdown();
                return false;
            }
            const int n = ibv_poll_cq_inline(impl_->rx_cq, 1, &wc);
            if (n < 0) {
                err = "rx ibv_poll_cq failed";
                shutdown();
                return false;
            }
            if (n > 0) {
                got = true;
                break;
            }
            if (closed_.load(std::memory_order_acquire)) {
                err = "the link closed";
                return false;
            }
            const auto now = std::chrono::steady_clock::now();
            if (has_deadline && now >= deadline) {
                err = "receive failed or timed out (RDMA)";
                shutdown();
                return false;
            }
            int pms = -1;
            if (has_deadline) {
                const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                pms = (int) std::max<int64_t>(0, rem);
            }
            short tcp_ev = POLLHUP | POLLERR;
#if defined(POLLRDHUP)
            tcp_ev |= POLLRDHUP;
#endif
            if (impl_->rx_check_pollin) tcp_ev |= POLLIN;
            pollfd pfds[3] = {
                {impl_->rx_ch->fd, POLLIN, 0},
                {impl_->wake_pipe[0], POLLIN, 0},
                {impl_->tcp_fd, tcp_ev, 0},
            };
            const int pr = ::poll(pfds, impl_->tcp_fd >= 0 ? 3 : 2, pms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                err = "RDMA poll failed (errno " + std::to_string(errno) + ")";
                shutdown();
                return false;
            }
            if (pr == 0) {
                if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                    err = "receive failed or timed out (RDMA)";
                    shutdown();
                    return false;
                }
                continue;
            }
            if ((pfds[1].revents & POLLIN) != 0) {
                err = "the link closed";
                shutdown();
                return false;
            }
            if (impl_->tcp_fd >= 0 && pfds[2].revents != 0) {
                if ((pfds[2].revents & (POLLHUP | POLLERR
#if defined(POLLRDHUP)
                                        | POLLRDHUP
#endif
                                        )) != 0) {
                    err = "the link closed";
                    shutdown();
                    return false;
                }
                if (impl_->rx_check_pollin && (pfds[2].revents & POLLIN) != 0) {
                    char c = 0;
                    ssize_t r = ::recv(impl_->tcp_fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
                    if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
                        err = "the link closed";
                        shutdown();
                        return false;
                    }
                    if (r > 0) impl_->rx_check_pollin = false;
                }
            }
            if ((pfds[0].revents & POLLIN) != 0) {
                IbvCq* ev_cq = nullptr;
                void* ev_ctx = nullptr;
                if (impl_->api->get_cq_event(impl_->rx_ch, &ev_cq, &ev_ctx) == 0 && ev_cq) {
                    impl_->api->ack_cq_events(ev_cq, 1);
                }
                const int n2 = ibv_poll_cq_inline(impl_->rx_cq, 1, &wc);
                if (n2 < 0) {
                    err = "rx ibv_poll_cq failed";
                    shutdown();
                    return false;
                }
                if (n2 > 0) {
                    got = true;
                    break;
                }
            }
        }

        if (wc.status != kIbvWcSuccess) {
            const char* st = impl_->api->wc_status_str(wc.status);
            err = std::string("RDMA rx failed: ") + (st ? st : std::to_string((int) wc.status)) +
                  " (vendor_err=" + std::to_string(wc.vendor_err) + ")";
            shutdown();
            return false;
        }
        if ((wc.wc_flags & kIbvWcWithImm) == 0) {
            err = "RDMA rx missing immediate data";
            shutdown();
            return false;
        }

        const uint32_t imm = ntohl(wc.imm_data);
        if ((imm & ~(kImmFirst | kImmLast | kImmLenMask)) != 0) {
            err = "RDMA rx invalid immediate flags";
            shutdown();
            return false;
        }
        const uint32_t chunk_len = imm & kImmLenMask;
        const bool is_first = (imm & kImmFirst) != 0;
        const bool is_last = (imm & kImmLast) != 0;
        if (chunk_len > impl_->rx_slot_bytes) {
            err = "RDMA rx chunk exceeds slot size";
            shutdown();
            return false;
        }

        const uint8_t* src = impl_->rx_buf + (size_t) (impl_->rx_consumed % impl_->rx_n_slots) * impl_->rx_slot_bytes;
        if (is_first) {
            if (in_frame || chunk_len < 16u) {
                err = "RDMA rx malformed first chunk";
                shutdown();
                return false;
            }
            uint64_t len = 0;
            std::memcpy(&op, src, 4);
            std::memcpy(&len, src + 8, 8);
            if (len > kMaxFrameLen) {
                err = "a frame of " + std::to_string(len) + " bytes";
                shutdown();
                return false;
            }
            const uint32_t first_pay = chunk_len - 16u;
            if (first_pay > len) {
                err = "RDMA rx first chunk exceeds frame length";
                shutdown();
                return false;
            }
            out.resize((size_t) len);
            if (first_pay > 0) std::memcpy(out.data(), src + 16, first_pay);
            expected_len = len;
            offset = first_pay;
            in_frame = true;
        } else {
            if (!in_frame || offset + chunk_len > expected_len) {
                err = "RDMA rx malformed continuation chunk";
                shutdown();
                return false;
            }
            if (chunk_len > 0) std::memcpy(out.data() + offset, src, chunk_len);
            offset += chunk_len;
        }

        // Re-post empty recv WR BEFORE returning credit to peer.
        if (!impl_->post_one_empty_recv(err)) {
            shutdown();
            return false;
        }
        ++impl_->rx_consumed;
        if ((impl_->rx_consumed - impl_->last_cred_sent) >= cred_batch || is_last) {
            if (!impl_->send_credit(impl_->rx_consumed, closed_, err)) {
                shutdown();
                return false;
            }
        }

        if (is_last) {
            if (offset != expected_len) {
                err = "RDMA rx truncated frame";
                shutdown();
                return false;
            }
            return true;
        }
    }
}

}  // namespace maya::ds4::part

#endif  // defined(__linux__)
