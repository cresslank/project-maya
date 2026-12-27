// src/ds4/ds4_part_rdma.hpp - self-contained RoCEv2 RDMA transport for the DS4 pool link.
// Loads libibverbs.so.1 dynamically at run time (zero build-time rdma-core-devel dependency).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::ds4::part {

struct Writer;
struct Reader;

enum class RdmaMode {
    kOff = 0,
    kAuto = 1,
    kRequire = 2,
};

RdmaMode rdma_mode_from_env(const char* val, bool is_part);

struct RdmaRingGeometry {
    uint32_t tx_slots = 0;
    uint32_t tx_slot_bytes = 0;
    uint32_t rx_slots = 0;
    uint32_t rx_slot_bytes = 0;
};

RdmaRingGeometry choose_rdma_ring_geometry(bool is_front, uint64_t avail_memlock_bytes,
                                           uint32_t env_slot_kb = 0, uint32_t env_slots = 0);

struct RdmaBootstrapWire {
    uint32_t version = 1;
    uint32_t tx_qpn = 0;
    uint32_t tx_psn = 0;
    uint32_t rx_qpn = 0;
    uint32_t rx_psn = 0;
    uint8_t gid[16] = {};
    uint32_t mtu = 0;
    uint64_t rx_addr = 0;
    uint32_t rx_rkey = 0;
    uint32_t rx_slot_bytes = 0;
    uint32_t rx_n_slots = 0;
    uint64_t cred_addr = 0;
    uint32_t cred_rkey = 0;
};

static constexpr size_t kRdmaBulkDefaultSegBytes = 64ull << 20;  // 64 MiB (safe under mlx5 256 MiB MR limit)
static constexpr uint32_t kRdmaBulkMaxSegs = 64u;

struct RdmaBulkSetupWire {
    uint32_t version = 1;
    uint64_t slot_bytes = 0;
    uint32_t seg_bytes = 0;
    uint32_t n_slots = 2;
};

struct RdmaBulkReplyWire {
    uint32_t version = 1;
    uint64_t slot_bytes = 0;
    uint32_t seg_bytes = 0;
    uint32_t n_segs = 0;
    uint64_t addr[2] = {};
    std::vector<uint32_t> rkeys[2];
};

struct RdmaBulkChunkMeta {
    int32_t slot = 0;
    uint64_t raw_bytes = 0;
    uint64_t gen = 0;
};

bool write_rdma_bootstrap(Writer& w, const RdmaBootstrapWire& b);
bool read_rdma_bootstrap(Reader& r, RdmaBootstrapWire& b);

bool write_rdma_bulk_setup(Writer& w, const RdmaBulkSetupWire& s);
bool read_rdma_bulk_setup(Reader& r, RdmaBulkSetupWire& s);
bool write_rdma_bulk_reply(Writer& w, const RdmaBulkReplyWire& b);
bool read_rdma_bulk_reply(Reader& r, RdmaBulkReplyWire& b);
bool write_rdma_bulk_chunk_meta(Writer& w, const RdmaBulkChunkMeta& m);
bool read_rdma_bulk_chunk_meta(Reader& r, RdmaBulkChunkMeta& m);

class RdmaTransport {
public:
    RdmaTransport();
    ~RdmaTransport();
    RdmaTransport(const RdmaTransport&) = delete;
    RdmaTransport& operator=(const RdmaTransport&) = delete;

    static bool library_available(std::string& err);

    bool init_local(bool is_front, int tcp_fd, std::string& err);
    const RdmaBootstrapWire& local_bootstrap() const { return local_; }
    bool connect_peer(const RdmaBootstrapWire& remote, std::string& err);

    uint64_t avail_memlock_bytes() const;
    bool register_bulk_slots(void* slot0, void* slot1, size_t slot_bytes, size_t seg_bytes,
                             bool remote_write, RdmaBulkReplyWire* out_wire, std::string& err);
    bool connect_bulk_remote(const RdmaBulkReplyWire& remote, std::string& err);
    void clear_bulk_slots();
    bool send_bulk_chunk(uint32_t op, int slot, size_t raw_bytes, uint64_t gen,
                         const void* hdr, size_t hdr_len, int timeout_ms, std::string& err);
    bool release_bulk_slot(int slot, uint64_t next_gen, std::string& err);

    bool send_frame(uint32_t op, const void* a, size_t na, const void* b, size_t nb,
                    const void* c, size_t nc, int timeout_ms, std::string& err);
    bool recv_frame(uint32_t& op, std::vector<uint8_t>& out, int timeout_ms, std::string& err);

    // Thread-safe, idempotent: marks transport closed and wakes any blocked send/recv.
    // Resources are destroyed only in ~RdmaTransport() after worker threads join.
    void shutdown();
    bool ok() const { return !closed_.load(std::memory_order_acquire) && ready_; }
    std::string summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    RdmaBootstrapWire local_{};
    std::atomic<bool> closed_{false};
    bool ready_ = false;
};

}  // namespace maya::ds4::part
