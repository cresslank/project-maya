// src/ds4/ds4_engram_io.hpp - DeepSeek's Engram (n-gram memory) host I/O:
//   - Bounded 64-stripe 8-way set-associative exact LRU cache (DS4_ENGRAM_LRU_MB, 64-bit safe up to 48+ GiB,
//     default 0 = zero bytes allocated)
//   - Opt-in Linux O_DIRECT unbuffered reader (DS4_ENGRAM_ODIRECT=1, guarded behind #if defined(__linux__),
//     4096-byte aligned bounce buffers, automatic buffered/mmap fallback on refusal)
//   - Opt-in anonymous-RAM pinned F8_E8M0 scale buffer (DS4_ENGRAM_PIN_SCALES=1, sequential O_DIRECT chunked load
//     with zero page-cache pollution and zero NVMe IOPS on scale reads)
//   - Bounded Engram worker thread parser (DS4_EG_THREADS, clamped [1, 64])
//   - Async Engram reader thread pool (EgReader) and legacy clock cache (EgRowCache)
#pragma once
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/resource.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && \
    defined(__NR_io_uring_register)
#include <linux/io_uring.h>
#include <poll.h>
#define MAYA_HAVE_IO_URING 1
#endif
#endif
#endif
#ifndef MAYA_HAVE_IO_URING
#define MAYA_HAVE_IO_URING 0
#endif

#include "ds4_engram_pin.hpp"
#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::ds4 {

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static constexpr uint64_t kEngramDirectAlign = 4096ULL;

#if defined(__linux__)
namespace detail {

struct AlignedBounce {
    void* ptr = nullptr;
    size_t cap = 0;
    AlignedBounce() = default;
    AlignedBounce(const AlignedBounce&) = delete;
    AlignedBounce& operator=(const AlignedBounce&) = delete;
    ~AlignedBounce() {
        if (ptr != nullptr) std::free(ptr);
    }
    uint8_t* ensure(size_t bytes) {
        if (bytes > cap) {
            const size_t aligned = (bytes + static_cast<size_t>(kEngramDirectAlign) - 1u) &
                                   ~(static_cast<size_t>(kEngramDirectAlign) - 1u);
            if (aligned < bytes) return nullptr;
            void* nb = nullptr;
            if (::posix_memalign(&nb, static_cast<size_t>(kEngramDirectAlign), aligned) != 0 || nb == nullptr) {
                return nullptr;
            }
            if (ptr != nullptr) std::free(ptr);
            ptr = nb;
            cap = aligned;
        }
        return static_cast<uint8_t*>(ptr);
    }
};

inline bool pread_direct_raw(int fd, uint64_t off, size_t n, uint8_t* out, int* err_out = nullptr) {
    static_assert(sizeof(off_t) >= 8, "Linux O_DIRECT Engram reader requires 64-bit off_t");
    if (fd < 0 || n == 0 || out == nullptr) {
        if (err_out != nullptr) *err_out = EINVAL;
        return false;
    }
    const uint64_t n64 = static_cast<uint64_t>(n);
    if (off > UINT64_MAX - n64 || off + n64 > UINT64_MAX - (kEngramDirectAlign - 1ULL)) {
        if (err_out != nullptr) *err_out = EOVERFLOW;
        return false;
    }
    const uint64_t lo = off & ~(kEngramDirectAlign - 1ULL);
    const uint64_t delta = off - lo;
    const uint64_t hi = (off + n64 + kEngramDirectAlign - 1ULL) & ~(kEngramDirectAlign - 1ULL);
    const uint64_t span64 = hi - lo;
    const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (lo > max_off || span64 > max_off - lo || span64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        if (err_out != nullptr) *err_out = EOVERFLOW;
        return false;
    }
    const size_t span = static_cast<size_t>(span64);
    thread_local AlignedBounce bounce;
    uint8_t* buf = bounce.ensure(span);
    if (buf == nullptr) {
        if (err_out != nullptr) *err_out = ENOMEM;
        return false;
    }

    size_t got_total = 0;
    while (got_total < span) {
        const ssize_t r =
            ::pread(fd, buf + got_total, span - got_total, static_cast<off_t>(lo + static_cast<uint64_t>(got_total)));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) {
            if (err_out != nullptr) *err_out = errno;
            return false;
        }
        if (r == 0) break;  // EOF on short final block
        got_total += static_cast<size_t>(r);
        if ((static_cast<size_t>(r) & static_cast<size_t>(kEngramDirectAlign - 1ULL)) != 0u) break;
    }
    if (got_total < static_cast<size_t>(delta) + n) {
        if (err_out != nullptr) *err_out = EIO;
        return false;
    }
    std::memcpy(out, buf + static_cast<size_t>(delta), n);
    return true;
}

inline bool pread_direct_bytes(int fd, uint64_t off, size_t n, uint8_t* out, std::atomic<bool>& active_flag,
                               std::atomic<bool>& logged_flag, std::atomic<bool>* refused_flag, const char* label) {
    int err = 0;
    if (pread_direct_raw(fd, off, n, out, &err)) return true;
    active_flag.store(false, std::memory_order_release);
    if (refused_flag != nullptr) refused_flag->store(true, std::memory_order_release);
    if (!logged_flag.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
                     "ds4: an unbuffered (O_DIRECT) read of %s was refused (errno %d: %s) - "
                     "falling back to buffered/mmap reads\n",
                     label != nullptr ? label : "Engram file", err, std::strerror(err));
    }
    return false;
}

inline int open_odirect_probed(const std::string& path, uint64_t probe_off, size_t probe_len, int* err_out = nullptr) {
    if (path.empty()) {
        if (err_out != nullptr) *err_out = EINVAL;
        return -1;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        if (err_out != nullptr) *err_out = errno;
        return -1;
    }
    const size_t n = (std::max)(static_cast<size_t>(1u), (std::min)(probe_len, static_cast<size_t>(4096u)));
    std::vector<uint8_t> probe(n);
    int perr = 0;
    if (!pread_direct_raw(fd, probe_off, n, probe.data(), &perr)) {
        ::close(fd);
        if (err_out != nullptr) *err_out = perr;
        return -1;
    }
    return fd;
}

}  // namespace detail
#endif

/// Anonymous-RAM buffer holding one complete Engram scale tensor (e.g., F8_E8M0: ~3.072 GB per Engram layer).
/// Loaded sequentially via chunked O_DIRECT (falling back to chunked pread + POSIX_FADV_DONTNEED) so OS page cache
/// is never polluted, verified for exact total byte count, and best-effort mlocked when RLIMIT_MEMLOCK allows.
class PinnedScaleBuffer {
public:
    static constexpr uint64_t kLoadChunk = 16ULL << 20;  // 16 MiB sequential transfer chunks

    PinnedScaleBuffer() = default;
    PinnedScaleBuffer(const PinnedScaleBuffer&) = delete;
    PinnedScaleBuffer& operator=(const PinnedScaleBuffer&) = delete;
    PinnedScaleBuffer(PinnedScaleBuffer&& other) noexcept { move_from(other); }
    PinnedScaleBuffer& operator=(PinnedScaleBuffer&& other) noexcept {
        if (this != &other) {
            close();
            move_from(other);
        }
        return *this;
    }
    ~PinnedScaleBuffer() { close(); }

    bool load(const std::string& path, int file, uint64_t off, uint64_t bytes, size_t row_bytes, bool prefer_odirect,
              std::string& err) {
        close();
        if (path.empty() || bytes == 0 || row_bytes == 0) {
            err = "Engram pin scales: invalid path, byte length, or row width";
            return false;
        }
        if ((bytes % static_cast<uint64_t>(row_bytes)) != 0ULL || off > UINT64_MAX - bytes) {
            err = "Engram pin scales: scale tensor size is not a whole multiple of row width";
            return false;
        }
        const os::fd_t ro_fd = os::open_ro(path);
        if (ro_fd == os::kBadFd) {
            err = "Engram pin scales: cannot open " + path;
            return false;
        }
        const uint64_t fsz = os::file_size(ro_fd);
        if (off > fsz || bytes > fsz - off) {
            os::close_fd(ro_fd);
            err = "Engram pin scales: tensor range exceeds file size for " + path;
            return false;
        }
        if (bytes > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) - kEngramDirectAlign) {
            os::close_fd(ro_fd);
            err = "Engram pin scales: tensor size exceeds address space";
            return false;
        }
        const size_t alloc_bytes =
            static_cast<size_t>((bytes + kEngramDirectAlign - 1ULL) & ~(kEngramDirectAlign - 1ULL));
        void* mem = os::anon_alloc(alloc_bytes, -1, 1, alloc_bytes >= (2ULL << 20));
        if (mem == nullptr) {
            os::close_fd(ro_fd);
            err = "Engram pin scales: anonymous RAM allocation failed (" + std::to_string(alloc_bytes) + " bytes)";
            return false;
        }
        uint8_t* dst = static_cast<uint8_t*>(mem);

        bool ok = false;
        bool used_direct = false;
        uint64_t total_copied = 0;

#if defined(__linux__)
        if (prefer_odirect) {
            const int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (dfd >= 0) {
                detail::AlignedBounce bounce;
                const size_t max_span =
                    static_cast<size_t>(kLoadChunk + 2ULL * kEngramDirectAlign);
                uint8_t* bbuf = bounce.ensure(max_span);
                if (bbuf != nullptr) {
                    bool direct_ok = true;
                    uint64_t pos = 0;
                    while (pos < bytes) {
                        const uint64_t cur_off = off + pos;
                        const uint64_t want = (std::min)(kLoadChunk, bytes - pos);
                        const uint64_t a0 = cur_off & ~(kEngramDirectAlign - 1ULL);
                        const uint64_t delta = cur_off - a0;
                        const uint64_t a1 =
                            (cur_off + want + kEngramDirectAlign - 1ULL) & ~(kEngramDirectAlign - 1ULL);
                        const size_t span = static_cast<size_t>(a1 - a0);
                        size_t got_total = 0;
                        while (got_total < span) {
                            const ssize_t r = ::pread(dfd, bbuf + got_total, span - got_total,
                                                      static_cast<off_t>(a0 + static_cast<uint64_t>(got_total)));
                            if (r < 0 && errno == EINTR) continue;
                            if (r < 0) {
                                direct_ok = false;
                                break;
                            }
                            if (r == 0) break;
                            got_total += static_cast<size_t>(r);
                            if ((static_cast<size_t>(r) & static_cast<size_t>(kEngramDirectAlign - 1ULL)) != 0u) break;
                        }
                        if (!direct_ok || got_total < static_cast<size_t>(delta + want)) {
                            direct_ok = false;
                            break;
                        }
                        std::memcpy(dst + static_cast<size_t>(pos), bbuf + static_cast<size_t>(delta),
                                    static_cast<size_t>(want));
                        pos += want;
                    }
                    if (direct_ok && pos == bytes) {
                        ok = true;
                        used_direct = true;
                        total_copied = pos;
                    }
                }
                ::close(dfd);
            }
        }
#else
        (void) prefer_odirect;
#endif

        if (!ok) {
            total_copied = 0;
            uint64_t pos = 0;
            while (pos < bytes) {
                const uint64_t want = (std::min)(kLoadChunk, bytes - pos);
                if (!os::pread_full(ro_fd, dst + static_cast<size_t>(pos), want, off + pos)) {
                    os::close_fd(ro_fd);
                    os::anon_free(mem, alloc_bytes);
                    err = "Engram pin scales: sequential read failed for " + path;
                    return false;
                }
#if defined(__linux__)
                (void) os::release_copied_cache(ro_fd, nullptr, off + pos, want);
#endif
                pos += want;
            }
            total_copied = pos;
            ok = (total_copied == bytes);
        }

        os::close_fd(ro_fd);

        if (!ok || total_copied != bytes) {
            os::anon_free(mem, alloc_bytes);
            err = "Engram pin scales: byte count mismatch while reading " + path;
            return false;
        }

        bool locked = false;
#if defined(__linux__)
        struct rlimit rl {};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 &&
            (rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur >= static_cast<rlim_t>(alloc_bytes))) {
            if (::mlock(mem, alloc_bytes) == 0) locked = true;
        }
#endif

        data_ = dst;
        alloc_bytes_ = alloc_bytes;
        bytes_ = bytes;
        file_off_ = off;
        row_bytes_ = row_bytes;
        total_rows_ = bytes / static_cast<uint64_t>(row_bytes);
        file_ = file;
        mlocked_ = locked;
        loaded_direct_ = used_direct;
        return true;
    }

    void close() {
        if (data_ != nullptr) {
#if defined(__linux__)
            if (mlocked_) (void) ::munlock(data_, alloc_bytes_);
#endif
            os::anon_free(data_, alloc_bytes_);
        }
        data_ = nullptr;
        alloc_bytes_ = 0;
        bytes_ = 0;
        file_off_ = 0;
        row_bytes_ = 0;
        total_rows_ = 0;
        file_ = -1;
        mlocked_ = false;
        loaded_direct_ = false;
    }

    bool valid() const { return data_ != nullptr && bytes_ > 0; }
    const uint8_t* data() const { return data_; }
    uint64_t bytes() const { return bytes_; }
    size_t alloc_bytes() const { return alloc_bytes_; }
    int file() const { return file_; }
    uint64_t file_off() const { return file_off_; }
    size_t row_bytes() const { return row_bytes_; }
    uint64_t total_rows() const { return total_rows_; }
    bool mlocked() const { return mlocked_; }
    bool loaded_direct() const { return loaded_direct_; }

    bool covers(int file, uint64_t off, uint64_t n) const {
        return data_ != nullptr && file == file_ && off >= file_off_ && n <= bytes_ && off - file_off_ <= bytes_ - n;
    }

    bool copy_range(int file, uint64_t off, uint64_t n, uint8_t* dst) const {
        if (!covers(file, off, n) || dst == nullptr) return false;
        std::memcpy(dst, data_ + static_cast<size_t>(off - file_off_), static_cast<size_t>(n));
        return true;
    }

    bool copy_row(uint64_t row, uint8_t* dst) const {
        if (data_ == nullptr || dst == nullptr || row >= total_rows_) return false;
        const uint64_t byte_off = row * static_cast<uint64_t>(row_bytes_);
        std::memcpy(dst, data_ + static_cast<size_t>(byte_off), row_bytes_);
        return true;
    }

private:
    void move_from(PinnedScaleBuffer& o) noexcept {
        data_ = o.data_;
        alloc_bytes_ = o.alloc_bytes_;
        bytes_ = o.bytes_;
        file_off_ = o.file_off_;
        row_bytes_ = o.row_bytes_;
        total_rows_ = o.total_rows_;
        file_ = o.file_;
        mlocked_ = o.mlocked_;
        loaded_direct_ = o.loaded_direct_;
        o.data_ = nullptr;
        o.alloc_bytes_ = 0;
        o.bytes_ = 0;
        o.file_off_ = 0;
        o.row_bytes_ = 0;
        o.total_rows_ = 0;
        o.file_ = -1;
        o.mlocked_ = false;
        o.loaded_direct_ = false;
    }

    uint8_t* data_ = nullptr;
    size_t alloc_bytes_ = 0;
    uint64_t bytes_ = 0;
    uint64_t file_off_ = 0;
    size_t row_bytes_ = 0;
    uint64_t total_rows_ = 0;
    int file_ = -1;
    bool mlocked_ = false;
    bool loaded_direct_ = false;
};

struct EngramLruSizing {
    uint64_t budget_bytes = 0;
    uint64_t entry_bytes = 0;
    uint64_t bytes_per_set = 0;
    uint64_t n_sets = 0;
    uint64_t capacity_rows = 0;
    uint64_t meta_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t total_bytes = 0;
    bool overflow = false;
};

/// Strictly bounded 64-stripe, 8-way set-associative exact LRU cache for Engram rows.
/// Uses pure 64-bit arithmetic and anonymous OS mappings (os::anon_alloc) so 48+ GiB caches allocate
/// cleanly with zero 32-bit overflow, zero heap-node overhead, zero startup zero-fill stall, and zero
/// bytes allocated when budget_bytes == 0.
class EngramLruCache {
public:
    static constexpr size_t kWays = 8;
    static constexpr size_t kStripes = 64;
    static constexpr uint64_t kMaxLruMb = 262144ULL;  // 256 GiB ceiling (supports 49152 MiB / 48 GiB and beyond)

    struct SetMeta {
        uint64_t key[kWays];   // mixed key, with the stripe-local payload row in the low slot_mask_ bits
        uint8_t order[kWays];  // order[0] = MRU way, order[kWays - 1] = LRU (or empty) way
        uint8_t valid;         // bitmask of valid ways (bit w = way w occupied)
        uint8_t pad[7];
    };
    static_assert(sizeof(SetMeta) == 80, "EngramLruCache::SetMeta size");

    struct Stats {
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
        uint64_t entries = 0;
    };

    EngramLruCache() = default;
    EngramLruCache(const EngramLruCache&) = delete;
    EngramLruCache& operator=(const EngramLruCache&) = delete;
    ~EngramLruCache() { close(); }

    static EngramLruSizing compute_sizing(uint64_t budget_bytes, uint64_t entry_bytes, uint64_t max_rows = 0) {
        EngramLruSizing out{};
        out.budget_bytes = budget_bytes;
        out.entry_bytes = entry_bytes;
        if (budget_bytes == 0 || entry_bytes == 0) return out;

        constexpr uint64_t ways64 = static_cast<uint64_t>(kWays);
        constexpr uint64_t meta_sz = static_cast<uint64_t>(sizeof(SetMeta));
        if (entry_bytes > (UINT64_MAX - meta_sz) / ways64) {
            out.overflow = true;
            return out;
        }
        const uint64_t payload_per_set = ways64 * entry_bytes;
        const uint64_t bytes_per_set = meta_sz + payload_per_set;
        out.bytes_per_set = bytes_per_set;

        uint64_t sets = budget_bytes / bytes_per_set;
        if (max_rows > 0) {
            const uint64_t max_sets =
                max_rows <= UINT64_MAX - (ways64 - 1ULL) ? (max_rows + ways64 - 1ULL) / ways64 : (max_rows / ways64) + 1ULL;
            sets = (std::min)(sets, max_sets);
        }
        if (sets == 0) return out;

        const uint64_t size_max64 = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
        if (sets > size_max64 / meta_sz || sets > size_max64 / payload_per_set || sets > UINT64_MAX / ways64) {
            out.overflow = true;
            return out;
        }
        out.n_sets = sets;
        out.capacity_rows = sets * ways64;
        out.meta_bytes = sets * meta_sz;
        out.payload_bytes = sets * payload_per_set;
        out.total_bytes = out.meta_bytes + out.payload_bytes;
        return out;
    }

    static inline uint64_t slot_byte_offset(uint64_t set_idx, size_t way, uint64_t entry_bytes) {
        return (set_idx * static_cast<uint64_t>(kWays) + static_cast<uint64_t>(way)) * entry_bytes;
    }

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    bool init(uint64_t budget_bytes, size_t entry_bytes, uint64_t max_rows = 0,
              bool use_thp = false, bool prefault = false) {
        close();
        if (budget_bytes == 0 || entry_bytes == 0) return true;  // disabled: zero bytes allocated
        const EngramLruSizing s = compute_sizing(budget_bytes, static_cast<uint64_t>(entry_bytes), max_rows);
        if (s.overflow) return false;
        if (s.n_sets == 0) return true;

        void* meta_mem = os::anon_alloc(static_cast<size_t>(s.meta_bytes), -1, 1, use_thp);
        if (meta_mem == nullptr) return false;
        void* pay_mem = os::anon_alloc(static_cast<size_t>(s.payload_bytes), -1, 1, use_thp);
        if (pay_mem == nullptr) {
            os::anon_free(meta_mem, static_cast<size_t>(s.meta_bytes));
            return false;
        }
        if (prefault) {
            auto prefault_buf = [](void* ptr, size_t bytes) {
                if (ptr == nullptr || bytes == 0) return;
                constexpr size_t kAlign = 2ULL << 20;
                const unsigned hw = std::thread::hardware_concurrency();
                const size_t nt = (std::min)(static_cast<size_t>(16u),
                                             (std::max)(static_cast<size_t>(1u), static_cast<size_t>(hw == 0 ? 4u : hw)));
                const size_t nchunks = (bytes + kAlign - 1u) / kAlign;
                const size_t workers = (std::min)(nt, (std::max)(static_cast<size_t>(1u), nchunks));
                if (workers <= 1u) {
                    os::populate_fresh(ptr, static_cast<uint64_t>(bytes));
                    return;
                }
                const size_t per = ((nchunks + workers - 1u) / workers) * kAlign;
                std::vector<std::thread> th;
                th.reserve(workers);
                uint8_t* base = static_cast<uint8_t*>(ptr);
                for (size_t i = 0; i < workers; ++i) {
                    const size_t off = i * per;
                    if (off >= bytes) break;
                    const size_t len = (std::min)(per, bytes - off);
                    th.emplace_back([base, off, len] {
                        os::populate_fresh(base + off, static_cast<uint64_t>(len));
                    });
                }
                for (auto& t : th) t.join();
            };
            prefault_buf(meta_mem, static_cast<size_t>(s.meta_bytes));
            prefault_buf(pay_mem, static_cast<size_t>(s.payload_bytes));
        }

        sets_ = static_cast<SetMeta*>(meta_mem);
        payload_ = static_cast<uint8_t*>(pay_mem);
        meta_bytes_ = static_cast<size_t>(s.meta_bytes);
        payload_bytes_ = static_cast<size_t>(s.payload_bytes);
        n_sets_ = s.n_sets;
        entry_bytes_ = entry_bytes;
        budget_bytes_ = s.total_bytes;

        // Write new rows consecutively in each stripe. Scattering the first insert in every set
        // across the payload faults in almost every huge page long before the cache fills.
        // mix64 is a permutation (odd multipliers and reversible xor shifts). Within one set,
        // distinct mixed keys differ by at least n_sets_, so an aligned power-of-two interval
        // of at most n_sets_ values contains at most one. Its low bits are free for the row
        // number: a stripe has at most 8 * ceil(n_sets_ / 64) rows. For one set per stripe
        // or less, use the way directly. Neither the set count nor the metadata size changes.
        slot_mask_ = 0;
        if (n_sets_ > kStripes) {
            for (uint64_t n = n_sets_; n > 1; n >>= 1) slot_mask_ = (slot_mask_ << 1) | 1;
        }
        uint64_t first_set = 0;
        for (size_t i = 0; i < kStripes; ++i) {
            std::lock_guard<std::mutex> lk(stripes_[i].mu);
            stripes_[i].offset = slot_byte_offset(first_set, 0, entry_bytes_);
            first_set += n_sets_ / kStripes + (i < n_sets_ % kStripes);
            stripes_[i].lookups = 0;
            stripes_[i].hits = 0;
            stripes_[i].evictions = 0;
            stripes_[i].entries = 0;
        }
        return true;
    }

    void close() {
        if (payload_ != nullptr) {
            os::anon_free(payload_, payload_bytes_);
            payload_ = nullptr;
        }
        if (sets_ != nullptr) {
            os::anon_free(sets_, meta_bytes_);
            sets_ = nullptr;
        }
        meta_bytes_ = 0;
        payload_bytes_ = 0;
        n_sets_ = 0;
        entry_bytes_ = 0;
        budget_bytes_ = 0;
    }

    bool enabled() const { return n_sets_ > 0 && sets_ != nullptr && payload_ != nullptr; }
    uint64_t n_sets() const { return n_sets_; }
    uint64_t capacity() const { return n_sets_ * static_cast<uint64_t>(kWays); }
    uint64_t budget_bytes() const { return budget_bytes_; }
    size_t entry_bytes() const { return entry_bytes_; }

    uint64_t size() const {
        if (!enabled()) return 0;
        uint64_t total = 0;
        for (size_t i = 0; i < kStripes; ++i) {
            std::lock_guard<std::mutex> lk(stripes_[i].mu);
            total += stripes_[i].entries;
        }
        return total;
    }

    bool lookup(uint64_t key, uint8_t* dst) {
        return lookup_split(key, dst, entry_bytes_, nullptr, 0u);
    }

    bool lookup_split(uint64_t key, uint8_t* codes_dst, size_t code_bytes, uint8_t* scales_dst, size_t scale_bytes) {
        if (!enabled() || code_bytes > entry_bytes_ || scale_bytes > entry_bytes_ - code_bytes) return false;
        const uint64_t hash = mix64(key);
        const uint64_t set_idx = hash % n_sets_;
        Stripe& st = stripes_[static_cast<size_t>(set_idx & (static_cast<uint64_t>(kStripes) - 1ULL))];
        std::lock_guard<std::mutex> lk(st.mu);
        ++st.lookups;
        SetMeta& m = sets_[static_cast<size_t>(set_idx)];
        if (m.valid == 0u) return false;
        for (size_t w = 0; w < kWays; ++w) {
            if (matches(m, w, hash)) {
                ++st.hits;
                touch_lru(m, static_cast<uint8_t>(w));
                const uint8_t* src = slot_ptr(st, m, w);
                if (codes_dst != nullptr && code_bytes > 0) std::memcpy(codes_dst, src, code_bytes);
                if (scales_dst != nullptr && scale_bytes > 0) std::memcpy(scales_dst, src + code_bytes, scale_bytes);
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t key, const uint8_t* src) {
        insert_split(key, src, entry_bytes_, nullptr, 0u);
    }

    void insert_split(uint64_t key, const uint8_t* codes_src, size_t code_bytes, const uint8_t* scales_src,
                      size_t scale_bytes) {
        if (!enabled() || code_bytes > entry_bytes_ || scale_bytes > entry_bytes_ - code_bytes) return;
        const uint64_t hash = mix64(key);
        const uint64_t set_idx = hash % n_sets_;
        Stripe& st = stripes_[static_cast<size_t>(set_idx & (static_cast<uint64_t>(kStripes) - 1ULL))];
        std::lock_guard<std::mutex> lk(st.mu);
        SetMeta& m = sets_[static_cast<size_t>(set_idx)];
        if (m.valid == 0u) {
            for (size_t w = 0; w < kWays; ++w) m.order[w] = static_cast<uint8_t>(w);
        } else {
            for (size_t w = 0; w < kWays; ++w) {
                if (matches(m, w, hash)) {
                    touch_lru(m, static_cast<uint8_t>(w));
                    return;
                }
            }
        }
        const uint8_t victim = m.order[kWays - 1];
        const uint8_t vbit = static_cast<uint8_t>(1u << victim);
        uint64_t row = st.entries;
        if ((m.valid & vbit) != 0u) {
            row = m.key[victim] & slot_mask_;   // overwrite the evicted row in place
            ++st.evictions;
        } else {
            m.valid = static_cast<uint8_t>(m.valid | vbit);
            ++st.entries;
        }
        for (size_t i = kWays - 1; i > 0; --i) m.order[i] = m.order[i - 1];
        m.order[0] = victim;
        m.key[victim] = (hash & ~slot_mask_) | (row & slot_mask_);

        uint8_t* slot = slot_ptr(st, m, victim);
        if (codes_src != nullptr && code_bytes > 0) std::memcpy(slot, codes_src, code_bytes);
        if (scales_src != nullptr && scale_bytes > 0) std::memcpy(slot + code_bytes, scales_src, scale_bytes);
    }

    Stats stats() const {
        Stats out{};
        for (size_t i = 0; i < kStripes; ++i) {
            std::lock_guard<std::mutex> lk(stripes_[i].mu);
            out.lookups += stripes_[i].lookups;
            out.hits += stripes_[i].hits;
            out.evictions += stripes_[i].evictions;
            out.entries += stripes_[i].entries;
        }
        out.misses = out.lookups >= out.hits ? (out.lookups - out.hits) : 0ULL;
        return out;
    }

private:
    struct alignas(64) Stripe {
        mutable std::mutex mu;
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t evictions = 0;
        uint64_t entries = 0;
        uint64_t offset = 0;
    };

    static inline void touch_lru(SetMeta& m, uint8_t way) {
        size_t pos = 0;
        while (pos < kWays && m.order[pos] != way) ++pos;
        if (pos == 0 || pos >= kWays) return;
        for (size_t i = pos; i > 0; --i) m.order[i] = m.order[i - 1];
        m.order[0] = way;
    }

    bool matches(const SetMeta& m, size_t way, uint64_t hash) const {
        return (m.valid & (1u << way)) && ((m.key[way] ^ hash) & ~slot_mask_) == 0;
    }

    uint8_t* slot_ptr(const Stripe& st, const SetMeta& m, size_t way) {
        const uint64_t row = slot_mask_ ? m.key[way] & slot_mask_ : way;
        return payload_ + st.offset + row * entry_bytes_;
    }

    SetMeta* sets_ = nullptr;
    uint8_t* payload_ = nullptr;
    size_t meta_bytes_ = 0;
    size_t payload_bytes_ = 0;
    uint64_t n_sets_ = 0;
    uint64_t slot_mask_ = 0;
    size_t entry_bytes_ = 0;
    uint64_t budget_bytes_ = 0;
    Stripe stripes_[kStripes];
};

/// Single-table Engram I/O facade ported from hy4::EngramIo for maya-ds4:
/// combines 64-stripe 8-way exact LRU, Linux O_DIRECT unbuffered reads with automatic fallback,
/// optional anonymous-RAM pinned F8_E8M0 scale buffer, and DS4 Engram env knob parsers.
class EngramIo {
public:
    static constexpr size_t kWays = EngramLruCache::kWays;
    static constexpr size_t kStripes = EngramLruCache::kStripes;
    static constexpr uint64_t kDirectAlign = kEngramDirectAlign;
    static constexpr uint64_t kMaxLruMb = EngramLruCache::kMaxLruMb;
    static constexpr int kMinEgThreads = 1;
    static constexpr int kMaxEgThreads = 64;

    struct Config {
        const uint8_t* mmap_table = nullptr;
        uint64_t table_bytes = 0;
        uint64_t total_rows = 0;
        size_t row_bytes = 0;
        std::string table_path;
        uint64_t table_base_off = 0;

        const uint8_t* mmap_scale = nullptr;
        uint64_t scale_bytes = 0;
        size_t scale_row_bytes = 0;
        std::string scale_path;
        uint64_t scale_base_off = 0;

        bool request_direct = false;
        bool request_direct_scales = true;
        bool pin_scales = false;
        uint64_t lru_budget_bytes = 0;
    };

    struct Stats {
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t direct_reads = 0;
        uint64_t mmap_reads = 0;
        uint64_t pread_reads = 0;
        uint64_t pinned_scale_hits = 0;
        uint64_t evictions = 0;
        uint64_t entries = 0;
    };

    EngramIo() = default;
    EngramIo(const EngramIo&) = delete;
    EngramIo& operator=(const EngramIo&) = delete;
    ~EngramIo() { close(); }

    static uint64_t parse_lru_mb(const char* env, uint64_t default_mb = 0ULL) {
        if (env == nullptr || *env == '\0') return (std::min)(default_mb, kMaxLruMb);
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(env, &end, 10);
        if (end == env) return (std::min)(default_mb, kMaxLruMb);
        while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end != '\0') return (std::min)(default_mb, kMaxLruMb);
        if (v <= 0) return 0ULL;
        if (errno == ERANGE) return kMaxLruMb;
        return (std::min)(static_cast<uint64_t>(v), kMaxLruMb);
    }

    static bool parse_bool_env(const char* env, bool default_val = false) {
        if (env == nullptr || *env == '\0') return default_val;
        if (env[0] == '0' && env[1] == '\0') return false;
        if (env[0] == '1' && env[1] == '\0') return true;
        std::string s(env);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "off" || s == "false" || s == "no") return false;
        if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
        return std::atoi(env) != 0;
    }

    static int parse_eg_threads(const char* env, int default_threads) {
        const int def = (std::max)(kMinEgThreads, (std::min)(kMaxEgThreads, default_threads));
        if (env == nullptr || *env == '\0') return def;
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(env, &end, 10);
        if (end == env) return def;
        while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end != '\0') return def;
        if (errno == ERANGE) return v < 0 ? kMinEgThreads : kMaxEgThreads;
        if (v < static_cast<long long>(kMinEgThreads)) return kMinEgThreads;
        if (v > static_cast<long long>(kMaxEgThreads)) return kMaxEgThreads;
        return static_cast<int>(v);
    }

    static EngramLruSizing compute_lru_sizing(uint64_t budget_bytes, uint64_t entry_bytes, uint64_t max_rows = 0) {
        return EngramLruCache::compute_sizing(budget_bytes, entry_bytes, max_rows);
    }

    bool init(const Config& cfg, std::string* err_out = nullptr) {
        close();
        if (cfg.row_bytes == 0 || cfg.total_rows == 0) return false;
        if (cfg.mmap_table == nullptr && cfg.table_path.empty()) return false;
        if (cfg.total_rows > UINT64_MAX / static_cast<uint64_t>(cfg.row_bytes)) return false;
        const uint64_t need_table = cfg.total_rows * static_cast<uint64_t>(cfg.row_bytes);
        if (cfg.table_bytes > 0 && cfg.table_bytes < need_table) return false;

        mmap_table_ = cfg.mmap_table;
        table_bytes_ = cfg.table_bytes > 0 ? cfg.table_bytes : need_table;
        total_rows_ = cfg.total_rows;
        row_bytes_ = cfg.row_bytes;
        table_base_off_ = cfg.table_base_off;
        table_path_ = cfg.table_path;

        mmap_scale_ = cfg.mmap_scale;
        scale_row_bytes_ = cfg.scale_row_bytes;
        scale_base_off_ = cfg.scale_base_off;
        scale_path_ = cfg.scale_path;
        has_scales_ = false;
        if (scale_row_bytes_ > 0 && cfg.total_rows <= UINT64_MAX / static_cast<uint64_t>(scale_row_bytes_)) {
            const uint64_t need_scale = cfg.total_rows * static_cast<uint64_t>(scale_row_bytes_);
            const bool have_scale_src = (mmap_scale_ != nullptr) || !scale_path_.empty();
            if (have_scale_src && (cfg.scale_bytes == 0 || cfg.scale_bytes >= need_scale)) {
                scale_bytes_ = cfg.scale_bytes > 0 ? cfg.scale_bytes : need_scale;
                has_scales_ = true;
            }
        }
        entry_bytes_ = row_bytes_ + (has_scales_ ? scale_row_bytes_ : 0u);

        no_lru_lookups_.store(0, std::memory_order_relaxed);
        direct_reads_.store(0, std::memory_order_relaxed);
        mmap_reads_.store(0, std::memory_order_relaxed);
        pread_reads_.store(0, std::memory_order_relaxed);
        pinned_scale_hits_.store(0, std::memory_order_relaxed);
        odirect_refused_.store(false, std::memory_order_relaxed);

        if (cfg.lru_budget_bytes > 0) {
            if (!lru_.init(cfg.lru_budget_bytes, entry_bytes_, total_rows_)) {
                if (err_out != nullptr) *err_out = "Engram LRU allocation failed";
                close();
                return false;
            }
        }

        if (cfg.pin_scales && has_scales_ && !scale_path_.empty()) {
            std::string perr;
            if (!pinned_scales_.load(scale_path_, 0, scale_base_off_, scale_bytes_, scale_row_bytes_,
                                     /*prefer_odirect=*/true, perr)) {
                if (err_out != nullptr) *err_out = perr;
                close();
                return false;
            }
        }

        if (mmap_table_ == nullptr && !table_path_.empty()) {
            fallback_fd_ = os::open_ro(table_path_);
            if (fallback_fd_ == os::kBadFd) {
                if (err_out != nullptr) *err_out = "cannot open Engram table " + table_path_;
                close();
                return false;
            }
        }
        if (has_scales_ && !pinned_scales_.valid() && mmap_scale_ == nullptr && !scale_path_.empty()) {
            scale_fallback_fd_ = os::open_ro(scale_path_);
            if (scale_fallback_fd_ == os::kBadFd) {
                if (err_out != nullptr) *err_out = "cannot open Engram scale file " + scale_path_;
                close();
                return false;
            }
        }

        init_direct(cfg);
        initialized_ = true;
        return true;
    }

    void close() {
        close_direct();
        if (fallback_fd_ != os::kBadFd) {
            os::close_fd(fallback_fd_);
            fallback_fd_ = os::kBadFd;
        }
        if (scale_fallback_fd_ != os::kBadFd) {
            os::close_fd(scale_fallback_fd_);
            scale_fallback_fd_ = os::kBadFd;
        }
        pinned_scales_.close();
        lru_.close();
        mmap_table_ = nullptr;
        mmap_scale_ = nullptr;
        table_path_.clear();
        scale_path_.clear();
        table_bytes_ = 0;
        scale_bytes_ = 0;
        total_rows_ = 0;
        row_bytes_ = 0;
        scale_row_bytes_ = 0;
        entry_bytes_ = 0;
        table_base_off_ = 0;
        scale_base_off_ = 0;
        has_scales_ = false;
        initialized_ = false;
    }

    bool initialized() const { return initialized_; }
    bool lru_enabled() const { return lru_.enabled(); }
    bool direct_active() const { return direct_active_.load(std::memory_order_acquire); }
    bool scale_direct_active() const { return scale_direct_active_.load(std::memory_order_acquire); }
    bool odirect_refused() const { return odirect_refused_.load(std::memory_order_acquire); }
    bool scales_pinned() const { return pinned_scales_.valid(); }
    uint64_t pinned_scale_bytes() const { return pinned_scales_.bytes(); }
    uint64_t capacity() const { return lru_.capacity(); }
    uint64_t size() const { return lru_.size(); }
    uint64_t budget_bytes() const { return lru_.budget_bytes(); }
    size_t row_bytes() const { return row_bytes_; }
    size_t scale_row_bytes() const { return scale_row_bytes_; }
    bool has_scales() const { return has_scales_; }

    bool lookup_cached(uint64_t row, uint8_t* dst, uint8_t* scale_out) {
        if (!lru_.enabled() || row >= total_rows_) return false;
        return lru_.lookup_split(row, dst, row_bytes_, has_scales_ ? scale_out : nullptr,
                                 (has_scales_ && scale_out != nullptr) ? scale_row_bytes_ : 0u);
    }

    void willneed(uint64_t row) const {
#if defined(__linux__)
        if (direct_active_.load(std::memory_order_relaxed) || mmap_table_ == nullptr || row >= total_rows_) return;
        const uintptr_t a = reinterpret_cast<uintptr_t>(mmap_table_ + row * static_cast<uint64_t>(row_bytes_));
        const uintptr_t b = a & ~static_cast<uintptr_t>(4095);
        (void) ::madvise(reinterpret_cast<void*>(b), (a - b) + row_bytes_, MADV_WILLNEED);
        if (has_scales_ && !pinned_scales_.valid() && mmap_scale_ != nullptr &&
            !scale_direct_active_.load(std::memory_order_relaxed)) {
            const uintptr_t sa =
                reinterpret_cast<uintptr_t>(mmap_scale_ + row * static_cast<uint64_t>(scale_row_bytes_));
            const uintptr_t sb = sa & ~static_cast<uintptr_t>(4095);
            (void) ::madvise(reinterpret_cast<void*>(sb), (sa - sb) + scale_row_bytes_, MADV_WILLNEED);
        }
#else
        (void) row;
#endif
    }

    bool read_miss(uint64_t row, uint8_t* dst, uint8_t* scale_out) {
        if (row >= total_rows_ || dst == nullptr) return false;
        if (!lru_.enabled()) no_lru_lookups_.fetch_add(1, std::memory_order_relaxed);

        const uint64_t row_off = row * static_cast<uint64_t>(row_bytes_);
        bool used_direct = false;
#if defined(__linux__)
        if (direct_active_.load(std::memory_order_acquire)) {
            const uint64_t off = table_base_off_ + row_off;
            if (detail::pread_direct_bytes(direct_fd_, off, row_bytes_, dst, direct_active_, direct_fallback_logged_,
                                           &odirect_refused_, table_path_.c_str())) {
                used_direct = true;
            }
        }
#endif
        if (used_direct) {
            direct_reads_.fetch_add(1, std::memory_order_relaxed);
        } else if (mmap_table_ != nullptr) {
            std::memcpy(dst, mmap_table_ + static_cast<size_t>(row_off), row_bytes_);
            mmap_reads_.fetch_add(1, std::memory_order_relaxed);
        } else if (fallback_fd_ != os::kBadFd) {
            if (!os::pread_full(fallback_fd_, dst, row_bytes_, table_base_off_ + row_off)) return false;
            pread_reads_.fetch_add(1, std::memory_order_relaxed);
        } else {
            return false;
        }

        uint8_t sstack[64];
        std::vector<uint8_t> sheap;
        uint8_t* sbuf = nullptr;
        if (has_scales_) {
            if (scale_row_bytes_ <= sizeof(sstack)) {
                sbuf = sstack;
            } else {
                sheap.resize(scale_row_bytes_);
                sbuf = sheap.data();
            }
            bool got_scale = false;
            if (pinned_scales_.valid()) {
                got_scale = pinned_scales_.copy_row(row, sbuf);
                if (got_scale) pinned_scale_hits_.fetch_add(1, std::memory_order_relaxed);
            }
            const uint64_t soff_rel = row * static_cast<uint64_t>(scale_row_bytes_);
#if defined(__linux__)
            if (!got_scale && scale_direct_active_.load(std::memory_order_acquire)) {
                if (detail::pread_direct_bytes(scale_direct_fd_, scale_base_off_ + soff_rel, scale_row_bytes_, sbuf,
                                               scale_direct_active_, scale_fallback_logged_, &odirect_refused_,
                                               scale_path_.c_str())) {
                    got_scale = true;
                }
            }
#endif
            if (!got_scale && mmap_scale_ != nullptr) {
                std::memcpy(sbuf, mmap_scale_ + static_cast<size_t>(soff_rel), scale_row_bytes_);
                got_scale = true;
            }
            if (!got_scale && scale_fallback_fd_ != os::kBadFd) {
                got_scale = os::pread_full(scale_fallback_fd_, sbuf, scale_row_bytes_, scale_base_off_ + soff_rel);
            }
            if (!got_scale) return false;
            if (scale_out != nullptr) std::memcpy(scale_out, sbuf, scale_row_bytes_);
        }

        if (lru_.enabled()) {
            lru_.insert_split(row, dst, row_bytes_, sbuf, has_scales_ ? scale_row_bytes_ : 0u);
        }
        return true;
    }

    // Convenience single-row fetch: returns true on LRU hit, false on miss.
    bool fetch(uint64_t row, uint8_t* dst, uint8_t* scale_out) {
        if (lookup_cached(row, dst, scale_out)) return true;
        (void) read_miss(row, dst, scale_out);
        return false;
    }

    Stats stats() const {
        Stats out{};
        const EngramLruCache::Stats ls = lru_.stats();
        out.lookups = ls.lookups + no_lru_lookups_.load(std::memory_order_relaxed);
        out.hits = ls.hits;
        out.misses = out.lookups >= out.hits ? (out.lookups - out.hits) : 0ULL;
        out.evictions = ls.evictions;
        out.entries = ls.entries;
        out.direct_reads = direct_reads_.load(std::memory_order_relaxed);
        out.mmap_reads = mmap_reads_.load(std::memory_order_relaxed);
        out.pread_reads = pread_reads_.load(std::memory_order_relaxed);
        out.pinned_scale_hits = pinned_scale_hits_.load(std::memory_order_relaxed);
        return out;
    }

private:
    void init_direct(const Config& cfg) {
        direct_active_.store(false, std::memory_order_relaxed);
        scale_direct_active_.store(false, std::memory_order_relaxed);
#if defined(__linux__)
        direct_fallback_logged_.store(false, std::memory_order_relaxed);
        scale_fallback_logged_.store(false, std::memory_order_relaxed);
        if (cfg.request_direct && !table_path_.empty()) {
            int err = 0;
            const int fd = detail::open_odirect_probed(table_path_, table_base_off_, row_bytes_, &err);
            if (fd >= 0) {
                direct_fd_ = fd;
                direct_active_.store(true, std::memory_order_release);
            } else {
                odirect_refused_.store(true, std::memory_order_release);
                if (!direct_fallback_logged_.exchange(true, std::memory_order_acq_rel)) {
                    std::fprintf(stderr,
                                 "ds4: an unbuffered (O_DIRECT) read of %s was refused (errno %d: %s) - "
                                 "falling back to buffered/mmap reads\n",
                                 table_path_.c_str(), err, std::strerror(err));
                }
            }
        }
        if (direct_active_.load(std::memory_order_acquire) && cfg.request_direct_scales && has_scales_ &&
            !pinned_scales_.valid() && !scale_path_.empty()) {
            int err = 0;
            const int sfd = detail::open_odirect_probed(scale_path_, scale_base_off_, scale_row_bytes_, &err);
            if (sfd >= 0) {
                scale_direct_fd_ = sfd;
                scale_direct_active_.store(true, std::memory_order_release);
            } else {
                odirect_refused_.store(true, std::memory_order_release);
                if (!scale_fallback_logged_.exchange(true, std::memory_order_acq_rel)) {
                    std::fprintf(stderr,
                                 "ds4: an unbuffered (O_DIRECT) read of %s was refused (errno %d: %s) - "
                                 "falling back to buffered/mmap reads\n",
                                 scale_path_.c_str(), err, std::strerror(err));
                }
            }
        }
        if (has_scales_ && !pinned_scales_.valid() && mmap_scale_ != nullptr &&
            !scale_direct_active_.load(std::memory_order_acquire)) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(mmap_scale_);
            const uintptr_t b = a & ~static_cast<uintptr_t>(4095);
            (void) ::madvise(reinterpret_cast<void*>(b), static_cast<size_t>(scale_bytes_) + (a - b), MADV_RANDOM);
        }
#else
        (void) cfg;
#endif
    }

    void close_direct() {
        direct_active_.store(false, std::memory_order_release);
        scale_direct_active_.store(false, std::memory_order_release);
#if defined(__linux__)
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
        if (scale_direct_fd_ >= 0) {
            ::close(scale_direct_fd_);
            scale_direct_fd_ = -1;
        }
#endif
    }

#if defined(__linux__)
    int direct_fd_ = -1;
    int scale_direct_fd_ = -1;
    std::atomic<bool> direct_fallback_logged_{false};
    std::atomic<bool> scale_fallback_logged_{false};
#endif

    os::fd_t fallback_fd_ = os::kBadFd;
    os::fd_t scale_fallback_fd_ = os::kBadFd;
    const uint8_t* mmap_table_ = nullptr;
    uint64_t table_bytes_ = 0;
    uint64_t total_rows_ = 0;
    size_t row_bytes_ = 0;
    uint64_t table_base_off_ = 0;
    std::string table_path_;

    const uint8_t* mmap_scale_ = nullptr;
    uint64_t scale_bytes_ = 0;
    size_t scale_row_bytes_ = 0;
    uint64_t scale_base_off_ = 0;
    std::string scale_path_;
    bool has_scales_ = false;
    size_t entry_bytes_ = 0;
    bool initialized_ = false;

    std::atomic<bool> direct_active_{false};
    std::atomic<bool> scale_direct_active_{false};
    std::atomic<bool> odirect_refused_{false};
    std::atomic<uint64_t> no_lru_lookups_{0};
    std::atomic<uint64_t> direct_reads_{0};
    std::atomic<uint64_t> mmap_reads_{0};
    std::atomic<uint64_t> pread_reads_{0};
    std::atomic<uint64_t> pinned_scale_hits_{0};

    PinnedScaleBuffer pinned_scales_;
    EngramLruCache lru_;
};

/// Rows already fetched: key -> `bytes` of payload, at most `cap` rows (grown on demand in blocks), clock eviction.
/// Not thread-safe (the caller locks). Kept as the legacy default when DS4_ENGRAM_LRU_MB is 0 / unset.
class EgRowCache {
public:
    void init(size_t cap, size_t bytes) {
        cap_ = cap;
        bytes_ = bytes;
        if (cap > 0) map_.reserve((std::min)(cap, static_cast<size_t>(1u << 20)));
    }
    size_t capacity() const { return cap_; }
    size_t size() const { return keys_.size(); }
    size_t row_bytes() const { return bytes_; }
    /// The row's payload, or nullptr (a hit marks it recently used).
    const uint8_t* find(uint64_t key) {
        const auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        ref_[it->second] = 1;
        return at(it->second);
    }
    /// Room for key's payload (the caller fills it): a new slot while below capacity, else the clock's victim.
    uint8_t* put(uint64_t key) {
        if (cap_ == 0 || bytes_ == 0) return nullptr;
        const auto it = map_.find(key);
        if (it != map_.end()) return at(it->second);
        uint32_t s;
        if (keys_.size() < cap_) {
            s = (uint32_t) keys_.size();
            if (s % kBlock == 0) blocks_.emplace_back(new uint8_t[(size_t) kBlock * bytes_]);
            keys_.push_back(key);
            ref_.push_back(0);
        } else {
            while (ref_[hand_]) {   // (a second chance for rows used since the hand last passed)
                ref_[hand_] = 0;
                hand_ = (hand_ + 1) % (uint32_t) cap_;
            }
            s = hand_;
            hand_ = (hand_ + 1) % (uint32_t) cap_;
            map_.erase(keys_[s]);
            keys_[s] = key;
            ref_[s] = 0;
        }
        map_.emplace(key, s);
        return at(s);
    }

private:
    static constexpr uint32_t kBlock = 4096;
    uint8_t* at(uint32_t s) { return blocks_[s / kBlock].get() + (size_t) (s % kBlock) * bytes_; }
    size_t cap_ = 0, bytes_ = 0;
    uint32_t hand_ = 0;
    std::unordered_map<uint64_t, uint32_t> map_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
};

/// One row to fetch: its codes to dst, its scales to scales.  mx8: n bytes at off of a file, [scale, 32 codes] blocks
/// (a GGUF's MXFP8 row); else n code bytes at off and n2 scale bytes at off2 of file2 (two reads; n2 0: none - a
/// GGUF's Q6_K row, its scales inside its n bytes).
struct EgRead {
    int file = -1;
    uint64_t off = 0;
    uint32_t n = 0;
    uint8_t* dst = nullptr;
    uint8_t* scales = nullptr;
    bool mx8 = false;
    int file2 = -1;
    uint64_t off2 = 0;
    uint32_t n2 = 0;
    uint64_t key = 0;
};

/// Reusable power-of-two open-addressed generation-stamped flat hash table for per-batch Engram row dedup.
/// Eliminates per-step std::unordered_map heap allocations and memset overhead: steady-state reset() is O(1)
/// (single integer increment, handling UINT32_MAX wraparound by zeroing slot_gen_). Load factor stays <= 0.5.
class EgDedupTable {
public:
    static inline uint64_t hash_key(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    void reset(size_t expected_entries) {
        const size_t max_entries = (std::numeric_limits<size_t>::max)() / 2u;
        const size_t clamped = expected_entries > max_entries ? max_entries : expected_entries;
        const size_t need = clamped * 2u;
        if (keys_.empty() || need > keys_.size()) {
            const size_t cap = next_pow2((std::max)(static_cast<size_t>(16u), need));
            slot_gen_.assign(cap, 0u);
            keys_.resize(cap);
            vals_.resize(cap);
            mask_ = cap - 1u;
            gen_ = 1u;
            count_ = 0u;
            return;
        }
        ++gen_;
        if (gen_ == 0u) {
            std::fill(slot_gen_.begin(), slot_gen_.end(), 0u);
            gen_ = 1u;
        }
        count_ = 0u;
    }

    /// Returns existing canonical read index (>= 0) if key is already present, else inserts (key, value) and returns -1.
    int find_or_insert(uint64_t key, int value) {
        if (keys_.empty()) grow_rehash(16u);
        size_t idx = static_cast<size_t>(hash_key(key)) & mask_;
        while (slot_gen_[idx] == gen_) {
            if (keys_[idx] == key) return vals_[idx];
            idx = (idx + 1u) & mask_;
        }
        if ((count_ + 1u) * 2u > keys_.size()) {
            const size_t new_cap = keys_.size() * 2u;
            if (new_cap > keys_.size()) {
                grow_rehash(new_cap);
                idx = static_cast<size_t>(hash_key(key)) & mask_;
                while (slot_gen_[idx] == gen_) idx = (idx + 1u) & mask_;
            }
        }
        slot_gen_[idx] = gen_;
        keys_[idx] = key;
        vals_[idx] = value;
        ++count_;
        return -1;
    }

    size_t capacity() const { return keys_.size(); }
    size_t size() const { return count_; }
    uint32_t generation() const { return gen_; }
    const uint64_t* keys_data() const { return keys_.data(); }
    void set_generation_for_test(uint32_t g) { gen_ = g; }

private:
    static size_t next_pow2(size_t x) {
        size_t p = 16u;
        const size_t max_pow2 = static_cast<size_t>(1u) << (sizeof(size_t) * 8u - 1u);
        while (p < x && p < max_pow2) p <<= 1u;
        return p;
    }

    void grow_rehash(size_t new_cap) {
        std::vector<uint32_t> ngen(new_cap, 0u);
        std::vector<uint64_t> nkeys(new_cap);
        std::vector<int> nvals(new_cap);
        const size_t nmask = new_cap - 1u;
        const size_t old_cap = keys_.size();
        for (size_t i = 0; i < old_cap; ++i) {
            if (slot_gen_[i] == gen_) {
                size_t j = static_cast<size_t>(hash_key(keys_[i])) & nmask;
                while (ngen[j] != 0u) j = (j + 1u) & nmask;
                ngen[j] = 1u;
                nkeys[j] = keys_[i];
                nvals[j] = vals_[i];
            }
        }
        slot_gen_.swap(ngen);
        keys_.swap(nkeys);
        vals_.swap(nvals);
        mask_ = nmask;
        gen_ = 1u;
    }

    std::vector<uint32_t> slot_gen_;
    std::vector<uint64_t> keys_;
    std::vector<int> vals_;
    size_t mask_ = 0;
    size_t count_ = 0;
    uint32_t gen_ = 0;
};

/// A batch of rows (one Engram layer of a window): reads, the other places a row read once goes, and its state.
struct EgBatch {
    std::vector<EgRead> reads;
    std::vector<std::pair<int, std::pair<uint8_t*, uint8_t*>>> dups;   // read i -> another (codes, scales)
    std::vector<uint8_t> ok;                                            // 0 pending/failed, 1 read, 2 sorted duplicate
    EgDedupTable dedup;                                                 // reusable per-batch dedup table (single-owner)
    std::atomic<int> left{0};                                           // reads not yet done
    std::atomic<int> post{0};                                           // 0 pending, 1 finishing, 2 finished
    int64_t t0 = 0;                                                     // submitted (now_ns())
    std::atomic<int64_t> t1{0};                                         // the last read done
    bool live = false;                                                  // submitted and not yet finished
    bool uring = false;                                                 // submitted to EgReader's io_uring ring
    int64_t lookups = 0;                                                // logical lookups before sorted dedup
    int io_reads = 0;                                                   // canonical read attempts submitted (after dedup)
    void clear() {
        reads.clear();
        dups.clear();
        ok.clear();
        left.store(0);
        post.store(0);
        live = false;
        uring = false;
        lookups = 0;
        io_reads = 0;
    }
};

/// Off-critical-path background inserter for EngramLruCache.
/// Copies missed rows by value into a bounded pre-allocated contiguous ring buffer so decode/eg_finish()
/// never stalls on 48+ GiB anonymous-mmap demand page faults, TLB misses, or 64-stripe LRU mutex contention.
/// Drop-on-full policy ensures the LRU never back-pressures decode. Safe for concurrent multi-producer enqueue.
class EngramAsyncInserter {
public:
    static constexpr size_t kDefaultQueueCap = 4096u;
    static constexpr size_t kMinQueueCap = 1u;
    static constexpr size_t kMaxQueueCap = 1u << 20;
    static constexpr size_t kDrainBatch = 64u;

    EngramAsyncInserter() = default;
    EngramAsyncInserter(const EngramAsyncInserter&) = delete;
    EngramAsyncInserter& operator=(const EngramAsyncInserter&) = delete;
    ~EngramAsyncInserter() { stop(false); }

    static size_t parse_queue_cap(const char* env, size_t default_cap = kDefaultQueueCap) {
        const size_t def = (std::max)(kMinQueueCap, (std::min)(kMaxQueueCap, default_cap));
        if (env == nullptr || *env == '\0') return def;
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(env, &end, 10);
        if (end == env) return def;
        while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end != '\0') return def;
        if (errno == ERANGE) return v < 0 ? kMinQueueCap : kMaxQueueCap;
        if (v < static_cast<long long>(kMinQueueCap)) return kMinQueueCap;
        if (v > static_cast<long long>(kMaxQueueCap)) return kMaxQueueCap;
        return static_cast<size_t>(v);
    }

    bool start(EngramLruCache* target, size_t entry_bytes, size_t queue_cap = kDefaultQueueCap) {
        stop(false);
        if (target == nullptr || !target->enabled() || entry_bytes == 0 || queue_cap == 0) return false;
        const size_t cap = (std::max)(kMinQueueCap, (std::min)(kMaxQueueCap, queue_cap));
        if (cap > (std::numeric_limits<size_t>::max)() / entry_bytes) return false;
        const size_t drain_cap = (std::min)(cap, kDrainBatch);

        try {
            meta_.assign(cap, SlotMeta{});
            payload_.assign(cap * entry_bytes, 0u);
            drain_meta_.assign(drain_cap, SlotMeta{});
            drain_payload_.assign(drain_cap * entry_bytes, 0u);
        } catch (...) {
            meta_.clear();
            payload_.clear();
            drain_meta_.clear();
            drain_payload_.clear();
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            target_ = target;
            entry_bytes_ = entry_bytes;
            cap_ = cap;
            drain_cap_ = drain_cap;
            head_ = 0u;
            tail_ = 0u;
            count_ = 0u;
            in_flight_ = 0u;
            stop_ = false;
            dropped_.store(0u, std::memory_order_relaxed);
            enqueued_.store(0u, std::memory_order_relaxed);
            inserted_.store(0u, std::memory_order_relaxed);
            running_.store(false, std::memory_order_release);
            try {
                worker_ = std::thread([this] { worker_loop(); });
            } catch (...) {
                stop_ = true;
                target_ = nullptr;
                running_.store(false, std::memory_order_release);
                throw;
            }
            running_.store(true, std::memory_order_release);
        }
        return true;
    }

    /// Stops and joins the background worker thread. Must be called BEFORE target EngramLruCache::close().
    /// If drain is false (default), queued unstarted entries are discarded so shutdown never faults cold pages.
    void stop(bool drain = false) {
        if (drain) flush();
        std::thread th;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_.load(std::memory_order_relaxed) && !worker_.joinable()) return;
            stop_ = true;
            if (!drain) {
                head_ = 0u;
                tail_ = 0u;
                count_ = 0u;
            }
            running_.store(false, std::memory_order_release);
            th = std::move(worker_);
        }
        cv_.notify_all();
        if (th.joinable()) th.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_cv_.notify_all();
            target_ = nullptr;
        }
    }

    /// Blocks until every entry currently queued or in-flight has been inserted into target.
    void flush() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!running_.load(std::memory_order_acquire)) return;
        if (count_ > 0u) cv_.notify_one();
        done_cv_.wait(lk, [&] {
            return !running_.load(std::memory_order_relaxed) || (count_ == 0u && in_flight_ == 0u);
        });
    }

    void notify() { cv_.notify_one(); }

    /// Copies one row by value into the ring buffer. Returns false and increments dropped_ if full or invalid.
    bool enqueue(uint64_t key, const uint8_t* codes, size_t code_bytes, const uint8_t* scales, size_t scale_bytes,
                 bool notify_now = true) {
        if (!running_.load(std::memory_order_acquire)) return false;
        if ((code_bytes > 0u && codes == nullptr) || (scale_bytes > 0u && scales == nullptr)) return false;
        bool queued = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_.load(std::memory_order_relaxed) || stop_) return false;
            if (code_bytes > entry_bytes_ || scale_bytes > entry_bytes_ - code_bytes) return false;
            if (count_ >= cap_) {
                dropped_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            write_slot_locked(key, codes, code_bytes, scales, scale_bytes);
            enqueued_.fetch_add(1u, std::memory_order_relaxed);
            queued = true;
        }
        if (queued && notify_now) cv_.notify_one();
        return queued;
    }

    /// Copies all successful canonical reads (b.ok[i] == 1) from b by value into the ring buffer.
    /// Returns the number of entries enqueued. Excess entries when full are dropped without blocking.
    size_t enqueue_batch(const EgBatch& b, size_t code_bytes, size_t scale_bytes, bool notify_now = true) {
        if (!running_.load(std::memory_order_acquire)) return 0u;
        const size_t n = b.reads.size();
        if (n == 0u || b.ok.size() < n) return 0u;
        size_t added = 0u;
        size_t dropped_here = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_.load(std::memory_order_relaxed) || stop_) return 0u;
            if (code_bytes > entry_bytes_ || scale_bytes > entry_bytes_ - code_bytes) return 0u;
            for (size_t i = 0; i < n; ++i) {
                if (b.ok[i] != 1u) continue;
                if (count_ >= cap_) {
                    ++dropped_here;
                    continue;
                }
                const EgRead& r = b.reads[i];
                const size_t cb = (r.dst != nullptr) ? code_bytes : 0u;
                const size_t sb = (r.scales != nullptr) ? scale_bytes : 0u;
                write_slot_locked(r.key, r.dst, cb, r.scales, sb);
                ++added;
            }
            if (added > 0u) enqueued_.fetch_add(added, std::memory_order_relaxed);
            if (dropped_here > 0u) dropped_.fetch_add(dropped_here, std::memory_order_relaxed);
        }
        if (added > 0u && notify_now) cv_.notify_one();
        return added;
    }

    /// Predicate deciding whether a finished batch should enqueue into the bounded async LRU ring.
    /// Restricts async insertion to accounted small/decode batches that fit within the ring cap so
    /// read-ahead/prefetch (!account) and large prefill chunks insert synchronously without dropping rows.
    static bool should_async_insert(bool use_lru, bool account, bool running, size_t n_reads, size_t qcap) {
        return use_lru && account && running && qcap > 0u && n_reads <= qcap;
    }

    bool should_use(bool account, size_t n_reads) const {
        const bool run = running();
        return should_async_insert(true, account, run, n_reads, run ? cap_ : 0u);
    }

    bool running() const { return running_.load(std::memory_order_acquire); }
    size_t queue_cap() const { return cap_; }
    size_t ring_bytes() const { return meta_.size() * sizeof(SlotMeta) + payload_.size(); }
    uint64_t enqueued() const { return enqueued_.load(std::memory_order_relaxed); }
    uint64_t inserted() const { return inserted_.load(std::memory_order_relaxed); }
    uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
    size_t pending() const {
        std::lock_guard<std::mutex> lk(mu_);
        return count_ + in_flight_;
    }

private:
    struct SlotMeta {
        uint64_t key = 0;
        uint32_t code_bytes = 0;
        uint32_t scale_bytes = 0;
    };

    void write_slot_locked(uint64_t key, const uint8_t* codes, size_t code_bytes, const uint8_t* scales,
                           size_t scale_bytes) {
        const size_t slot = tail_;
        meta_[slot] = SlotMeta{key, static_cast<uint32_t>(code_bytes), static_cast<uint32_t>(scale_bytes)};
        uint8_t* dst = payload_.data() + slot * entry_bytes_;
        if (code_bytes > 0u) std::memcpy(dst, codes, code_bytes);
        if (scale_bytes > 0u) std::memcpy(dst + code_bytes, scales, scale_bytes);
        tail_ = (tail_ + 1u == cap_) ? 0u : (tail_ + 1u);
        ++count_;
    }

    void worker_loop() {
        for (;;) {
            size_t take = 0u;
            EngramLruCache* target = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || count_ > 0u; });
                if (count_ == 0u) {
                    if (stop_) break;
                    continue;
                }
                take = (std::min)(count_, drain_cap_);
                for (size_t i = 0; i < take; ++i) {
                    const size_t slot = head_;
                    const SlotMeta m = meta_[slot];
                    drain_meta_[i] = m;
                    const size_t bytes = static_cast<size_t>(m.code_bytes) + static_cast<size_t>(m.scale_bytes);
                    if (bytes > 0u) {
                        std::memcpy(drain_payload_.data() + i * entry_bytes_, payload_.data() + slot * entry_bytes_,
                                    bytes);
                    }
                    head_ = (head_ + 1u == cap_) ? 0u : (head_ + 1u);
                }
                count_ -= take;
                in_flight_ += take;
                target = target_;
            }
            if (target != nullptr) {
                for (size_t i = 0; i < take; ++i) {
                    const SlotMeta& m = drain_meta_[i];
                    const uint8_t* src = drain_payload_.data() + i * entry_bytes_;
                    const uint8_t* codes = m.code_bytes > 0u ? src : nullptr;
                    const uint8_t* scales = m.scale_bytes > 0u ? (src + m.code_bytes) : nullptr;
                    target->insert_split(m.key, codes, m.code_bytes, scales, m.scale_bytes);
                }
                inserted_.fetch_add(take, std::memory_order_relaxed);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_ -= take;
                if (count_ == 0u && in_flight_ == 0u) done_cv_.notify_all();
            }
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    bool stop_ = false;
    EngramLruCache* target_ = nullptr;
    size_t entry_bytes_ = 0;
    size_t cap_ = 0;
    size_t drain_cap_ = 0;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t count_ = 0;
    size_t in_flight_ = 0;
    std::vector<SlotMeta> meta_;
    std::vector<uint8_t> payload_;
    std::vector<SlotMeta> drain_meta_;
    std::vector<uint8_t> drain_payload_;
    std::atomic<uint64_t> enqueued_{0};
    std::atomic<uint64_t> inserted_{0};
    std::atomic<uint64_t> dropped_{0};
};

/// The reader's threads: each read on whichever is free, in submission order, with that thread's own file handles.
/// A batch submitted `low` (read ahead of need: a prompt's next part) waits behind every other one - its reads only
/// where no other is queued.
class EgReader {
public:
    ~EgReader() {
        stop();
        close_linux_odirect();
        clear_pinned_scales();
#if !defined(_WIN32)
        for (auto& r : ram_) { ::munlock(r.base, r.mapped); os::unmap(r.base, r.mapped); }
#endif
    }
    // A successful preload is fully resident and locked. In RAM mode a missing range is an error.
    bool pin_range(const std::string& path, int file, uint64_t off, uint64_t n, std::string& err) {
#if defined(_WIN32)
        err = "Engram RAM mode requires Linux"; return false;
#else
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (file < 0 || n == 0 || page_size <= 0) { err = "Engram RAM: invalid file or range"; return false; }
        const uint64_t page = (uint64_t) page_size, begin = off - off % page;
        if (n > std::numeric_limits<size_t>::max() - (off - begin) ||
            begin > (uint64_t) std::numeric_limits<off_t>::max()) {
            err = "Engram RAM: range is too large"; return false;
        }
        const size_t length = (size_t) (off - begin + n);
        const os::fd_t fd = os::open_ro(path);
        if (fd == os::kBadFd) { err = "Engram RAM: cannot open " + path; return false; }
        const uint64_t bytes = os::file_size(fd);
        if (off > bytes || n > bytes - off) {
            os::close_fd(fd); err = "Engram RAM: range exceeds the file"; return false;
        }
        void* raw = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, (int) fd, (off_t) begin);
        uint8_t* base = (uint8_t*) raw;
        const size_t chunk = EngramPinPlan::kChunk;
        auto lock_failed = [&](int code) {
            // (#836: the distro default of 8 MB fails at the first chunk; say what the limit is and the durable fix)
            std::string lim = "unknown";
            struct rlimit rl{};
            if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0)
                lim = rl.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string((unsigned long long) rl.rlim_cur >> 10) + " KiB";
            err = "Engram RAM: mlock failed: " + std::string(std::strerror(code)) +
                  "; check available RAM and RLIMIT_MEMLOCK (ulimit -l is " + lim + "; to raise it for good add "
                  "'<user> soft memlock unlimited' and '<user> hard memlock unlimited' to a file in "
                  "/etc/security/limits.d/ and log in again)";
        };
        auto progress = [&](size_t pos) {
            if ((pos / chunk) % 32 == 0 || pos + chunk >= length)
                std::fprintf(stderr, "ds4: Engram RAM file %d locked %.2f / %.2f GB\n", file,
                             (double) std::min(pos + chunk, length) / 1e9, (double) length / 1e9);
        };
#if defined(__linux__)
        const char* v = std::getenv("MAYA_DS4_ENGRAM_PIN_THREADS");
        const int pin_threads = parse_engram_pin_threads(v ? v : std::getenv("DS4_ENGRAM_PIN_THREADS"));
        if (pin_threads > 1 && raw != MAP_FAILED) {
            // Concurrent mlock calls serialize on the mmap write lock. Only pread runs in parallel.
            std::atomic<int> read_error{0};
            auto prefetch = [&](uint64_t at, size_t size, const std::atomic<bool>& abort) {
                constexpr size_t kScratch = 1u << 20;
                thread_local std::unique_ptr<uint8_t[]> buf(new uint8_t[kScratch]);
                if (abort) return false;
                (void) ::posix_fadvise((int) fd, (off_t) at, (off_t) size, POSIX_FADV_WILLNEED);
                while (size) {
                    if (abort) return false;
                    const ssize_t got = ::pread((int) fd, buf.get(), std::min(size, kScratch), (off_t) at);
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) { read_error = got < 0 ? errno : EIO; return false; }
                    at += (size_t) got;
                    size -= (size_t) got;
                }
                return true;
            };
            int lock_error = 0;
            auto pin = [&](size_t pos, size_t size) {
                if (::mlock(base + pos, size) != 0) { lock_error = errno; return false; }
                progress(pos);
                return true;
            };
            auto rollback = [&] { ::munlock(base, length); ::munmap(base, length); };
            const EngramPinPlan plan(begin, length, pin_threads);
            const bool ok = EngramPinWindow::run(plan, prefetch, pin, rollback);
            os::close_fd(fd);
            if (!ok) {
                if (lock_error) lock_failed(lock_error);
                else if (read_error) err = "Engram RAM: pread failed: " + std::string(std::strerror(read_error));
                else err = "Engram RAM: cannot start prefetch workers";
                return false;
            }
        } else
#endif
        {
            os::close_fd(fd);
            if (raw == MAP_FAILED) { err = "Engram RAM: mmap failed"; return false; }
            for (size_t pos = 0; pos < length; pos += chunk) {
                if (::mlock(base + pos, std::min(chunk, length - pos)) != 0) {
                    lock_failed(errno);
                    ::munlock(base, length); ::munmap(base, length); return false;
                }
                progress(pos);
            }
        }
        ram_.push_back({file, off, n, base, length, (size_t) (off - begin)});
        return true;
#endif
    }

    // Preload and pin an Engram scale tensor into anonymous RAM without polluting OS page cache.
    bool pin_scale_range(const std::string& path, int file, uint64_t off, uint64_t bytes, size_t row_bytes,
                         bool prefer_odirect, std::string& err) {
        if (file < 0) {
            err = "Engram pin scales: invalid file index";
            return false;
        }
        PinnedScaleBuffer sb;
        if (!sb.load(path, file, off, bytes, row_bytes, prefer_odirect, err)) return false;
        pinned_scales_.push_back(std::move(sb));
        return true;
    }

    void clear_pinned_scales() { pinned_scales_.clear(); }
    size_t pinned_scale_count() const { return pinned_scales_.size(); }
    uint64_t pinned_scale_bytes() const {
        uint64_t total = 0;
        for (const auto& ps : pinned_scales_) total += ps.bytes();
        return total;
    }
    bool pinned_scales_all_direct() const {
        if (pinned_scales_.empty()) return false;
        for (const auto& ps : pinned_scales_)
            if (!ps.loaded_direct()) return false;
        return true;
    }
    bool pinned_scales_all_mlocked() const {
        if (pinned_scales_.empty()) return false;
        for (const auto& ps : pinned_scales_)
            if (!ps.mlocked()) return false;
        return true;
    }

    // Opt-in Linux O_DIRECT file opening & startup probe for Engram files.
    // Returns the number of files with active O_DIRECT descriptors.
    size_t enable_linux_odirect(const std::vector<std::string>& paths, const std::vector<char>& want_direct,
                                const std::vector<uint64_t>& probe_offs, const std::vector<size_t>& probe_lens) {
        close_linux_odirect();
        linux_odirect_refused_.store(false, std::memory_order_relaxed);
#if defined(__linux__)
        const size_t nf = paths.size();
        if (nf == 0) return 0;
        linux_dfds_.assign(nf, -1);
        linux_paths_ = paths;
        linux_direct_active_.reset(new std::atomic<bool>[nf]);
        linux_fallback_logged_.reset(new std::atomic<bool>[nf]);
        n_linux_files_ = nf;
        size_t active_cnt = 0;
        for (size_t i = 0; i < nf; ++i) {
            linux_direct_active_[i].store(false, std::memory_order_relaxed);
            linux_fallback_logged_[i].store(false, std::memory_order_relaxed);
            if (i >= want_direct.size() || !want_direct[i]) continue;
            const uint64_t poff = i < probe_offs.size() ? probe_offs[i] : 0ULL;
            const size_t plen = (i < probe_lens.size() && probe_lens[i] > 0) ? probe_lens[i] : 256u;
            int err = 0;
            const int fd = detail::open_odirect_probed(paths[i], poff, plen, &err);
            if (fd >= 0) {
                linux_dfds_[i] = fd;
                linux_direct_active_[i].store(true, std::memory_order_release);
                ++active_cnt;
            } else {
                linux_odirect_refused_.store(true, std::memory_order_release);
                linux_fallback_logged_[i].store(true, std::memory_order_release);
                std::fprintf(stderr,
                             "ds4: an unbuffered (O_DIRECT) read of %s was refused (errno %d: %s) - "
                             "falling back to buffered/mmap reads\n",
                             paths[i].c_str(), err, std::strerror(err));
            }
        }
        if (linux_odirect_refused_.load(std::memory_order_acquire)) {
            close_linux_odirect();
            return 0;
        }
        return active_cnt;
#else
        (void) paths;
        (void) want_direct;
        (void) probe_offs;
        (void) probe_lens;
        return 0;
#endif
    }

    bool file_direct_active(size_t file) const {
#if defined(__linux__)
        return file < n_linux_files_ && linux_direct_active_ &&
               linux_direct_active_[file].load(std::memory_order_acquire);
#else
        (void) file;
        return false;
#endif
    }

    size_t direct_active_files() const {
#if defined(__linux__)
        size_t cnt = 0;
        for (size_t i = 0; i < n_linux_files_; ++i) {
            if (linux_direct_active_ && linux_direct_active_[i].load(std::memory_order_acquire)) ++cnt;
        }
        return cnt;
#else
        return 0;
#endif
    }

    bool odirect_refused() const { return linux_odirect_refused_.load(std::memory_order_acquire); }
    uint64_t direct_reads() const { return direct_reads_.load(std::memory_order_relaxed); }
    uint64_t buffered_reads() const { return buffered_reads_.load(std::memory_order_relaxed); }
    uint64_t pinned_scale_hits() const { return pinned_scale_hits_.load(std::memory_order_relaxed); }

    static constexpr uint32_t kUringEntries = 2048u;
    static constexpr size_t kUringSlotBytes = 8192u;  // 2 x 4 KiB covers any <=4 KiB row crossing one 4 KiB boundary
    static constexpr size_t kUringMaxIovBytes = (1ULL << 30);  // 1 GiB max per kernel iovec
    static constexpr size_t kUringMaxIov =
#if defined(__linux__) && defined(UIO_MAXIOV)
        (UIO_MAXIOV < 1024 ? static_cast<size_t>(UIO_MAXIOV) : 1024u);
#else
        1024u;
#endif
    static constexpr uint8_t kUringMaxTransientRetries = 2u;
    static constexpr uint8_t kUringMaxShortRetries = 4u;

    struct UringOptions {
        int fixed_bufs = -1;            // -1 = env DS4_ENGRAM_IOURING_FIXED (default 1), 0 = off, 1 = on
        size_t max_fixed_bytes = 0;     // 0 = auto (full pool stepped down to RLIMIT_MEMLOCK), >0 = cap
        bool force_reg_fail = false;    // unit-test hook: simulate IORING_REGISTER_BUFFERS failure (ENOMEM)
        bool quiet = false;             // suppress startup stderr log (used by repeated test/bench loops)
    };

    bool enable_linux_uring(int* err_out = nullptr) {
        UringOptions opts;
        return enable_linux_uring(err_out, opts);
    }

    bool enable_linux_uring(int* err_out, const UringOptions& opts) {
        close_linux_uring();
#if MAYA_HAVE_IO_URING
        if (direct_active_files() == 0) {
            if (err_out != nullptr) *err_out = EINVAL;
            return false;
        }
        struct io_uring_params p {};
        const int rfd = static_cast<int>(::syscall(__NR_io_uring_setup, kUringEntries, &p));
        if (rfd < 0) {
            if (err_out != nullptr) *err_out = errno;
            return false;
        }
        const size_t sq_ring_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(unsigned);
        const size_t cq_ring_sz = p.cq_off.cqes + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        const size_t sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        void* sq_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd,
                              IORING_OFF_SQ_RING);
        void* cq_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd,
                              IORING_OFF_CQ_RING);
        void* sqes_ptr =
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
        void* pool = nullptr;
        const size_t pool_sz = static_cast<size_t>(kUringEntries) * kUringSlotBytes;
        const bool pool_ok =
            (::posix_memalign(&pool, static_cast<size_t>(kEngramDirectAlign), pool_sz) == 0 && pool != nullptr);
        if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || sqes_ptr == MAP_FAILED || !pool_ok) {
            const int saved = errno != 0 ? errno : ENOMEM;
            if (pool != nullptr) std::free(pool);
            if (sqes_ptr != MAP_FAILED) ::munmap(sqes_ptr, sqes_sz);
            if (cq_ptr != MAP_FAILED) ::munmap(cq_ptr, cq_ring_sz);
            if (sq_ptr != MAP_FAILED) ::munmap(sq_ptr, sq_ring_sz);
            ::close(rfd);
            if (err_out != nullptr) *err_out = saved;
            return false;
        }
        std::memset(pool, 0, pool_sz);

        const bool want_fixed =
            opts.fixed_bufs >= 0 ? (opts.fixed_bufs != 0)
                                 : EngramIo::parse_bool_env(std::getenv("DS4_ENGRAM_IOURING_FIXED"), true);
        bool fixed_ok = false;
        size_t fixed_bytes = 0;
        uint32_t fixed_slots = 0;
        uint32_t fixed_buf_cnt = 0;
        uint32_t fixed_slots_per_iov = 1u;
        int fixed_err = 0;
        struct rlimit rl {};
        const bool have_rl = (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
        if (want_fixed) {
            if (opts.force_reg_fail) {
                fixed_err = ENOMEM;
            } else {
                const size_t raw_cap =
                    (opts.max_fixed_bytes > 0 && opts.max_fixed_bytes < pool_sz) ? opts.max_fixed_bytes : pool_sz;
                const size_t cap_bytes = (raw_cap / kUringSlotBytes) * kUringSlotBytes;
                std::vector<size_t> candidates;
                auto push_cand = [&](size_t b) {
                    const size_t aligned = (b / kUringSlotBytes) * kUringSlotBytes;
                    if (aligned < kUringSlotBytes) return;
                    if (candidates.empty() || aligned < candidates.back()) candidates.push_back(aligned);
                };
                if (cap_bytes >= kUringSlotBytes) push_cand(cap_bytes);
                if (have_rl && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < cap_bytes) {
                    push_cand(static_cast<size_t>(rl.rlim_cur));
                }
                size_t step = candidates.empty() ? 0u : candidates.back();
                while (step >= 2u * kUringSlotBytes) {
                    step /= 2u;
                    push_cand(step);
                }

                const size_t slots_per_iov_raw = kUringMaxIovBytes / kUringSlotBytes;
                const uint32_t slots_per_iov = static_cast<uint32_t>(
                    (std::max)(static_cast<size_t>(1u),
                               (std::min)(slots_per_iov_raw, static_cast<size_t>(kUringEntries))));
                const size_t iov_max_bytes = static_cast<size_t>(slots_per_iov) * kUringSlotBytes;
                std::vector<struct iovec> iovs;
                if (candidates.empty()) {
                    fixed_err = EINVAL;
                }
                for (size_t try_bytes : candidates) {
                    iovs.clear();
                    size_t off = 0;
                    while (off < try_bytes && iovs.size() < kUringMaxIov) {
                        const size_t chunk = (std::min)(iov_max_bytes, try_bytes - off);
                        struct iovec iv {};
                        iv.iov_base = static_cast<uint8_t*>(pool) + off;
                        iv.iov_len = chunk;
                        iovs.push_back(iv);
                        off += chunk;
                    }
                    if (off != try_bytes || iovs.empty()) {
                        fixed_err = EINVAL;
                        break;
                    }
                    const long reg = ::syscall(__NR_io_uring_register, rfd, IORING_REGISTER_BUFFERS, iovs.data(),
                                               static_cast<unsigned>(iovs.size()));
                    if (reg == 0) {
                        fixed_ok = true;
                        fixed_bytes = try_bytes;
                        fixed_slots = static_cast<uint32_t>(try_bytes / kUringSlotBytes);
                        fixed_buf_cnt = static_cast<uint32_t>(iovs.size());
                        fixed_slots_per_iov = slots_per_iov;
                        fixed_err = 0;
                        break;
                    }
                    fixed_err = errno != 0 ? errno : EIO;
                    if (fixed_err != ENOMEM && fixed_err != EOVERFLOW && fixed_err != E2BIG) break;
                }
            }
        }

        if (!opts.quiet) {
            if (!want_fixed) {
                std::fprintf(stderr,
                             "ds4: engram io_uring fixed_bufs=off (DS4_ENGRAM_IOURING_FIXED=0, using IORING_OP_READ)\n");
            } else if (fixed_ok) {
                std::string lim = "unknown";
                if (have_rl) {
                    lim = rl.rlim_cur == RLIM_INFINITY
                              ? "unlimited"
                              : (std::to_string(static_cast<unsigned long long>(rl.rlim_cur >> 10)) + " KiB");
                }
                std::fprintf(stderr,
                             "ds4: engram io_uring fixed_bufs=on (bufs=%u, bytes=%zu, slots=%u/%u, memlock=%s, "
                             "DS4_ENGRAM_IOURING_FIXED=1)\n",
                             fixed_buf_cnt, fixed_bytes, fixed_slots, kUringEntries, lim.c_str());
            } else {
                std::fprintf(stderr,
                             "ds4: engram io_uring fixed_bufs=fallback (errno %d: %s, using IORING_OP_READ)\n",
                             fixed_err, std::strerror(fixed_err));
            }
        }

        std::lock_guard<std::mutex> lk(uring_mu_);
        uring_fd_ = rfd;
        uring_sq_ptr_ = sq_ptr;
        uring_sq_sz_ = sq_ring_sz;
        uring_cq_ptr_ = cq_ptr;
        uring_cq_sz_ = cq_ring_sz;
        uring_sqes_ = static_cast<struct io_uring_sqe*>(sqes_ptr);
        uring_sqes_sz_ = sqes_sz;
        uring_sq_head_ = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.head);
        uring_sq_tail_ = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.tail);
        uring_sq_mask_ = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.ring_mask);
        uring_sq_array_ = reinterpret_cast<unsigned*>(static_cast<char*>(sq_ptr) + p.sq_off.array);
        uring_cq_head_ = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.head);
        uring_cq_tail_ = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.tail);
        uring_cq_mask_ = reinterpret_cast<unsigned*>(static_cast<char*>(cq_ptr) + p.cq_off.ring_mask);
        uring_cqes_ = reinterpret_cast<struct io_uring_cqe*>(static_cast<char*>(cq_ptr) + p.cq_off.cqes);
        uring_sq_entries_ = p.sq_entries;
        uring_pool_ = static_cast<uint8_t*>(pool);
        uring_pool_sz_ = pool_sz;
        uring_fixed_registered_ = fixed_ok;
        uring_fixed_runtime_off_.store(false, std::memory_order_relaxed);
        uring_fixed_bytes_.store(fixed_bytes, std::memory_order_relaxed);
        uring_fixed_slots_.store(fixed_slots, std::memory_order_relaxed);
        uring_fixed_buf_cnt_.store(fixed_buf_cnt, std::memory_order_relaxed);
        uring_fixed_slots_per_iov_ = fixed_slots_per_iov;
        uring_fixed_errno_.store(fixed_err, std::memory_order_relaxed);
        uring_fixed_active_.store(fixed_ok, std::memory_order_release);
        uring_in_flight_ = 0u;
        uring_meta_.assign(kUringEntries, UringSlotMeta{});
        uring_free_fixed_.clear();
        uring_free_unfixed_.clear();
        uring_free_fixed_.reserve(fixed_slots);
        uring_free_unfixed_.reserve(kUringEntries - fixed_slots);
        for (uint32_t i = fixed_slots; i > 0u; --i) uring_free_fixed_.push_back(i - 1u);
        for (uint32_t i = kUringEntries; i > fixed_slots; --i) uring_free_unfixed_.push_back(i - 1u);
        uring_bfds_.assign(linux_paths_.size(), os::kBadFd);
        uring_active_.store(true, std::memory_order_release);
        return true;
#else
        (void) opts;
        if (err_out != nullptr) *err_out = ENOSYS;
        return false;
#endif
    }

    bool uring_active() const {
#if MAYA_HAVE_IO_URING
        return uring_active_.load(std::memory_order_acquire);
#else
        return false;
#endif
    }
    bool uring_fixed_active() const {
#if MAYA_HAVE_IO_URING
        return uring_fixed_active_.load(std::memory_order_acquire) &&
               !uring_fixed_runtime_off_.load(std::memory_order_acquire);
#else
        return false;
#endif
    }
    uint32_t uring_entries() const { return kUringEntries; }
    size_t uring_slot_bytes() const { return kUringSlotBytes; }
    uint32_t uring_fixed_slots() const {
#if MAYA_HAVE_IO_URING
        return uring_fixed_slots_.load(std::memory_order_relaxed);
#else
        return 0u;
#endif
    }
    uint32_t uring_fixed_buf_count() const {
#if MAYA_HAVE_IO_URING
        return uring_fixed_buf_cnt_.load(std::memory_order_relaxed);
#else
        return 0u;
#endif
    }
    size_t uring_fixed_bytes() const {
#if MAYA_HAVE_IO_URING
        return uring_fixed_bytes_.load(std::memory_order_relaxed);
#else
        return 0u;
#endif
    }
    int uring_fixed_errno() const {
#if MAYA_HAVE_IO_URING
        return uring_fixed_errno_.load(std::memory_order_relaxed);
#else
        return ENOSYS;
#endif
    }
    uint64_t uring_reads() const { return uring_reads_.load(std::memory_order_relaxed); }
    uint64_t uring_fixed_reads() const { return uring_fixed_reads_.load(std::memory_order_relaxed); }
    uint64_t uring_unfixed_reads() const { return uring_unfixed_reads_.load(std::memory_order_relaxed); }
    uint64_t uring_retries() const { return uring_retries_.load(std::memory_order_relaxed); }
    uint64_t uring_fallbacks() const { return uring_fallbacks_.load(std::memory_order_relaxed); }

    void require_ram() { ram_only_ = true; }
    /// direct[i]: file i read unbuffered (Windows, a file nothing maps: os::open_unbuffered), else buffered
    void start(const std::vector<std::string>& paths, int threads, std::vector<char> direct = {}) {
        if (!th_.empty()) return;               // (already started: a second start is not a second set of readers)
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = false;
        }
        paths_ = paths;
        direct_ = std::move(direct);
        const int nth = (std::max)(0, threads);
        for (int i = 0; i < nth; ++i) th_.emplace_back([this] { loop(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
        th_.clear();
        close_linux_uring();
        close_linux_odirect();
        if (check_n_.load() > 0)
            std::fprintf(stderr, "ds4 Engram check (DS4_EG_CHECK): %lld rows read unbuffered, %lld differed from a buffered read\n",
                         (long long) check_n_.load(), (long long) check_bad_.load());
    }
    int threads() const { return (int) th_.size(); }
    bool ram_only() const { return ram_only_; }
    // prompt_table is the table's ordinal in execution order, or -1 for decode.
    void submit(EgBatch& b, bool low = false, int prompt_table = -1) {
        b.io_reads = (int) b.reads.size();
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.uring = false;
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int n = (int) b.reads.size();
        if (n == 0) return;
        if (th_.empty()) {                      // (no reader threads: every read fails instead of a divide by zero)
            b.left.store(0, std::memory_order_release);
            return;
        }
#if MAYA_HAVE_IO_URING
        static const bool eg_check = std::getenv("DS4_EG_CHECK") != nullptr;
        if ((!low || prompt_table >= 0) && !ram_only_ && !eg_check && uring_active_.load(std::memory_order_acquire) &&
            try_submit_uring(b, prompt_table, low)) {
            return;
        }
#else
        (void) prompt_table;
#endif
        // a token's rows one job each; a prompt chunk's in runs (fewer trips through the queue's lock)
        const int step = std::max(1, std::min(32, n / (int) (th_.size() * 4)));
        int jobs = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            std::deque<Job>& q = low ? qlo_ : q_;
            for (int i = 0; i < n; i += step, ++jobs) {
                Job j;
                j.b = &b;
                j.i0 = i;
                j.i1 = std::min(n, i + step);
                q.push_back(std::move(j));
            }
        }
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    void submit_zones(EgBatch& b, size_t zone, int prompt_table = 0) {
        const uint64_t align = direct_active_files() > 0 ? kEngramDirectAlign : 512ULL;
        constexpr uint64_t max_zone = 64ull << 20;
        zone = std::min<size_t>(zone, (size_t) max_zone);
        if (th_.empty() || ram_only_ || zone == 0 || b.reads.size() < 4096) {
            submit(b, false, prompt_table);
            return;
        }
        for (const EgRead& r : b.reads) {
            const bool scale_ok = (r.n2 == 0) || has_pinned_scale(r.file2, r.off2, r.n2);
            if (r.mx8 || !scale_ok || r.n == 0 || r.off > UINT64_MAX - r.n || r.off + r.n > UINT64_MAX - (align - 1)) {
                submit(b, false, prompt_table);
                return;
            }
            const uint64_t a0 = r.off - r.off % align;
            const uint64_t a1 = (r.off + r.n + align - 1) / align * align;
            if (a1 - a0 > max_zone || a1 - a0 > UINT32_MAX) {   // (one oversized row: buffered reads, no zone)
                submit(b, false, prompt_table);
                return;
            }
        }
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int64_t plan0 = now_ns();
        const size_t n = b.reads.size();
        std::vector<int> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = (int) i;
        static const bool force_std = [] {
            const char* s = std::getenv("DS4_EG_SORT_MODE");
            return s && std::strcmp(s, "std") == 0;
        }();
        static const bool force64 = [] {
            const char* s = std::getenv("DS4_EG_SORT_MODE");
            return s && std::strcmp(s, "radix64") == 0;
        }();
        static const bool profile = std::getenv("DS4_EG_PROFILE") != nullptr;
        static const bool dedup = [] {
            const char* s = std::getenv("DS4_EG_DEDUP");
            return !s || std::strcmp(s, "0") != 0;
        }();
        const char* sorted_by = "std";
        bool one_file = true;
        for (const EgRead& r : b.reads) one_file = one_file && r.file == b.reads.front().file;
        auto radix = [](auto& a, auto& tmp, int passes, auto key) {
            std::vector<uint32_t> count(65536);
            for (int pass = 0; pass < passes; ++pass) {
                std::fill(count.begin(), count.end(), 0);
                const int shift = pass * 16;
                for (const auto& x : a) ++count[(key(x) >> shift) & 65535];
                uint32_t sum = 0;
                for (uint32_t& c : count) {
                    const uint32_t v = c;
                    c = sum;
                    sum += v;
                }
                for (const auto& x : a) tmp[count[(key(x) >> shift) & 65535]++] = x;
                a.swap(tmp);
            }
        };
        if (one_file && !force_std) {
            const EgRead& first = b.reads.front();
            const uint64_t id0 = first.key >> 3, row_bytes = first.n;
            bool id32 = !force64 && row_bytes != 0 && id0 <= UINT32_MAX && first.off >= id0 * row_bytes;
            const uint64_t origin = id32 ? first.off - id0 * row_bytes : 0;
            if (id32) {
                for (const EgRead& r : b.reads) {
                    const uint64_t id = r.key >> 3;
                    if (id > UINT32_MAX || r.n != row_bytes || id > (UINT64_MAX - origin) / row_bytes ||
                        r.off != origin + id * row_bytes) {
                        id32 = false;
                        break;
                    }
                }
            }
            if (id32) {
                struct Item { uint32_t key, id; };
                std::vector<Item> a(n), tmp(n);
                for (size_t i = 0; i < n; ++i) a[i] = {(uint32_t) (b.reads[i].key >> 3), (uint32_t) i};
                radix(a, tmp, 2, [](const Item& x) { return x.key; });
                for (size_t i = 0; i < n; ++i) ids[i] = (int) a[i].id;
                sorted_by = "radix32";
            } else {
                struct Item { uint64_t key; uint32_t id, pad; };
                std::vector<Item> a(n), tmp(n);
                for (size_t i = 0; i < n; ++i) a[i] = {b.reads[i].off, (uint32_t) i, 0};
                int passes = 3;   // the model files are below 2^48 bytes; use the fourth pass if that ever changes
                for (const EgRead& r : b.reads)
                    if ((r.off >> 48) != 0) {
                        passes = 4;
                        break;
                    }
                radix(a, tmp, passes, [](const Item& x) { return x.key; });
                for (size_t i = 0; i < n; ++i) ids[i] = (int) a[i].id;
                sorted_by = "radix64";
            }
        } else {
            std::sort(ids.begin(), ids.end(), [&](int a, int c) {
                const EgRead& x = b.reads[(size_t) a];
                const EgRead& y = b.reads[(size_t) c];
                return x.file != y.file ? x.file < y.file : x.off < y.off;
            });
        }
        const int64_t plan1 = now_ns();
        if (dedup) {
            // Equal rows are adjacent after the offset/row-id sort. Keep the first original read as the canonical
            // destination, turn later destinations into the ordinary post-read copies, and submit only canonical rows.
            // State 2 keeps duplicates out of the cache-insertion loop; their destinations are filled from the canonical.
            std::vector<int> unique;
            unique.reserve(ids.size());
            for (int ri : ids) {
                const EgRead& r = b.reads[(size_t) ri];
                if (!unique.empty()) {
                    const int first = unique.back();
                    const EgRead& canonical = b.reads[(size_t) first];
                    if (canonical.key == r.key && canonical.file == r.file && canonical.off == r.off &&
                        canonical.n == r.n && canonical.file2 == r.file2 && canonical.off2 == r.off2 &&
                        canonical.n2 == r.n2) {
                        b.dups.push_back({first, {r.dst, r.scales}});
                        b.ok[(size_t) ri] = 2;
                        continue;
                    }
                }
                unique.push_back(ri);
            }
            ids.swap(unique);
        }
        b.io_reads = (int) ids.size();
        b.left.store((int) ids.size(), std::memory_order_release);
        const int64_t plan2 = now_ns();
        int jobs = 0;
        uint64_t planned_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < ids.size();) {
                const EgRead& first = b.reads[(size_t) ids[i]];
                const uint64_t base = first.off - first.off % align;
                uint64_t end = (first.off + first.n + align - 1) / align * align;
                uint64_t payload_end = first.off + first.n;
                size_t j = i + 1;
                while (j < ids.size()) {
                    const EgRead& next = b.reads[(size_t) ids[j]];
                    if (next.file != first.file) break;
                    const uint64_t next_end = (next.off + next.n + align - 1) / align * align;
                    if (std::max(end, next_end) - base > zone) break;
                    end = std::max(end, next_end);
                    payload_end = std::max(payload_end, next.off + next.n);
                    ++j;
                }
                Job job;
                job.b = &b;
                job.zone = true;
                job.off = base;
                job.n = end - base;
                job.need = payload_end - base;
                job.rows.assign(ids.begin() + i, ids.begin() + j);
                planned_bytes += job.n;
                q_.push_back(std::move(job));
                ++jobs;
                i = j;
            }
        }
        if (profile)
            std::fprintf(stderr,
                         "ds4: Engram plan: %zu lookups, %zu rows, %s %.1f ms, dedup %.1f ms, zones %.1f ms: "
                         "%d reads, %.3f GB\n",
                         n, ids.size(), sorted_by, (plan1 - plan0) / 1e6, (plan2 - plan1) / 1e6,
                         (now_ns() - plan2) / 1e6, jobs, planned_bytes / 1e9);
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    /// Until every read of b is done.
    void wait(EgBatch& b) {
        if (b.left.load(std::memory_order_acquire) == 0) return;
#if MAYA_HAVE_IO_URING
        if (b.uring) {
            wait_uring(b);
            return;
        }
#endif
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&] { return b.left.load(std::memory_order_acquire) == 0; });
    }

private:
    struct RamRange { int file; uint64_t off, n; uint8_t* base; size_t mapped, delta; };
    std::vector<RamRange> ram_;
    bool ram_only_ = false;
    std::vector<PinnedScaleBuffer> pinned_scales_;

#if defined(__linux__)
    std::vector<int> linux_dfds_;
    std::vector<std::string> linux_paths_;
    std::unique_ptr<std::atomic<bool>[]> linux_direct_active_;
    std::unique_ptr<std::atomic<bool>[]> linux_fallback_logged_;
    size_t n_linux_files_ = 0;
#endif
    std::atomic<bool> linux_odirect_refused_{false};
    std::atomic<uint64_t> direct_reads_{0};
    std::atomic<uint64_t> buffered_reads_{0};
    std::atomic<uint64_t> pinned_scale_hits_{0};
    std::atomic<uint64_t> uring_reads_{0};
    std::atomic<uint64_t> uring_fixed_reads_{0};
    std::atomic<uint64_t> uring_unfixed_reads_{0};
    std::atomic<uint64_t> uring_retries_{0};
    std::atomic<uint64_t> uring_fallbacks_{0};

#if MAYA_HAVE_IO_URING
    struct UringSlotMeta {
        EgBatch* batch = nullptr;
        size_t read_idx = 0;
        uint64_t lo = 0;
        size_t delta = 0;
        size_t got = 0;
        uint32_t span = 0;
        uint32_t len = 0;
        uint8_t used_fixed = 0;
        uint8_t retries = 0;
        bool prompt = false;
    };
    std::mutex uring_mu_;
    std::atomic<bool> uring_active_{false};
    std::atomic<bool> uring_fixed_active_{false};
    std::atomic<bool> uring_fixed_runtime_off_{false};
    std::atomic<size_t> uring_fixed_bytes_{0};
    std::atomic<uint32_t> uring_fixed_slots_{0};
    std::atomic<uint32_t> uring_fixed_buf_cnt_{0};
    std::atomic<int> uring_fixed_errno_{0};
    bool uring_fixed_registered_ = false;
    uint32_t uring_fixed_slots_per_iov_ = 1u;
    size_t uring_in_flight_ = 0u;
    // One prompt window across all producers. Leave room for both tables of a
    // 32-token DS4 decode (32 * 24 reads each). A cursor borrows the batch
    // until its last row completes; left includes the unsubmitted suffix.
    static constexpr size_t kPromptWindow = kUringEntries / 4u;
    size_t prompt_in_flight_ = 0;
    struct Pending {
        EgBatch* batch;
        size_t next;
    };
    // Keep the first table ahead of the others even in layer-yield mode,
    // where the prompt helper marks both batches low to favor decode.
    std::deque<Pending> pending_[2][2];  // [low priority][later table]
    int uring_fd_ = -1;
    void* uring_sq_ptr_ = nullptr;
    size_t uring_sq_sz_ = 0;
    void* uring_cq_ptr_ = nullptr;
    size_t uring_cq_sz_ = 0;
    struct io_uring_sqe* uring_sqes_ = nullptr;
    size_t uring_sqes_sz_ = 0;
    unsigned* uring_sq_head_ = nullptr;
    unsigned* uring_sq_tail_ = nullptr;
    unsigned* uring_sq_mask_ = nullptr;
    unsigned* uring_sq_array_ = nullptr;
    unsigned* uring_cq_head_ = nullptr;
    unsigned* uring_cq_tail_ = nullptr;
    unsigned* uring_cq_mask_ = nullptr;
    struct io_uring_cqe* uring_cqes_ = nullptr;
    unsigned uring_sq_entries_ = 0;
    uint8_t* uring_pool_ = nullptr;
    size_t uring_pool_sz_ = 0;
    std::vector<UringSlotMeta> uring_meta_;
    std::vector<uint32_t> uring_free_fixed_;
    std::vector<uint32_t> uring_free_unfixed_;
    std::vector<os::fd_t> uring_bfds_;
    std::vector<uint8_t> uring_mx_tmp_;

    void push_free_slot_locked(uint32_t slot) {
        if (slot < uring_fixed_slots_.load(std::memory_order_relaxed)) {
            uring_free_fixed_.push_back(slot);
        } else {
            uring_free_unfixed_.push_back(slot);
        }
    }

    uint32_t pop_free_slot_locked() {
        if (!uring_free_fixed_.empty()) {
            const uint32_t slot = uring_free_fixed_.back();
            uring_free_fixed_.pop_back();
            return slot;
        }
        const uint32_t slot = uring_free_unfixed_.back();
        uring_free_unfixed_.pop_back();
        return slot;
    }

    void fill_uring_sqe_locked(struct io_uring_sqe& sqe, uint32_t slot, int fd, uint64_t off, size_t buf_off,
                               uint32_t len, bool use_fixed) {
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
        sqe.fd = fd;
        sqe.off = off;
        sqe.addr = reinterpret_cast<uint64_t>(uring_pool_ + static_cast<size_t>(slot) * kUringSlotBytes + buf_off);
        sqe.len = len;
        if (use_fixed) {
            sqe.buf_index = static_cast<uint16_t>(slot / uring_fixed_slots_per_iov_);
        }
        sqe.user_data = static_cast<uint64_t>(slot);
    }

    void close_linux_uring() {
        std::lock_guard<std::mutex> lk(uring_mu_);
        // stop() also owns any submitted batch the caller hasn't waited on.
        while (uring_fd_ >= 0 && (uring_in_flight_ || prompts_pending_locked())) progress_uring_locked();
        uring_active_.store(false, std::memory_order_release);
        uring_fixed_active_.store(false, std::memory_order_release);
        if (uring_fd_ >= 0 && uring_fixed_registered_) {
            (void) ::syscall(__NR_io_uring_register, uring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            uring_fixed_registered_ = false;
        }
        uring_fixed_bytes_.store(0u, std::memory_order_relaxed);
        uring_fixed_slots_.store(0u, std::memory_order_relaxed);
        uring_fixed_buf_cnt_.store(0u, std::memory_order_relaxed);
        uring_fixed_runtime_off_.store(false, std::memory_order_relaxed);
        uring_fixed_slots_per_iov_ = 1u;
        uring_in_flight_ = 0u;
        for (os::fd_t f : uring_bfds_) os::close_fd(f);
        uring_bfds_.clear();
        uring_free_fixed_.clear();
        uring_free_unfixed_.clear();
        uring_meta_.clear();
        if (uring_fd_ >= 0) {
            ::close(uring_fd_);
            uring_fd_ = -1;
        }
        if (uring_pool_ != nullptr) {
            std::free(uring_pool_);
            uring_pool_ = nullptr;
            uring_pool_sz_ = 0;
        }
        if (uring_sqes_ != nullptr) {
            ::munmap(uring_sqes_, uring_sqes_sz_);
            uring_sqes_ = nullptr;
            uring_sqes_sz_ = 0;
        }
        if (uring_cq_ptr_ != nullptr) {
            ::munmap(uring_cq_ptr_, uring_cq_sz_);
            uring_cq_ptr_ = nullptr;
            uring_cq_sz_ = 0;
        }
        if (uring_sq_ptr_ != nullptr) {
            ::munmap(uring_sq_ptr_, uring_sq_sz_);
            uring_sq_ptr_ = nullptr;
            uring_sq_sz_ = 0;
        }
        uring_sq_head_ = uring_sq_tail_ = uring_sq_mask_ = uring_sq_array_ = nullptr;
        uring_cq_head_ = uring_cq_tail_ = uring_cq_mask_ = nullptr;
        uring_cqes_ = nullptr;
        uring_sq_entries_ = 0;
    }

    bool complete_uring_buffered_locked(const EgRead& r) {
        if (r.file < 0 || static_cast<size_t>(r.file) >= linux_paths_.size()) return false;
        const size_t fi = static_cast<size_t>(r.file);
        if (fi >= uring_bfds_.size()) uring_bfds_.resize(linux_paths_.size(), os::kBadFd);
        if (uring_bfds_[fi] == os::kBadFd) uring_bfds_[fi] = os::open_ro(linux_paths_[fi]);
        const os::fd_t f = uring_bfds_[fi];
        if (f == os::kBadFd) return false;
        if (!r.mx8) {
            if (!os::pread_full(f, r.dst, r.n, r.off)) return false;
            buffered_reads_.fetch_add(1, std::memory_order_relaxed);
            if (r.n2 == 0) return true;
            if (copy_pinned_scale(r.file2, r.off2, r.n2, r.scales)) return true;
            if (r.file2 < 0 || static_cast<size_t>(r.file2) >= linux_paths_.size()) return false;
            const size_t fi2 = static_cast<size_t>(r.file2);
            if (fi2 >= uring_bfds_.size()) uring_bfds_.resize(linux_paths_.size(), os::kBadFd);
            if (uring_bfds_[fi2] == os::kBadFd) uring_bfds_[fi2] = os::open_ro(linux_paths_[fi2]);
            const os::fd_t f2 = uring_bfds_[fi2];
            if (f2 == os::kBadFd || !os::pread_full(f2, r.scales, r.n2, r.off2)) return false;
            buffered_reads_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        uring_mx_tmp_.resize(r.n);
        if (!os::pread_full(f, uring_mx_tmp_.data(), r.n, r.off)) return false;
        buffered_reads_.fetch_add(1, std::memory_order_relaxed);
        for (uint32_t k = 0; k < r.n / 33u; ++k) {
            r.scales[k] = uring_mx_tmp_[static_cast<size_t>(k) * 33u];
            std::memcpy(r.dst + static_cast<size_t>(k) * 32u, uring_mx_tmp_.data() + static_cast<size_t>(k) * 33u + 1u,
                        32u);
        }
        return true;
    }

    bool try_resubmit_slot_locked(UringSlotMeta& meta, uint32_t slot, int fd, bool use_fixed) {
        if (uring_fd_ < 0 || uring_sq_head_ == nullptr || uring_sq_entries_ == 0u || fd < 0) return false;
        const unsigned sq_head = __atomic_load_n(uring_sq_head_, __ATOMIC_ACQUIRE);
        const unsigned sq_tail = *uring_sq_tail_;
        if ((sq_tail - sq_head) >= uring_sq_entries_) return false;
        if (meta.got >= static_cast<size_t>(meta.span)) return false;
        const uint32_t rem = static_cast<uint32_t>(static_cast<size_t>(meta.span) - meta.got);
        const unsigned idx = sq_tail & *uring_sq_mask_;
        fill_uring_sqe_locked(uring_sqes_[idx], slot, fd, meta.lo + static_cast<uint64_t>(meta.got), meta.got, rem,
                              use_fixed);
        uring_sq_array_[idx] = idx;
        meta.used_fixed = use_fixed ? 1u : 0u;
        __atomic_store_n(uring_sq_tail_, sq_tail + 1u, __ATOMIC_RELEASE);
        for (;;) {
            const long ret = ::syscall(__NR_io_uring_enter, uring_fd_, 1u, 0u, 0u, nullptr, 0);
            if (ret < 0 && errno == EINTR) continue;
            if (ret == 1) {
                ++uring_in_flight_;
                uring_retries_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            // Restore SQ tail so the unsubmitted slot does not linger in the ring.
            __atomic_store_n(uring_sq_tail_, sq_tail, __ATOMIC_RELEASE);
            return false;
        }
    }

    void finish_uring_slot_locked(UringSlotMeta& meta, uint32_t slot, int res, bool from_cqe = true) {
        if (from_cqe && uring_in_flight_ > 0u) --uring_in_flight_;
        EgBatch* tb = meta.batch;
        if (tb == nullptr) {
            push_free_slot_locked(slot);
            return;
        }
        const size_t ri = meta.read_idx;
        const EgRead& r = tb->reads[ri];
        const size_t need_bytes = meta.delta + static_cast<size_t>(meta.len);
        const bool can_retry_io = from_cqe && uring_active_.load(std::memory_order_acquire) && uring_fd_ >= 0 &&
                                  r.file >= 0 && file_direct_active(static_cast<size_t>(r.file));

        // Handle transient EAGAIN / EINTR retries without polluting page cache.
        if (can_retry_io && (res == -EAGAIN || res == -EINTR) && meta.retries < kUringMaxTransientRetries) {
            ++meta.retries;
            const bool use_fixed =
                (meta.used_fixed != 0u) && uring_fixed_registered_ && !uring_fixed_runtime_off_.load(std::memory_order_acquire);
            if (try_resubmit_slot_locked(meta, slot, linux_dfds_[static_cast<size_t>(r.file)], use_fixed)) {
                return;
            }
        }
        // If a kernel ever rejects IORING_OP_READ_FIXED at runtime, stop issuing new fixed ops and retry once unfixed.
        if (can_retry_io && meta.used_fixed != 0u && res == -EOPNOTSUPP && meta.retries < kUringMaxTransientRetries) {
            uring_fixed_runtime_off_.store(true, std::memory_order_release);
            ++meta.retries;
            if (try_resubmit_slot_locked(meta, slot, linux_dfds_[static_cast<size_t>(r.file)], false)) {
                return;
            }
        }

        const size_t total = res > 0 ? (meta.got + static_cast<size_t>(res)) : meta.got;
        // Handle block-aligned short O_DIRECT reads before EOF.
        if (can_retry_io && res > 0 && total < need_bytes && total < static_cast<size_t>(meta.span) &&
            (static_cast<size_t>(res) & static_cast<size_t>(kEngramDirectAlign - 1ULL)) == 0u &&
            meta.retries < kUringMaxShortRetries) {
            meta.got = total;
            ++meta.retries;
            const bool use_fixed =
                (meta.used_fixed != 0u) && uring_fixed_registered_ && !uring_fixed_runtime_off_.load(std::memory_order_acquire);
            if (try_resubmit_slot_locked(meta, slot, linux_dfds_[static_cast<size_t>(r.file)], use_fixed)) {
                return;
            }
        }

        meta.batch = nullptr;
        bool ok = false;
        if (res >= 0 && total >= need_bytes) {
            const uint8_t* src = uring_pool_ + static_cast<size_t>(slot) * kUringSlotBytes + meta.delta;
            if (r.mx8) {
                for (uint32_t k = 0; k < r.n / 33u; ++k) {
                    r.scales[k] = src[static_cast<size_t>(k) * 33u];
                    std::memcpy(r.dst + static_cast<size_t>(k) * 32u, src + static_cast<size_t>(k) * 33u + 1u, 32u);
                }
                ok = true;
            } else {
                std::memcpy(r.dst, src, r.n);
                ok = (r.n2 == 0) || copy_pinned_scale(r.file2, r.off2, r.n2, r.scales);
            }
            direct_reads_.fetch_add(1, std::memory_order_relaxed);
            uring_reads_.fetch_add(1, std::memory_order_relaxed);
            if (meta.used_fixed != 0u) {
                uring_fixed_reads_.fetch_add(1, std::memory_order_relaxed);
            } else {
                uring_unfixed_reads_.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            uring_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            ok = complete_uring_buffered_locked(r);
        }
        if (meta.prompt) --prompt_in_flight_;
        push_free_slot_locked(slot);
        finish_row(*tb, ri, ok);
    }

    static void finish_row(EgBatch& b, size_t ri, bool ok) {
        b.ok[ri] = ok ? 1 : 0;
        const int64_t t = now_ns();
        for (int64_t prev = b.t1.load(); t > prev && !b.t1.compare_exchange_weak(prev, t);) {
        }
        b.left.fetch_sub(1, std::memory_order_acq_rel);
    }

    size_t drain_uring_cqes_locked() {
        size_t drained = 0;
        unsigned head = *uring_cq_head_;
        const unsigned tail = __atomic_load_n(uring_cq_tail_, __ATOMIC_ACQUIRE);
        while (head != tail) {
            const struct io_uring_cqe& cqe = uring_cqes_[head & *uring_cq_mask_];
            const uint32_t slot = static_cast<uint32_t>(cqe.user_data);
            const int res = cqe.res;
            ++head;
            ++drained;
            if (slot < kUringEntries) {
                finish_uring_slot_locked(uring_meta_[slot], slot, res, /*from_cqe=*/true);
            }
        }
        if (drained > 0) __atomic_store_n(uring_cq_head_, head, __ATOMIC_RELEASE);
        return drained;
    }

    bool try_submit_uring(EgBatch& b, int prompt_table, bool low) {
        const size_t cnt = b.reads.size();
        // Validate the whole request before publishing even its first SQE.
        const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
        for (const EgRead& r : b.reads) {
            if (r.file < 0 || !file_direct_active(static_cast<size_t>(r.file))) return false;
            if (r.n == 0 || r.dst == nullptr) return false;
            if (r.mx8 && (r.scales == nullptr || (r.n % 33u) != 0u)) return false;
            if (r.n2 > 0 && (r.scales == nullptr || !has_pinned_scale(r.file2, r.off2, r.n2))) return false;
            const uint64_t n64 = static_cast<uint64_t>(r.n);
            if (r.off > UINT64_MAX - n64 || r.off + n64 > UINT64_MAX - (kEngramDirectAlign - 1ULL)) return false;
            const uint64_t lo = r.off & ~(kEngramDirectAlign - 1ULL);
            const uint64_t hi = (r.off + n64 + kEngramDirectAlign - 1ULL) & ~(kEngramDirectAlign - 1ULL);
            const uint64_t span64 = hi - lo;
            if (span64 == 0 || span64 > kUringSlotBytes || lo > max_off || span64 > max_off - lo) return false;
        }
        std::lock_guard<std::mutex> lk(uring_mu_);
        if (!uring_active_.load(std::memory_order_acquire) || uring_fd_ < 0) return false;
        (void) drain_uring_cqes_locked();
        if (prompt_table >= 0 || cnt > kUringEntries) {
            pending_[low][prompt_table > 0].push_back({&b, 0});
            b.uring = true;
            refill_prompt_locked();
            return true;
        }
        if (available_locked() < cnt) return false;
        b.uring = true;
        submit_range_locked(b, 0, cnt, false);
        return true;
    }

    size_t available_locked() const {
        const unsigned head = __atomic_load_n(uring_sq_head_, __ATOMIC_ACQUIRE);
        const size_t sq = uring_sq_entries_ - (*uring_sq_tail_ - head);
        return std::min(sq, uring_free_fixed_.size() + uring_free_unfixed_.size());
    }

    bool prompts_pending_locked() const {
        for (const auto& priority : pending_)
            for (const auto& queue : priority)
                if (!queue.empty()) return true;
        return false;
    }

    void refill_prompt_locked() {
        // Decode bypasses these queues. At a window boundary choose again,
        // even if a different table's waiter happened to reap the completions.
        if (prompt_in_flight_) return;
        for (auto& priority : pending_) for (auto& queue : priority) {
            while (!queue.empty()) {
                auto& p = queue.front();
                EgBatch& b = *p.batch;
                const size_t begin = p.next;
                const size_t remaining = b.reads.size() - begin;
                if (!uring_active_.load(std::memory_order_relaxed)) {
                    queue.pop_front();
                    for (size_t i = begin; i < begin + remaining; ++i) {
                        uring_fallbacks_.fetch_add(1, std::memory_order_relaxed);
                        finish_row(b, i, complete_uring_buffered_locked(b.reads[i]));
                    }
                    continue;
                }
                const size_t count = std::min(remaining, std::min(kPromptWindow, available_locked()));
                if (!count) return;
                prompt_in_flight_ = count;
                p.next += count;
                if (count == remaining) queue.pop_front();
                submit_range_locked(b, begin, count, true);
                return;
            }
        }
    }

    void submit_range_locked(EgBatch& b, size_t begin, size_t cnt, bool prompt) {
        const bool fixed_enabled =
            uring_fixed_registered_ && !uring_fixed_runtime_off_.load(std::memory_order_acquire);
        const uint32_t fixed_slots = uring_fixed_slots_.load(std::memory_order_relaxed);
        unsigned tail = *uring_sq_tail_;
        const unsigned mask = *uring_sq_mask_;
        // The SQEs themselves retain the slot IDs until the next producer
        // takes uring_mu_, including the unaccepted tail of a short submit.
        for (size_t i = 0; i < cnt; ++i) {
            const EgRead& r = b.reads[begin + i];
            const uint64_t lo = r.off & ~(kEngramDirectAlign - 1ULL);
            const uint64_t delta = r.off - lo;
            const uint64_t hi = (r.off + static_cast<uint64_t>(r.n) + kEngramDirectAlign - 1ULL) &
                                ~(kEngramDirectAlign - 1ULL);
            const uint32_t span = static_cast<uint32_t>(hi - lo);
            const uint32_t slot = pop_free_slot_locked();
            const bool use_fixed = fixed_enabled && slot < fixed_slots;
            uring_meta_[slot] = UringSlotMeta{
                &b, begin + i, lo, static_cast<size_t>(delta), 0u, span, r.n,
                static_cast<uint8_t>(use_fixed ? 1u : 0u), 0u, prompt};
            const unsigned idx = (tail + static_cast<unsigned>(i)) & mask;
            fill_uring_sqe_locked(uring_sqes_[idx], slot, linux_dfds_[static_cast<size_t>(r.file)], lo, 0u, span,
                                  use_fixed);
            uring_sq_array_[idx] = idx;
        }
        __atomic_store_n(uring_sq_tail_, tail + static_cast<unsigned>(cnt), __ATOMIC_RELEASE);

        unsigned to_submit = static_cast<unsigned>(cnt);
        size_t submitted = 0;
        while (to_submit > 0) {
            const long ret = ::syscall(__NR_io_uring_enter, uring_fd_, to_submit, 0u, 0u, nullptr, 0);
            if (ret < 0 && errno == EINTR) continue;
            if (ret <= 0) {
                // Disable future io_uring submissions; drain anything accepted and finish the rest buffered.
                uring_active_.store(false, std::memory_order_release);
                __atomic_store_n(uring_sq_tail_, tail + static_cast<unsigned>(submitted), __ATOMIC_RELEASE);
                for (size_t i = submitted; i < cnt; ++i) {
                    const auto slot = static_cast<uint32_t>(uring_sqes_[(tail + i) & mask].user_data);
                    if (uring_meta_[slot].batch == &b) {
                        finish_uring_slot_locked(uring_meta_[slot], slot, -EIO, /*from_cqe=*/false);
                    }
                }
                break;
            }
            const unsigned adv = (std::min)(to_submit, static_cast<unsigned>(ret));
            submitted += static_cast<size_t>(adv);
            to_submit -= adv;
        }
        uring_in_flight_ += submitted;
    }

    void progress_uring_locked() {
        const size_t drained = drain_uring_cqes_locked();
        if (!prompt_in_flight_ && prompts_pending_locked()) refill_prompt_locked();
        if (drained || !uring_in_flight_) return;
        if (uring_active_.load(std::memory_order_relaxed)) {
            const long ret = ::syscall(__NR_io_uring_enter, uring_fd_, 0u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0);
            if (ret >= 0 || errno == EINTR) return;
            uring_active_.store(false, std::memory_order_release);
        }
        // Failed enter does not cancel accepted reads. Only a CQE releases
        // their destination and slot, including on shutdown with unfixed I/O.
        // The ring is pollable even when more enter calls are unavailable.
        pollfd fd{uring_fd_, POLLIN, 0};
        (void) ::poll(&fd, 1, -1);
    }

    void wait_uring(EgBatch& b) {
        while (b.left.load(std::memory_order_acquire) > 0) {
            // Let decode and earlier tables enter between completions.
            std::lock_guard<std::mutex> lk(uring_mu_);
            if (b.left.load(std::memory_order_acquire) > 0) progress_uring_locked();
        }
    }
#else
    void close_linux_uring() {}
#endif

    void close_linux_odirect() {
        close_linux_uring();
#if defined(__linux__)
        for (size_t i = 0; i < n_linux_files_; ++i) {
            if (linux_direct_active_) linux_direct_active_[i].store(false, std::memory_order_release);
            if (i < linux_dfds_.size() && linux_dfds_[i] >= 0) {
                ::close(linux_dfds_[i]);
                linux_dfds_[i] = -1;
            }
        }
        linux_dfds_.clear();
        linux_paths_.clear();
        linux_direct_active_.reset();
        linux_fallback_logged_.reset();
        n_linux_files_ = 0;
#endif
    }

    bool has_pinned_scale(int file, uint64_t off, uint64_t n) const {
        for (const auto& ps : pinned_scales_)
            if (ps.covers(file, off, n)) return true;
        return false;
    }

    bool copy_pinned_scale(int file, uint64_t off, uint64_t n, uint8_t* dst) {
        for (const auto& ps : pinned_scales_) {
            if (ps.copy_range(file, off, n, dst)) {
                pinned_scale_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    bool copy_ram(int file, uint64_t off, uint64_t n, void* dst) const {
        for (const auto& r : ram_) if (r.file == file && off >= r.off && n <= r.n && off - r.off <= r.n - n) {
            std::memcpy(dst, r.base + r.delta + (size_t) (off - r.off), (size_t) n); return true;
        }
        return false;
    }

#if defined(__linux__)
    bool read_linux_direct(int file, uint64_t off, size_t n, uint8_t* dst) {
        if (file < 0 || static_cast<size_t>(file) >= n_linux_files_ || !linux_direct_active_) return false;
        const size_t fi = static_cast<size_t>(file);
        if (!linux_direct_active_[fi].load(std::memory_order_acquire)) return false;
        const int dfd = linux_dfds_[fi];
        if (dfd < 0) return false;
        if (!detail::pread_direct_bytes(dfd, off, n, dst, linux_direct_active_[fi], linux_fallback_logged_[fi],
                                        &linux_odirect_refused_, linux_paths_[fi].c_str())) {
            return false;
        }
        direct_reads_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
#endif

    void loop() {
        std::vector<os::fd_t> fds(paths_.size(), os::kBadFd);   // this thread's own handles, opened on first use
        std::vector<os::fd_t> ufds(paths_.size(), os::kBadFd);  // (and its unbuffered ones)
        std::vector<uint8_t> buf, abuf(3 * os::kDirectAlign);
        uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty() || !qlo_.empty(); });
                if (quit_ && q_.empty() && qlo_.empty()) break;
                std::deque<Job>& q = !q_.empty() ? q_ : qlo_;   // (the batches read ahead only after the rest)
                job = q.front();
                q.pop_front();
            }
            EgBatch& b = *job.b;
            int done = 0;
            if (job.zone) {
                try {
                    read_zone(fds, ufds, buf, b, job);
                } catch (...) {
                }                                   // (a bad allocation from a corrupt row length: ok stays 0)
                done = (int) job.rows.size();
            } else {
                for (int i = job.i0; i < job.i1; ++i) {
                    try {
                        b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
                    } catch (...) {
                        b.ok[(size_t) i] = 0;
                    }
                }
                done = job.i1 - job.i0;
            }
            const int64_t t = now_ns();
            for (int64_t prev = b.t1.load(); t > prev && !b.t1.compare_exchange_weak(prev, t);) {
            }
            if (b.left.fetch_sub(done, std::memory_order_acq_rel) == done) {   // (b is the waiter's again)
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_all();
            }
        }
        for (os::fd_t f : fds) os::close_fd(f);
        for (os::fd_t f : ufds) os::close_fd(f);
    }
    bool read(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, uint8_t* al, const EgRead& r,
              std::vector<uint8_t>& buf) {
        if (r.n == 0 || (r.mx8 && r.n % 33 != 0)) return false;
        if (ram_only_) {
            if (!r.mx8) {
                return copy_ram(r.file, r.off, r.n, r.dst) &&
                       (r.n2 == 0 || copy_ram(r.file2, r.off2, r.n2, r.scales));
            }
            buf.resize(r.n);
            if (!copy_ram(r.file, r.off, r.n, buf.data())) return false;
            for (uint32_t k = 0; k < r.n / 33; ++k) {
                r.scales[k] = buf[(size_t) k * 33];
                std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
            }
            return true;
        }
        auto fd = [&](int file) {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) {
                fds[(size_t) file] = os::open_ro(paths_[(size_t) file]);
#if !defined(_WIN32)
                // MAYA_DS4_EG_RANDOM=1 (opt-in, DS4_EG_RANDOM too): no readahead on this
                // reader's descriptors.  A row is ~1-2 KB at a hashed offset, so a buffered read's readahead window is
                // mostly waste that can push the CPU lane's experts out of the page cache (a 2x MI50 box with 62 GiB,
                // #505); on a V100 with 61 GB it made 2K-8K prompts 3-4% slower, so it stays off unless asked for
                static const bool eg_random = [] {
                    const char* v = std::getenv("MAYA_DS4_EG_RANDOM");
                    if (v == nullptr) v = std::getenv("DS4_EG_RANDOM");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                if (eg_random && fds[(size_t) file] != os::kBadFd) (void) posix_fadvise(fds[(size_t) file], 0, 0, POSIX_FADV_RANDOM);
#endif
            }
            return fds[(size_t) file];
        };
        static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;   // (each unbuffered row read buffered too)

#if defined(__linux__)
        if (r.file >= 0 && file_direct_active(static_cast<size_t>(r.file))) {
            if (r.mx8) {
                buf.resize(r.n);
                if (read_linux_direct(r.file, r.off, r.n, buf.data())) {
                    if (check) {
                        std::vector<uint8_t> ref(r.n);
                        const os::fd_t f2 = fd(r.file);
                        const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                        if (!ok || std::memcmp(ref.data(), buf.data(), r.n) != 0) ++check_bad_;
                        ++check_n_;
                    }
                    for (uint32_t k = 0; k < r.n / 33; ++k) {
                        r.scales[k] = buf[(size_t) k * 33];
                        std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
                    }
                    return true;
                }
            } else {
                if (read_linux_direct(r.file, r.off, r.n, r.dst)) {
                    if (check) {
                        std::vector<uint8_t> ref(r.n);
                        const os::fd_t f2 = fd(r.file);
                        const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                        if (!ok || std::memcmp(ref.data(), r.dst, r.n) != 0) ++check_bad_;
                        ++check_n_;
                    }
                    if (r.n2 == 0) return true;
                    if (copy_pinned_scale(r.file2, r.off2, r.n2, r.scales)) return true;
                    if (read_linux_direct(r.file2, r.off2, r.n2, r.scales)) return true;
                    const os::fd_t f2 = fd(r.file2);
                    if (f2 == os::kBadFd || !os::pread_full(f2, r.scales, r.n2, r.off2)) return false;
                    buffered_reads_.fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
            }
        }
#endif

        if (r.mx8 && r.file >= 0 && (size_t) r.file < direct_.size() && direct_[(size_t) r.file] &&
            os::direct_span(r.off, r.n) <= 2 * os::kDirectAlign) {
            os::fd_t& u = ufds[(size_t) r.file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) r.file]);
            if (u != os::kBadFd && os::pread_unbuffered(u, al, r.n, r.off)) {
                const uint8_t* src = al + r.off % os::kDirectAlign;
                direct_reads_.fetch_add(1, std::memory_order_relaxed);
                if (check) {
                    std::vector<uint8_t> ref(r.n);
                    const os::fd_t f2 = fd(r.file);
                    const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                    if (!ok || std::memcmp(ref.data(), src, r.n) != 0) ++check_bad_;
                    ++check_n_;
                }
                for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                    r.scales[k] = src[(size_t) k * 33];
                    std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
                }
                return true;
            }   // (else buffered, below)
        }
        const os::fd_t f = fd(r.file);
        if (f == os::kBadFd) return false;
        if (!r.mx8) {
            if (!os::pread_full(f, r.dst, r.n, r.off)) return false;
            buffered_reads_.fetch_add(1, std::memory_order_relaxed);
            if (r.n2 == 0) return true;
            if (copy_pinned_scale(r.file2, r.off2, r.n2, r.scales)) return true;
#if defined(__linux__)
            if (read_linux_direct(r.file2, r.off2, r.n2, r.scales)) return true;
#endif
            const os::fd_t f2 = fd(r.file2);
            if (f2 == os::kBadFd || !os::pread_full(f2, r.scales, r.n2, r.off2)) return false;
            buffered_reads_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        buf.resize(r.n);
        if (!os::pread_full(f, buf.data(), r.n, r.off)) return false;
        buffered_reads_.fetch_add(1, std::memory_order_relaxed);
        for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
            r.scales[k] = buf[(size_t) k * 33];
            std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
        }
        return true;
    }

    std::vector<std::string> paths_;
    std::vector<char> direct_;

public:
    std::atomic<int64_t> check_n_{0}, check_bad_{0};   // (DS4_EG_CHECK: rows compared, rows that differed)
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct Job {
        EgBatch* b = nullptr;
        int i0 = 0, i1 = 0;   // reads [i0, i1)
        bool zone = false;
        uint64_t off = 0;
        uint64_t n = 0;       // aligned read span
        uint64_t need = 0;    // actual payload extent (may be shorter at the file's tail)
        std::vector<int> rows;
    };
    void read_zone(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, std::vector<uint8_t>& buf,
                   EgBatch& b, const Job& job) {
        const int file = b.reads[(size_t) job.rows[0]].file;
        const bool direct = file >= 0 && (size_t) file < direct_.size() && direct_[(size_t) file];
        bool ok = false;
        if (file < 0 || file >= (int) paths_.size()) {   // (as read()'s fd(): a pack's row may name a
            for (int i : job.rows) b.ok[(size_t) i] = 0; //  file that is not among the opened ones)
            return;
        }
        auto publish_rows = [&](const uint8_t* base) {
            for (int i : job.rows) {
                const EgRead& r = b.reads[(size_t) i];
                if (r.off < job.off || r.off - job.off > job.need || r.n > job.need - (r.off - job.off)) {
                    b.ok[(size_t) i] = 0;
                    continue;
                }
                std::memcpy(r.dst, base + (r.off - job.off), r.n);
                const bool sc_ok = (r.n2 == 0) || copy_pinned_scale(r.file2, r.off2, r.n2, r.scales);
                b.ok[(size_t) i] = sc_ok ? 1 : 0;
            }
        };
#if defined(__linux__)
        if (file_direct_active(static_cast<size_t>(file))) {
            buf.resize(job.need);
            if (read_linux_direct(file, job.off, job.need, buf.data())) {
                publish_rows(buf.data());
                ok = true;
            }
        }
#endif
        if (!ok && direct) {
            os::fd_t& u = ufds[(size_t) file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) file]);
            if (u != os::kBadFd) {
                buf.resize((size_t) job.n + os::kDirectAlign);
                uint8_t* dst = buf.data() + (os::kDirectAlign - (uintptr_t) buf.data() % os::kDirectAlign) % os::kDirectAlign;
                ok = os::pread_unbuffered_aligned(u, dst, job.need, job.off, 512);
                if (ok) {
                    direct_reads_.fetch_add(1, std::memory_order_relaxed);
                    publish_rows(dst);
                }
            }
        }
        if (!ok) {
            os::fd_t& f = fds[(size_t) file];
            if (f == os::kBadFd) f = os::open_ro(paths_[(size_t) file]);
            if (f != os::kBadFd) {
                buf.resize(job.need);
                ok = os::pread_full(f, buf.data(), job.need, job.off);
                if (ok) {
                    buffered_reads_.fetch_add(1, std::memory_order_relaxed);
                    publish_rows(buf.data());
                }
            }
        }
    }
    std::deque<Job> q_, qlo_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

}  // namespace maya::ds4
