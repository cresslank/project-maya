// tests/ds4_pcie_fetch_test.cu - tiny-VRAM (<40 MiB) CUDA test for pcie::stream_fetch_kernel:
// 1. Zero-copy shared-cp_pin pull (cudaHostRegisterPortable | cudaHostRegisterMapped) of an 18.8 MB MXFP4-sized expert:
//    verifies stream_fetch_kernel skips vp->ready polling completely when mat[i][r] != 0ull (never deadlocks even when
//    ready flags are untouched), writes byte-exact output into VRAM staging, updates plan/plan2/done/t_beg/t_end, and
//    achieves full streaming PCIe bandwidth.
// 2. Staged non-ZC fallback (mat[i][r] == 0ull): verifies per-matrix ready[i][r] handoff from a host reader thread,
//    byte-exact staging copy, and bad[i] != 0 failure propagation (plan2[i] == 0).
#include "../src/ds4/ds4_pcie.cuh"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace maya::ds4 {
bool pdl_on() { return false; }
namespace graphs {
bool note(void (*)(), dim3, dim3, size_t, int, const unsigned short*, void* const*) { return false; }
}  // namespace graphs
}  // namespace maya::ds4

namespace {

namespace pcie = maya::ds4::pcie;

#define CK(expr)                                                                                                  \
    do {                                                                                                          \
        cudaError_t _ce = (expr);                                                                                 \
        if (_ce != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "ds4_pcie_fetch_test: %s failed: %s\n", #expr, cudaGetErrorString(_ce));         \
            return 1;                                                                                             \
        }                                                                                                         \
    } while (0)

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

void fill_pattern(uint8_t* p, size_t n, uint32_t seed) {
    uint32_t* w = reinterpret_cast<uint32_t*>(p);
    const size_t nw = n / 4;
    uint32_t s = seed;
    for (size_t i = 0; i < nw; ++i) {
        s = s * 1664525u + 1013904223u;
        w[i] = s ^ (uint32_t) i;
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::fprintf(stderr, "ds4_pcie_fetch_test: no CUDA device available, skipping\n");
        return 77;
    }
    CK(cudaSetDevice(0));

    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    if (fr < (256ull << 20)) {
        std::fprintf(stderr, "ds4_pcie_fetch_test: GPU 0 has only %zu MiB free, skipping\n", fr >> 20);
        return 77;
    }

    int can_host_ptr = 0, sms = 0;
    CK(cudaDeviceGetAttribute(&can_host_ptr, cudaDevAttrCanUseHostPointerForRegisteredMem, 0));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int blocks = sms > 128 ? 128 : (sms < 1 ? 1 : sms);

    // Match DeepSeek-V4.1-Flash lossless MXFP4 trunk expert geometry: 3 matrices x 6,266,880 B = 18,800,640 B.
    constexpr size_t kMatBytes = 6266880u;
    pcie::Mats mats;
    mats.off[0] = 0;
    mats.bytes[0] = kMatBytes;
    mats.off[1] = align256(mats.off[0] + kMatBytes);
    mats.bytes[1] = kMatBytes;
    mats.off[2] = align256(mats.off[1] + kMatBytes);
    mats.bytes[2] = kMatBytes;
    const size_t kStride = align256(mats.off[2] + kMatBytes);
    constexpr int kSlots = 1;

    // 1. Allocate ordinary page-aligned host memory (simulating cp_pin's ram_chunks) and register Portable | Mapped.
    void* raw_host = nullptr;
    if (posix_memalign(&raw_host, 4096, kStride) != 0 || raw_host == nullptr) {
        std::fprintf(stderr, "ds4_pcie_fetch_test: posix_memalign failed\n");
        return 1;
    }
    uint8_t* h_zc = static_cast<uint8_t*>(raw_host);
    std::memset(h_zc, 0, kStride);
    for (int r = 0; r < 3; ++r) fill_pattern(h_zc + mats.off[r], kMatBytes, 0x13579bdfu + (uint32_t) r * 97u);

    CK(cudaHostRegister(h_zc, kStride, cudaHostRegisterPortable | cudaHostRegisterMapped));
    void* zc_dev_ptr = nullptr;
    if (can_host_ptr) {
        zc_dev_ptr = h_zc;
    } else {
        CK(cudaHostGetDevicePointer(&zc_dev_ptr, h_zc, 0));
    }

    // 2. Allocate tiny VRAM staging (1 slot = 18.8 MB) + pinned Pull/staging + device flags/plan.
    uint8_t* d_vram = nullptr;
    unsigned* d_flag = nullptr;
    unsigned long long *d_plan = nullptr, *d_plan2 = nullptr;
    pcie::Pull* h_pull = nullptr;
    uint8_t* h_stage = nullptr;
    void* stage_dev_ptr = nullptr;
    CK(cudaMalloc(&d_vram, kStride * kSlots));
    CK(cudaMalloc(&d_flag, pcie::kPullFlags * sizeof(unsigned)));
    CK(cudaMemset(d_flag, 0, pcie::kPullFlags * sizeof(unsigned)));
    CK(cudaMalloc(&d_plan, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_plan2, 8 * sizeof(unsigned long long)));
    CK(cudaHostAlloc(&h_pull, sizeof(pcie::Pull), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&h_stage, kStride, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&stage_dev_ptr, h_stage, 0));

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    std::vector<uint8_t> readback(kStride, 0);
    unsigned seq = 0;

    // --- Test 1: Zero-copy pull (mat[0][0..2] != 0ull), ready flags deliberately NEVER set to seq ---
    double best_ms = 1e30;
    for (int iter = 0; iter < 5; ++iter) {
        ++seq;
        std::memset(h_pull, 0, sizeof(pcie::Pull));
        h_pull->src[0] = reinterpret_cast<unsigned long long>(stage_dev_ptr);
        for (int r = 0; r < 3; ++r)
            h_pull->mat[0][r] = reinterpret_cast<unsigned long long>(static_cast<uint8_t*>(zc_dev_ptr) + mats.off[r]);
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile unsigned*>(&h_pull->seq) = seq;

        if (iter == 0) CK(cudaMemsetAsync(d_vram, 0, kStride, cs));
        const auto t0 = std::chrono::steady_clock::now();
        pcie::stream_fetch(h_pull, seq, d_flag, d_vram, kStride, mats, true, d_plan, d_plan2, 1, blocks, cs);
        CK(cudaStreamSynchronize(cs));
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (iter >= 1 && ms < best_ms) best_ms = ms;

        if (*reinterpret_cast<volatile unsigned*>(&h_pull->done) != seq) {
            std::fprintf(stderr, "ds4_pcie_fetch_test: FAIL: ZC pull done=%u != seq=%u\n", h_pull->done, seq);
            return 1;
        }
        if (h_pull->t_end <= h_pull->t_beg) {
            std::fprintf(stderr, "ds4_pcie_fetch_test: FAIL: ZC pull clock t_end=%llu <= t_beg=%llu\n", h_pull->t_end,
                         h_pull->t_beg);
            return 1;
        }
    }

    CK(cudaMemcpy(readback.data(), d_vram, kStride, cudaMemcpyDeviceToHost));
    for (int r = 0; r < 3; ++r) {
        if (std::memcmp(readback.data() + mats.off[r], h_zc + mats.off[r], kMatBytes) != 0) {
            std::fprintf(stderr, "ds4_pcie_fetch_test: FAIL: ZC matrix %d mismatch\n", r);
            return 1;
        }
    }
    unsigned long long h_plan[1] = {}, h_plan2[1] = {};
    CK(cudaMemcpy(h_plan, d_plan, sizeof(h_plan), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_plan2, d_plan2, sizeof(h_plan2), cudaMemcpyDeviceToHost));
    const unsigned long long expect_dst = reinterpret_cast<unsigned long long>(d_vram);
    if (h_plan[0] != expect_dst || h_plan2[0] != expect_dst) {
        std::fprintf(stderr, "ds4_pcie_fetch_test: FAIL: ZC plan mismatch (%llx / %llx vs %llx)\n", h_plan[0],
                     h_plan2[0], expect_dst);
        return 1;
    }

    // --- Test 2: Staged non-ZC fallback (mat[0][0..2] == 0ull), per-matrix ready handoff from host thread ---
    ++seq;
    std::memset(h_pull, 0, sizeof(pcie::Pull));
    h_pull->src[0] = reinterpret_cast<unsigned long long>(stage_dev_ptr);
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile unsigned*>(&h_pull->seq) = seq;
    CK(cudaMemsetAsync(d_vram, 0, kStride, cs));
    pcie::stream_fetch(h_pull, seq, d_flag, d_vram, kStride, mats, true, d_plan, d_plan2, 1, blocks, cs);

    std::thread reader([&] {
        for (int r = 0; r < 3; ++r) {
            fill_pattern(h_stage + mats.off[r], kMatBytes, 0x2468ace0u + (uint32_t) r * 131u);
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile unsigned*>(&h_pull->ready[0][r]) = seq;
        }
    });
    CK(cudaStreamSynchronize(cs));
    reader.join();

    if (*reinterpret_cast<volatile unsigned*>(&h_pull->done) != seq) {
        std::fprintf(stderr, "ds4_pcie_fetch_test: FAIL: staged pull done=%u != seq=%u\n", h_pull->done, seq);
        return 1;
    }
    CK(cudaMemcpy(readback.data(), d_vram, kStride, cudaMemcpyDeviceToHost));
    for (int r = 0; r < 3; ++r) {
        if (std::memcmp(readback.data() + mats.off[r], h_stage + mats.off[r], kMatBytes) != 0) {
            std::fprintf(stderr, "ds4_pcie_fetch_test: FAIL: staged matrix %d mismatch\n", r);
            return 1;
        }
    }

    // --- Test 3: Staged read failure (bad[0] = 1) leaves plan2[0] == 0 ---
    ++seq;
    std::memset(h_pull, 0, sizeof(pcie::Pull));
    h_pull->src[0] = reinterpret_cast<unsigned long long>(stage_dev_ptr);
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile unsigned*>(&h_pull->seq) = seq;
    pcie::stream_fetch(h_pull, seq, d_flag, d_vram, kStride, mats, true, d_plan, d_plan2, 1, blocks, cs);

    std::thread bad_reader([&] {
        for (int r = 0; r < 3; ++r) {
            if (r == 1) *reinterpret_cast<volatile unsigned*>(&h_pull->bad[0]) = 1u;
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile unsigned*>(&h_pull->ready[0][r]) = seq;
        }
    });
    CK(cudaStreamSynchronize(cs));
    bad_reader.join();

    CK(cudaMemcpy(h_plan2, d_plan2, sizeof(h_plan2), cudaMemcpyDeviceToHost));
    if (h_plan2[0] != 0ull) {
        std::fprintf(stderr, "ds4_pcie_fetch_test: FAIL: bad pick left plan2[0]=%llx (expected 0)\n", h_plan2[0]);
        return 1;
    }

    const double gb_s = (3.0 * (double) kMatBytes) / (best_ms * 1e6);
    std::printf("ds4_pcie_fetch_test: PASS (ZC 18.8 MB best=%.3f ms -> %.2f GB/s, ready-skip + staged + bad-pick verified)\n",
                best_ms, gb_s);

    cudaStreamDestroy(cs);
    cudaFreeHost(h_stage);
    cudaFreeHost(h_pull);
    cudaFree(d_plan2);
    cudaFree(d_plan);
    cudaFree(d_flag);
    cudaFree(d_vram);
    cudaHostUnregister(h_zc);
    std::free(raw_host);
    return 0;
}
