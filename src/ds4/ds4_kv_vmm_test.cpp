// Standalone CUDA VMM unit test for ds4_kv_vmm.hpp (ChunkPool, ElasticBuf, ExpertSlab teleportation).
#include "ds4_kv_vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));      \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("ds4_kv_vmm_test: no CUDA device, skipping\n");
        return 77;
    }
    std::string why;
    maya::ds4::kv_vmm::ChunkPool pool;
    CHECK(pool.init(0, why), why.c_str());
    if (g_fail) return 1;
    std::printf("ds4_kv_vmm_test: gran=%zu bytes (%.1f MiB)\n", pool.gran, pool.gran / 1048576.0);
    const size_t G = pool.gran;

    // 1. ElasticBuf init -> write -> grow -> verify preserved + zeroed tail -> shrink
    {
        maya::ds4::kv_vmm::ElasticBuf kv;
        CHECK(kv.init(pool, 6 * G, 2 * G, why), why.c_str());
        CHECK(kv.mapped_bytes() == 2 * G, "init mapped_bytes == 2*G");
        CHECK(kv.unmapped_bytes() == 4 * G, "init unmapped_bytes == 4*G");

        std::vector<uint32_t> pat(G / 4, 0xA5A55A5Au);
        CHECK(cudaMemcpy(kv.ptr, pat.data(), G, cudaMemcpyHostToDevice) == cudaSuccess, "write chunk 0");
        CHECK(kv.chunks_needed_for(4 * G) == 2, "chunks_needed_for 4*G == 2");
        CHECK(!kv.grow_to(pool, 4 * G, why), "grow_to without pool chunks must fail");

        // Pre-populate 2 chunks via ExpertSlab shrink (teleportation!)
        maya::ds4::kv_vmm::ExpertSlab slab;
        CHECK(slab.init(pool, 5 * G, 2 * G, why), why.c_str());
        CHECK(slab.static_bytes == 2 * G, "slab static_bytes == 2*G");
        CHECK(slab.mapped_bytes() == 5 * G, "slab mapped_bytes == 5*G");

        std::vector<uint32_t> sp(G / 4, 0x12345678u);
        CHECK(cudaMemcpy(slab.ptr, sp.data(), G, cudaMemcpyHostToDevice) == cudaSuccess, "write slab static");
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync before shrink");

        const size_t freed = slab.shrink_to(pool, 3 * G);
        CHECK(freed == 2, "slab shrink freed 2 chunks");
        CHECK(slab.mapped_bytes() == 3 * G, "slab mapped_bytes == 3*G");
        CHECK(pool.free_h.size() == 2, "pool holds 2 teleported chunks");

        CHECK(kv.grow_to(pool, 4 * G, why), why.c_str());
        CHECK(kv.mapped_bytes() == 4 * G, "kv grew to 4*G");
        CHECK(pool.free_h.empty(), "pool drained after grow");

        // Verify chunk 0 preserved, chunk 2 zeroed
        std::vector<uint32_t> got0(G / 4, 0), got2(G / 4, 0xFFFFFFFFu);
        CHECK(cudaMemcpy(got0.data(), kv.ptr, G, cudaMemcpyDeviceToHost) == cudaSuccess, "read kv chunk 0");
        CHECK(cudaMemcpy(got2.data(), (uint8_t*) kv.ptr + 2 * G, G, cudaMemcpyDeviceToHost) == cudaSuccess, "read kv chunk 2");
        CHECK(got0[0] == 0xA5A55A5Au && got0.back() == 0xA5A55A5Au, "kv chunk 0 preserved");
        CHECK(got2[0] == 0u && got2.back() == 0u, "kv chunk 2 zeroed on grow");

        // Shrink kv back to 2*G and regrow slab to 5*G
        CHECK(kv.shrink_to(pool, 2 * G) == 2, "kv shrink freed 2 chunks");
        CHECK(slab.grow_to(pool, 5 * G, why), why.c_str());
        CHECK(slab.mapped_bytes() == 5 * G, "slab regrew to 5*G");
        CHECK(pool.free_h.empty(), "pool empty after slab regrow");

        // Static prefix untouched, tail writable
        std::vector<uint32_t> got_s(G / 4, 0);
        CHECK(cudaMemcpy(got_s.data(), slab.ptr, G, cudaMemcpyDeviceToHost) == cudaSuccess, "read slab static");
        CHECK(got_s[0] == 0x12345678u && got_s.back() == 0x12345678u, "slab static preserved");
        CHECK(cudaMemcpy((uint8_t*) slab.ptr + 4 * G, pat.data(), G, cudaMemcpyHostToDevice) == cudaSuccess, "write regrown tail");
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "final sync");

        // min_bytes == 0 slab (used for dedicated el_slab!)
        maya::ds4::kv_vmm::ExpertSlab zero_slab;
        CHECK(zero_slab.init(pool, 3 * G + 12345, 0, why), why.c_str());
        CHECK(zero_slab.static_bytes == 0 && zero_slab.va_bytes == 4 * G, "zero_slab geometry");
        CHECK(zero_slab.shrink_to(pool, 0) == 4, "zero_slab shrunk to 0");
        CHECK(pool.free_h.size() == 4, "4 chunks returned");
        CHECK(zero_slab.grow_to(pool, 2 * G, why), why.c_str());
        CHECK(zero_slab.mapped_bytes() == 2 * G, "zero_slab regrew to 2*G");
    }

    CHECK(cudaGetLastError() == cudaSuccess, "no sticky CUDA error");
    std::printf("ds4_kv_vmm_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
