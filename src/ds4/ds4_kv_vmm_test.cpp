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
    pool.release_free();

    // 2. Multi-GPU independent ChunkPools, lockstep grow/shrink/teleport, and cross-device guard (<16 MiB total)
    if (n_dev >= 2) {
        std::vector<maya::ds4::kv_vmm::ChunkPool> pools(2);
        CHECK(pools[0].init(0, why), why.c_str());
        CHECK(pools[1].init(1, why), why.c_str());
        if (!g_fail) {
            const size_t G0 = pools[0].gran, G1 = pools[1].gran;
            std::vector<maya::ds4::kv_vmm::ElasticBuf> kvs(2);
            std::vector<maya::ds4::kv_vmm::ExpertSlab> slabs(2);
            CHECK(kvs[0].init(pools[0], 4 * G0, 1 * G0, why), why.c_str());
            CHECK(kvs[1].init(pools[1], 4 * G1, 1 * G1, why), why.c_str());
            CHECK(slabs[0].init(pools[0], 3 * G0, 0, why), why.c_str());
            CHECK(slabs[1].init(pools[1], 3 * G1, 0, why), why.c_str());
            CHECK(kvs[0].dev == 0 && kvs[1].dev == 1, "ElasticBuf dev ids");
            CHECK(slabs[0].dev == 0 && slabs[1].dev == 1, "ExpertSlab dev ids");

            // Cross-device mismatch must fail cleanly (never teleport GPU0 handle to GPU1)
            CHECK(slabs[0].shrink_to(pools[1], 0) == 0, "cross-device slab shrink rejected");
            CHECK(!kvs[0].grow_to(pools[1], 2 * G0, why), "cross-device kv grow rejected");
            CHECK(!slabs[1].grow_to(pools[0], 3 * G1, why), "cross-device slab grow rejected");

            // Distinct device-resident patterns on GPU 0 and GPU 1
            std::vector<uint32_t> pat0(G0 / 4, 0xDEADBEEFu), pat1(G1 / 4, 0xCAFEBABEu);
            std::vector<uint32_t> sp0(G0 / 4, 0x11223344u), sp1(G1 / 4, 0x55667788u);
            CHECK(cudaSetDevice(0) == cudaSuccess &&
                      cudaMemcpy(kvs[0].ptr, pat0.data(), G0, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(slabs[0].ptr, sp0.data(), G0, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaDeviceSynchronize() == cudaSuccess,
                  "write GPU 0 initial patterns");
            CHECK(cudaSetDevice(1) == cudaSuccess &&
                      cudaMemcpy(kvs[1].ptr, pat1.data(), G1, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(slabs[1].ptr, sp1.data(), G1, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaDeviceSynchronize() == cudaSuccess,
                  "write GPU 1 initial patterns");

            // Lockstep teleport: shrink both slabs by 2 chunks -> grow both KV buffers to 3 chunks
            CHECK(slabs[0].shrink_to(pools[0], 1 * G0) == 2, "GPU 0 slab freed 2 chunks");
            CHECK(slabs[1].shrink_to(pools[1], 1 * G1) == 2, "GPU 1 slab freed 2 chunks");
            CHECK(pools[0].free_h.size() == 2 && pools[1].free_h.size() == 2, "both pools hold 2 chunks");
            CHECK(kvs[0].grow_to(pools[0], 3 * G0, why), why.c_str());
            CHECK(kvs[1].grow_to(pools[1], 3 * G1, why), why.c_str());
            CHECK(kvs[0].mapped_bytes() == 3 * G0 && kvs[1].mapped_bytes() == 3 * G1, "both KVs grew to 3*G");
            CHECK(pools[0].free_h.empty() && pools[1].free_h.empty(), "both pools drained");

            // Verify chunk 0 preserved and newly grown chunk 2 zeroed on both devices
            std::vector<uint32_t> g0_c0(G0 / 4, 0), g0_c2(G0 / 4, 0xFFFFFFFFu);
            std::vector<uint32_t> g1_c0(G1 / 4, 0), g1_c2(G1 / 4, 0xFFFFFFFFu);
            CHECK(cudaSetDevice(0) == cudaSuccess &&
                      cudaMemcpy(g0_c0.data(), kvs[0].ptr, G0, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(g0_c2.data(), (uint8_t*) kvs[0].ptr + 2 * G0, G0, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "readback GPU 0 kv");
            CHECK(cudaSetDevice(1) == cudaSuccess &&
                      cudaMemcpy(g1_c0.data(), kvs[1].ptr, G1, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(g1_c2.data(), (uint8_t*) kvs[1].ptr + 2 * G1, G1, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "readback GPU 1 kv");
            CHECK(g0_c0[0] == 0xDEADBEEFu && g0_c0.back() == 0xDEADBEEFu && g0_c2[0] == 0u && g0_c2.back() == 0u,
                  "GPU 0 kv preserved + tail zeroed");
            CHECK(g1_c0[0] == 0xCAFEBABEu && g1_c0.back() == 0xCAFEBABEu && g1_c2[0] == 0u && g1_c2.back() == 0u,
                  "GPU 1 kv preserved + tail zeroed");

            // Lockstep shrink KVs back to 1*G and regrow both slabs back to 3*G
            CHECK(kvs[0].shrink_to(pools[0], 1 * G0) == 2, "GPU 0 kv shrink freed 2 chunks");
            CHECK(kvs[1].shrink_to(pools[1], 1 * G1) == 2, "GPU 1 kv shrink freed 2 chunks");
            CHECK(slabs[0].grow_to(pools[0], 3 * G0, why), why.c_str());
            CHECK(slabs[1].grow_to(pools[1], 3 * G1, why), why.c_str());
            CHECK(slabs[0].mapped_bytes() == 3 * G0 && slabs[1].mapped_bytes() == 3 * G1, "both slabs regrew");
            CHECK(pools[0].free_h.empty() && pools[1].free_h.empty(), "both pools empty after regrow");

            // Verify slab chunk 0 preserved and regrown chunk 2 writable on both GPUs
            std::vector<uint32_t> s0_got(G0 / 4, 0), s1_got(G1 / 4, 0);
            CHECK(cudaSetDevice(0) == cudaSuccess &&
                      cudaMemcpy(s0_got.data(), slabs[0].ptr, G0, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy((uint8_t*) slabs[0].ptr + 2 * G0, pat0.data(), G0, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaDeviceSynchronize() == cudaSuccess,
                  "verify GPU 0 slab restore");
            CHECK(cudaSetDevice(1) == cudaSuccess &&
                      cudaMemcpy(s1_got.data(), slabs[1].ptr, G1, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy((uint8_t*) slabs[1].ptr + 2 * G1, pat1.data(), G1, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaDeviceSynchronize() == cudaSuccess,
                  "verify GPU 1 slab restore");
            CHECK(s0_got[0] == 0x11223344u && s0_got.back() == 0x11223344u, "GPU 0 slab prefix intact");
            CHECK(s1_got[0] == 0x55667788u && s1_got.back() == 0x55667788u, "GPU 1 slab prefix intact");
            (void) cudaSetDevice(0);
            std::printf("ds4_kv_vmm_test: 2-GPU lockstep teleport verified (dev 0 & 1)\n");
        }
    } else {
        std::printf("ds4_kv_vmm_test: < 2 CUDA devices (%d), skipping 2-GPU subtest\n", n_dev);
    }

    CHECK(cudaGetLastError() == cudaSuccess, "no sticky CUDA error");
    std::printf("ds4_kv_vmm_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
