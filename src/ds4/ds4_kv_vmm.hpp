// src/ds4/ds4_kv_vmm.hpp - Elastic CUDA VMM KV buffers and shrinkable expert slabs for maya-ds4.
//
// Reuses runtime-loaded CUDA Driver VMM entry points from ds4_peer_vmm.hpp (no libcuda link dep).
// At load (DS4_KV_ELASTIC=1), KV cache buffers reserve full max_context VA space while mapping
// only init_tokens worth of physical 2 MiB chunks. The reclaimed VRAM holds extra hot trunk experts
// in shrinkable VMM ExpertSlabs (with permanent HugeTLB RAM copies). When any conversation grows past
// its mapped KV boundary, the coldest elastic experts are evicted, their 2 MiB handles are unmapped
// and teleported into a ChunkPool, and mapped directly into the growing KV ElasticBuf — zero OOM risk
// because total reclaimable slab tail >= total unmapped KV VA across all parallel slots.
#pragma once
#if !defined(MAYA_USE_HIP)
#include "ds4_peer_vmm.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4::kv_vmm {

inline size_t align_up(size_t n, size_t a) { return a == 0 ? n : (n + a - 1) / a * a; }
inline size_t align_down(size_t n, size_t a) { return a == 0 ? n : (n / a) * a; }

struct ChunkPool {
    int dev = -1;
    size_t gran = 0;
    std::vector<CUmemGenericAllocationHandle> free_h;
    bool ok = false;

    ChunkPool() = default;
    ChunkPool(const ChunkPool&) = delete;
    ChunkPool& operator=(const ChunkPool&) = delete;
    ChunkPool(ChunkPool&& o) noexcept
        : dev(o.dev), gran(o.gran), free_h(std::move(o.free_h)), ok(o.ok) {
        o.dev = -1;
        o.gran = 0;
        o.free_h.clear();
        o.ok = false;
    }
    ChunkPool& operator=(ChunkPool&& o) noexcept {
        if (this != &o) {
            release_free();
            dev = o.dev;
            gran = o.gran;
            free_h = std::move(o.free_h);
            ok = o.ok;
            o.dev = -1;
            o.gran = 0;
            o.free_h.clear();
            o.ok = false;
        }
        return *this;
    }

    bool init(int cuda_dev, std::string& why) {
        release_free();
        const vmm::Api& a = vmm::api();
        if (!a.ok) {
            why = a.why;
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(cuda_dev);
        (void) cudaFree(nullptr);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cuda_dev;
        size_t g = 0;
        const CUresult r = a.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
        cudaSetDevice(cur);
        if (r != CUDA_SUCCESS || g == 0) {
            why = "cuMemGetAllocationGranularity failed (CUresult " + std::to_string((int) r) + ")";
            return false;
        }
        dev = cuda_dev;
        gran = g;
        ok = true;
        return true;
    }

    bool create_chunk(CUmemGenericAllocationHandle& out, std::string& why) const {
        const vmm::Api& a = vmm::api();
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        const CUresult r = a.create(&out, gran, &prop, 0);
        if (r != CUDA_SUCCESS) {
            out = 0;
            why = "cuMemCreate(" + std::to_string(gran) + ") failed (CUresult " + std::to_string((int) r) + ")";
            return false;
        }
        return true;
    }

    void push_free(CUmemGenericAllocationHandle h) {
        if (h != 0) free_h.push_back(h);
    }

    bool pop_or_create(CUmemGenericAllocationHandle& out, bool allow_create, std::string& why) {
        if (!free_h.empty()) {
            out = free_h.back();
            free_h.pop_back();
            return true;
        }
        if (!allow_create) {
            why = "kv_vmm ChunkPool exhausted";
            return false;
        }
        return create_chunk(out, why);
    }

    size_t free_bytes() const { return free_h.size() * gran; }

    void release_free() {
        const vmm::Api& a = vmm::api();
        if (a.ok) {
            for (CUmemGenericAllocationHandle h : free_h)
                if (h != 0) (void) a.release(h);
        }
        free_h.clear();
    }

    ~ChunkPool() { release_free(); }
};

struct ElasticBuf {
    void* ptr = nullptr;
    size_t va_bytes = 0;
    size_t gran = 0;
    int dev = -1;
    std::vector<CUmemGenericAllocationHandle> mapped_h;

    ElasticBuf() = default;
    ElasticBuf(const ElasticBuf&) = delete;
    ElasticBuf& operator=(const ElasticBuf&) = delete;
    ElasticBuf(ElasticBuf&& o) noexcept
        : ptr(o.ptr), va_bytes(o.va_bytes), gran(o.gran), dev(o.dev), mapped_h(std::move(o.mapped_h)) {
        o.ptr = nullptr;
        o.va_bytes = 0;
        o.gran = 0;
        o.dev = -1;
        o.mapped_h.clear();
    }
    ElasticBuf& operator=(ElasticBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            va_bytes = o.va_bytes;
            gran = o.gran;
            dev = o.dev;
            mapped_h = std::move(o.mapped_h);
            o.ptr = nullptr;
            o.va_bytes = 0;
            o.gran = 0;
            o.dev = -1;
            o.mapped_h.clear();
        }
        return *this;
    }

    size_t mapped_bytes() const { return mapped_h.size() * gran; }
    size_t unmapped_bytes() const { return va_bytes > mapped_bytes() ? va_bytes - mapped_bytes() : 0; }

    bool init(ChunkPool& pool, size_t full_bytes, size_t init_bytes, std::string& why) {
        release();
        if (!pool.ok || pool.gran == 0) {
            why = "ChunkPool not initialized";
            return false;
        }
        const vmm::Api& a = vmm::api();
        dev = pool.dev;
        gran = pool.gran;
        va_bytes = std::max(gran, align_up(full_bytes, gran));
        const size_t init_n = std::min(va_bytes / gran, align_up(std::max<size_t>(init_bytes, gran), gran) / gran);

        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        CUdeviceptr base = 0;
        CUresult r = a.reserve(&base, va_bytes, gran, 0, 0);
        if (r != CUDA_SUCCESS) {
            why = "cuMemAddressReserve(" + std::to_string(va_bytes) + ") failed (CUresult " + std::to_string((int) r) + ")";
            cudaSetDevice(cur);
            va_bytes = 0;
            return false;
        }
        ptr = (void*) base;

        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = dev;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        for (size_t i = 0; i < init_n; ++i) {
            CUmemGenericAllocationHandle h = 0;
            if (!pool.pop_or_create(h, true, why)) {
                release();
                cudaSetDevice(cur);
                return false;
            }
            const CUdeviceptr addr = base + i * gran;
            if ((r = a.map(addr, gran, 0, h, 0)) != CUDA_SUCCESS) {
                (void) a.release(h);
                why = "cuMemMap failed (CUresult " + std::to_string((int) r) + ")";
                release();
                cudaSetDevice(cur);
                return false;
            }
            mapped_h.push_back(h);
            if ((r = a.set_access(addr, gran, &acc, 1)) != CUDA_SUCCESS) {
                why = "cuMemSetAccess failed (CUresult " + std::to_string((int) r) + ")";
                release();
                cudaSetDevice(cur);
                return false;
            }
        }
        const cudaError_t ce = cudaMemset(ptr, 0, mapped_bytes());
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            why = std::string("cudaMemset on ElasticBuf init failed (") + cudaGetErrorString(ce) + ")";
            release();
            cudaSetDevice(cur);
            return false;
        }
        cudaSetDevice(cur);
        return true;
    }

    size_t chunks_needed_for(size_t target_bytes) const {
        if (gran == 0) return 0;
        const size_t want = std::min(va_bytes / gran, align_up(target_bytes, gran) / gran);
        return want > mapped_h.size() ? want - mapped_h.size() : 0;
    }

    bool grow_to(ChunkPool& pool, size_t target_bytes, std::string& why) {
        if (pool.dev != dev) {
            why = "ElasticBuf ChunkPool device mismatch";
            return false;
        }
        const size_t need = chunks_needed_for(target_bytes);
        if (need == 0) return true;
        const vmm::Api& a = vmm::api();
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);

        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = dev;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        const size_t old_n = mapped_h.size();
        const CUdeviceptr base = (CUdeviceptr) ptr;
        for (size_t k = 0; k < need; ++k) {
            CUmemGenericAllocationHandle h = 0;
            if (!pool.pop_or_create(h, false, why)) {
                cudaSetDevice(cur);
                return false;
            }
            const size_t idx = old_n + k;
            const CUdeviceptr addr = base + idx * gran;
            CUresult r = a.map(addr, gran, 0, h, 0);
            if (r != CUDA_SUCCESS) {
                pool.push_free(h);
                why = "ElasticBuf cuMemMap grow failed (CUresult " + std::to_string((int) r) + ")";
                cudaSetDevice(cur);
                return false;
            }
            mapped_h.push_back(h);
            r = a.set_access(addr, gran, &acc, 1);
            if (r != CUDA_SUCCESS) {
                why = "ElasticBuf cuMemSetAccess grow failed (CUresult " + std::to_string((int) r) + ")";
                cudaSetDevice(cur);
                return false;
            }
        }
        const size_t add_bytes = need * gran;
        cudaError_t ce = cudaMemset((uint8_t*) ptr + old_n * gran, 0, add_bytes);
        if (ce == cudaSuccess) ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            why = std::string("ElasticBuf cudaMemset grow failed (") + cudaGetErrorString(ce) + ")";
            cudaSetDevice(cur);
            return false;
        }
        cudaSetDevice(cur);
        return true;
    }

    size_t shrink_to(ChunkPool& pool, size_t keep_bytes) {
        if (gran == 0 || ptr == nullptr || pool.dev != dev) return 0;
        const size_t keep_n = std::min(mapped_h.size(), align_up(std::max<size_t>(keep_bytes, gran), gran) / gran);
        if (keep_n >= mapped_h.size()) return 0;
        const vmm::Api& a = vmm::api();
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        size_t freed = 0;
        const CUdeviceptr base = (CUdeviceptr) ptr;
        while (mapped_h.size() > keep_n) {
            const size_t idx = mapped_h.size() - 1;
            const CUmemGenericAllocationHandle h = mapped_h.back();
            mapped_h.pop_back();
            (void) a.unmap(base + idx * gran, gran);
            pool.push_free(h);
            ++freed;
        }
        cudaSetDevice(cur);
        return freed;
    }

    void release() {
        if (ptr == nullptr) return;
        const vmm::Api& a = vmm::api();
        if (a.ok) {
            int cur = 0;
            cudaGetDevice(&cur);
            cudaSetDevice(dev);
            const CUdeviceptr base = (CUdeviceptr) ptr;
            for (size_t i = 0; i < mapped_h.size(); ++i) {
                (void) a.unmap(base + i * gran, gran);
                if (mapped_h[i] != 0) (void) a.release(mapped_h[i]);
            }
            (void) a.addr_free(base, va_bytes);
            cudaSetDevice(cur);
        }
        mapped_h.clear();
        ptr = nullptr;
        va_bytes = 0;
        gran = 0;
        dev = -1;
    }

    ~ElasticBuf() { release(); }
};

struct ExpertSlab {
    void* ptr = nullptr;
    size_t va_bytes = 0;
    size_t static_bytes = 0;
    size_t gran = 0;
    int dev = -1;
    CUmemGenericAllocationHandle static_h = 0;
    std::vector<CUmemGenericAllocationHandle> tail_h;

    ExpertSlab() = default;
    // Layer is copied before el_slab.init() (when empty); copying a live VMM slab is invalid.
    ExpertSlab(const ExpertSlab& o) noexcept { (void) o; }
    ExpertSlab& operator=(const ExpertSlab& o) noexcept {
        if (this != &o) release();
        return *this;
    }
    ExpertSlab(ExpertSlab&& o) noexcept
        : ptr(o.ptr), va_bytes(o.va_bytes), static_bytes(o.static_bytes), gran(o.gran), dev(o.dev),
          static_h(o.static_h), tail_h(std::move(o.tail_h)) {
        o.ptr = nullptr;
        o.va_bytes = 0;
        o.static_bytes = 0;
        o.gran = 0;
        o.dev = -1;
        o.static_h = 0;
        o.tail_h.clear();
    }
    ExpertSlab& operator=(ExpertSlab&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            va_bytes = o.va_bytes;
            static_bytes = o.static_bytes;
            gran = o.gran;
            dev = o.dev;
            static_h = o.static_h;
            tail_h = std::move(o.tail_h);
            o.ptr = nullptr;
            o.va_bytes = 0;
            o.static_bytes = 0;
            o.gran = 0;
            o.dev = -1;
            o.static_h = 0;
            o.tail_h.clear();
        }
        return *this;
    }

    size_t mapped_bytes() const { return static_bytes + tail_h.size() * gran; }
    size_t reclaimable_bytes() const { return va_bytes > static_bytes ? va_bytes - static_bytes : 0; }

    bool init(ChunkPool& pool, size_t full_bytes, size_t min_bytes, std::string& why) {
        release();
        if (!pool.ok || pool.gran == 0) {
            why = "ChunkPool not initialized";
            return false;
        }
        if (full_bytes == 0) return true;
        const vmm::Api& a = vmm::api();
        dev = pool.dev;
        gran = pool.gran;
        va_bytes = align_up(full_bytes, gran);
        static_bytes = std::min(va_bytes, align_down(min_bytes, gran));
        const size_t tail_n = (va_bytes - static_bytes) / gran;

        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        CUdeviceptr base = 0;
        CUresult r = a.reserve(&base, va_bytes, gran, 0, 0);
        if (r != CUDA_SUCCESS) {
            why = "ExpertSlab cuMemAddressReserve(" + std::to_string(va_bytes) + ") failed (CUresult " +
                  std::to_string((int) r) + ")";
            cudaSetDevice(cur);
            va_bytes = static_bytes = 0;
            return false;
        }
        ptr = (void*) base;

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = dev;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        if (static_bytes > 0) {
            if ((r = a.create(&static_h, static_bytes, &prop, 0)) != CUDA_SUCCESS) {
                static_h = 0;
                why = "ExpertSlab cuMemCreate(static) failed (CUresult " + std::to_string((int) r) + ")";
                release();
                cudaSetDevice(cur);
                return false;
            }
            if ((r = a.map(base, static_bytes, 0, static_h, 0)) != CUDA_SUCCESS ||
                (r = a.set_access(base, static_bytes, &acc, 1)) != CUDA_SUCCESS) {
                why = "ExpertSlab static map/access failed (CUresult " + std::to_string((int) r) + ")";
                release();
                cudaSetDevice(cur);
                return false;
            }
        }

        for (size_t i = 0; i < tail_n; ++i) {
            CUmemGenericAllocationHandle h = 0;
            if (!pool.pop_or_create(h, true, why)) {
                release();
                cudaSetDevice(cur);
                return false;
            }
            const CUdeviceptr addr = base + static_bytes + i * gran;
            if ((r = a.map(addr, gran, 0, h, 0)) != CUDA_SUCCESS) {
                (void) a.release(h);
                why = "ExpertSlab tail cuMemMap failed (CUresult " + std::to_string((int) r) + ")";
                release();
                cudaSetDevice(cur);
                return false;
            }
            tail_h.push_back(h);
            if ((r = a.set_access(addr, gran, &acc, 1)) != CUDA_SUCCESS) {
                why = "ExpertSlab tail cuMemSetAccess failed (CUresult " + std::to_string((int) r) + ")";
                release();
                cudaSetDevice(cur);
                return false;
            }
        }
        cudaSetDevice(cur);
        return true;
    }

    size_t chunks_needed_for(size_t live_bytes) const {
        if (gran == 0 || ptr == nullptr) return 0;
        const size_t want_end = std::min(va_bytes, std::max(static_bytes, align_up(live_bytes, gran)));
        const size_t cur_end = mapped_bytes();
        return want_end > cur_end ? (want_end - cur_end) / gran : 0;
    }

    size_t shrink_to(ChunkPool& pool, size_t live_bytes) {
        if (gran == 0 || ptr == nullptr || pool.dev != dev) return 0;
        const size_t keep_end = std::max(static_bytes, align_up(live_bytes, gran));
        const size_t keep_n = keep_end > static_bytes ? (keep_end - static_bytes) / gran : 0;
        if (keep_n >= tail_h.size()) return 0;
        const vmm::Api& a = vmm::api();
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        size_t freed = 0;
        const CUdeviceptr base = (CUdeviceptr) ptr;
        while (tail_h.size() > keep_n) {
            const size_t idx = tail_h.size() - 1;
            const CUmemGenericAllocationHandle h = tail_h.back();
            tail_h.pop_back();
            (void) a.unmap(base + static_bytes + idx * gran, gran);
            pool.push_free(h);
            ++freed;
        }
        cudaSetDevice(cur);
        return freed;
    }

    bool grow_to(ChunkPool& pool, size_t live_bytes, std::string& why) {
        if (pool.dev != dev) {
            why = "ExpertSlab ChunkPool device mismatch";
            return false;
        }
        const size_t need = chunks_needed_for(live_bytes);
        if (need == 0) return true;
        const vmm::Api& a = vmm::api();
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = dev;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        const CUdeviceptr base = (CUdeviceptr) ptr;
        for (size_t k = 0; k < need; ++k) {
            CUmemGenericAllocationHandle h = 0;
            if (!pool.pop_or_create(h, false, why)) {
                cudaSetDevice(cur);
                return false;
            }
            const size_t idx = tail_h.size();
            const CUdeviceptr addr = base + static_bytes + idx * gran;
            CUresult r = a.map(addr, gran, 0, h, 0);
            if (r != CUDA_SUCCESS) {
                pool.push_free(h);
                why = "ExpertSlab cuMemMap grow failed (CUresult " + std::to_string((int) r) + ")";
                cudaSetDevice(cur);
                return false;
            }
            tail_h.push_back(h);
            r = a.set_access(addr, gran, &acc, 1);
            if (r != CUDA_SUCCESS) {
                why = "ExpertSlab cuMemSetAccess grow failed (CUresult " + std::to_string((int) r) + ")";
                cudaSetDevice(cur);
                return false;
            }
        }
        cudaSetDevice(cur);
        return true;
    }

    void release() {
        if (ptr == nullptr) return;
        const vmm::Api& a = vmm::api();
        if (a.ok) {
            int cur = 0;
            cudaGetDevice(&cur);
            cudaSetDevice(dev);
            const CUdeviceptr base = (CUdeviceptr) ptr;
            for (size_t i = 0; i < tail_h.size(); ++i) {
                (void) a.unmap(base + static_bytes + i * gran, gran);
                if (tail_h[i] != 0) (void) a.release(tail_h[i]);
            }
            if (static_h != 0) {
                (void) a.unmap(base, static_bytes);
                (void) a.release(static_h);
            }
            (void) a.addr_free(base, va_bytes);
            cudaSetDevice(cur);
        }
        static_h = 0;
        tail_h.clear();
        ptr = nullptr;
        va_bytes = static_bytes = 0;
        gran = 0;
        dev = -1;
    }

    ~ExpertSlab() { release(); }
};

}  // namespace maya::ds4::kv_vmm
#endif
