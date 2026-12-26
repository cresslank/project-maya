// tests/ds4_graph_handoff_test.cu - Tiny-VRAM (<4 MiB) CUDA unit test verifying 2-stream device-side mapped-memory
// flag-spin hand-offs (xfer_put / xfer_get) inside captured CUDA graphs with cudaGraphExecKernelNodeSetParams seq
// re-feeding, bit-exact eager parity, and clean graph invalidation/recapture across epochs.
#include "ds4_graph_policy.hpp"
#include "ds4_kernels.cuh"
#include "ds4_pdl.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                                                    \
    do {                                                                                               \
        if (!(expr)) {                                                                                 \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

#if !defined(MAYA_USE_HIP)
namespace {

using namespace maya::ds4;

__global__ void stage_transform_kernel(const float* __restrict__ in, float* __restrict__ out, int n, float bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 1.25f + bias;
}

// Simulates head_dev's ungraphed post-forward verify kernel reading/writing DS4_SPEC_HMAP host-mapped d_ints/d_confv.
__global__ void spec_hmap_verify_kernel(const float* __restrict__ logits, const int* __restrict__ drafts_in,
                                        int* __restrict__ verdict_out, float* __restrict__ conf_out, int n, int step) {
    const int i = threadIdx.x;
    if (i < n) {
        verdict_out[i] = drafts_in[i] ^ (step * 17 + i * 3);
        conf_out[i] = logits[i] + 0.5f * (float) i;
    }
}

void run_stage_transform(const float* in, float* out, int n, float bias, cudaStream_t s) {
    graphs::Dyn dyn;
    raw_launch(stage_transform_kernel, (n + 255) / 256, 256, 0, s, in, out, n, bias);
}

struct CapturedGraph {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t x = nullptr;
    std::vector<graphs::Entry> cap;
    std::vector<unsigned char> capa;
    std::vector<cudaGraphNode_t> node;

    void destroy() {
        if (x != nullptr) cudaGraphExecDestroy(x);
        if (g != nullptr) cudaGraphDestroy(g);
        x = nullptr;
        g = nullptr;
        cap.clear();
        capa.clear();
        node.clear();
    }
};

bool match_graph_nodes(CapturedGraph& m) {
    size_t nn = 0;
    if (cudaGraphGetNodes(m.g, nullptr, &nn) != cudaSuccess || nn == 0) return false;
    std::vector<cudaGraphNode_t> ns(nn);
    if (cudaGraphGetNodes(m.g, ns.data(), &nn) != cudaSuccess) return false;
    ns.resize(nn);
    struct Kn {
        cudaGraphNode_t n;
        cudaKernelNodeParams p;
    };
    std::vector<Kn> kns;
    for (cudaGraphNode_t n : ns) {
        cudaGraphNodeType ty;
        if (cudaGraphNodeGetType(n, &ty) != cudaSuccess) return false;
        if (ty != cudaGraphNodeTypeKernel) continue;
        Kn k{n, {}};
        if (cudaGraphKernelNodeGetParams(n, &k.p) != cudaSuccess) return false;
        kns.push_back(k);
    }
    if (kns.size() != m.cap.size()) return false;
    m.node.assign(m.cap.size(), nullptr);
    std::vector<char> used(kns.size(), 0);
    for (size_t i = 0; i < m.cap.size(); ++i) {
        const graphs::Entry& e = m.cap[i];
        for (size_t u = 0; u < kns.size(); ++u) {
            if (used[u] || kns[u].p.func != reinterpret_cast<void*>(e.k)) continue;
            if (std::memcmp(&kns[u].p.gridDim, &e.grid, sizeof(dim3)) != 0 ||
                std::memcmp(&kns[u].p.blockDim, &e.block, sizeof(dim3)) != 0 ||
                kns[u].p.sharedMemBytes != e.smem)
                continue;
            size_t off = e.at;
            bool eq = true;
            for (int a = 0; eq && a < e.n; ++a) {
                eq = kns[u].p.kernelParams[a] != nullptr &&
                     std::memcmp(kns[u].p.kernelParams[a], m.capa.data() + off, e.sz[a]) == 0;
                off += e.sz[a];
            }
            if (!eq) continue;
            used[u] = 1;
            m.node[i] = kns[u].n;
            break;
        }
        if (m.node[i] == nullptr) return false;
    }
    return true;
}

bool refill_graph(CapturedGraph& m, const graphs::Journal& src) {
    if (src.bad || src.e.size() != m.cap.size()) return false;
    void* vp[graphs::kMaxArgs];
    for (size_t i = 0; i < src.e.size(); ++i) {
        const graphs::Entry& c = m.cap[i];
        const graphs::Entry& f = src.e[i];
        if (f.k != c.k || f.n != c.n) return false;
        for (int a = 0; a < c.n; ++a)
            if (f.sz[a] != c.sz[a]) return false;
        if (!c.dyn) continue;
        cudaKernelNodeParams p = {};
        p.func = reinterpret_cast<void*>(f.k);
        p.gridDim = f.grid;
        p.blockDim = f.block;
        p.sharedMemBytes = f.smem;
        size_t off = f.at;
        for (int a = 0; a < f.n; ++a) {
            vp[a] = const_cast<unsigned char*>(src.a.data()) + off;
            off += f.sz[a];
        }
        p.kernelParams = vp;
        if (cudaGraphExecKernelNodeSetParams(m.x, m.node[i], &p) != cudaSuccess) return false;
    }
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::puts("ds4_graph_handoff_test: skipped (no CUDA device)");
        return 77;
    }
    CHECK(cudaSetDevice(0) == cudaSuccess);

    // Verify mapped host memory + two independent non-blocking streams (producer graph + consumer graph).
    constexpr int kN = 4096;
    constexpr size_t kBytes = (size_t) kN * sizeof(float);
    float *d_in = nullptr, *d_mid_a = nullptr, *d_mid_b = nullptr, *d_out = nullptr;
    unsigned* d_xcnt = nullptr;
    uint8_t* h_stage = nullptr;
    unsigned* h_flag = nullptr;
    CHECK(cudaMalloc(&d_in, kBytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_mid_a, kBytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_mid_b, kBytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_out, kBytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_xcnt, 4 * sizeof(unsigned)) == cudaSuccess);
    CHECK(cudaMemset(d_xcnt, 0, 4 * sizeof(unsigned)) == cudaSuccess);
    CHECK(cudaHostAlloc(&h_stage, kBytes + 64, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    CHECK(cudaHostAlloc(&h_flag, 32 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    std::memset(h_stage, 0, kBytes + 64);
    std::memset(h_flag, 0, 32 * sizeof(unsigned));

    // Host-mapped spec_hmap buffers (d_ints & d_confv on head_dev, used outside captured forward graphs).
    constexpr int kSpecWin = 16;
    int* hmap_ints = nullptr;
    float* hmap_conf = nullptr;
    CHECK(cudaHostAlloc(&hmap_ints, (size_t) 4 * kSpecWin * sizeof(int) + 64,
                        cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    CHECK(cudaHostAlloc(&hmap_conf, (size_t) kSpecWin * sizeof(float) + 64,
                        cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    void *dp_ints = nullptr, *dp_conf = nullptr;
    CHECK(cudaHostGetDevicePointer(&dp_ints, hmap_ints, 0) == cudaSuccess && dp_ints == hmap_ints);
    CHECK(cudaHostGetDevicePointer(&dp_conf, hmap_conf, 0) == cudaSuccess && dp_conf == hmap_conf);
    std::memset(hmap_ints, 0, (size_t) 4 * kSpecWin * sizeof(int) + 64);
    std::memset(hmap_conf, 0, (size_t) kSpecWin * sizeof(float) + 64);

    cudaStream_t st_prod = nullptr, st_cons = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st_prod, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&st_cons, cudaStreamNonBlocking) == cudaSuccess);

    Xfer xput{}, xget{};
    xput.n = 1;
    xput.src[0] = d_mid_a;
    xput.dst[0] = h_stage;
    xput.bytes[0] = kBytes;
    xget.n = 1;
    xget.src[0] = h_stage;
    xget.dst[0] = d_mid_b;
    xget.bytes[0] = kBytes;

    std::vector<float> h_in(kN), h_ref(kN), h_got(kN);
    for (int i = 0; i < kN; ++i) h_in[(size_t) i] = (float) ((i % 37) - 18) * 0.125f;
    CHECK(cudaMemcpy(d_in, h_in.data(), kBytes, cudaMemcpyHostToDevice) == cudaSuccess);

    auto run_prod = [&](unsigned seq, float bias) {
        run_stage_transform(d_in, d_mid_a, kN, bias, st_prod);
        xfer_put(xput, h_flag, seq, d_xcnt, st_prod);
    };
    auto run_cons = [&](unsigned seq, float bias) {
        xfer_get(xget, h_flag, seq, st_cons);
        run_stage_transform(d_mid_b, d_out, kN, bias, st_cons);
    };

    CapturedGraph g_prod, g_cons;
    GraphEpochTracker epochs;
    uint64_t cached_vram_epoch = ~0ull;
    unsigned seq = 0;
    int captures = 0, replays = 0;

    for (int step = 0; step < 12; ++step) {
        // Trigger a simulated DS4_GLOBAL_POOL vram_tab epoch invalidation at step 5 and Elastic KV VMM at step 9.
        if (step == 5) CHECK(epochs.note_vram_tab_change());
        if (step == 9) CHECK(epochs.note_kv_vmm_change());
        const uint64_t cur_epoch = (epochs.kv_vmm_epoch << 32) ^ epochs.effective_vram_epoch();

        // Eager reference using its own seq.
        const unsigned ref_seq = ++seq;
        const float b0 = 0.25f * (float) (step + 1);
        const float b1 = -0.5f * (float) (step + 1);
        run_prod(ref_seq, b0);
        run_cons(ref_seq, b1);
        CHECK(cudaStreamSynchronize(st_prod) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st_cons) == cudaSuccess);
        CHECK(cudaMemcpy(h_ref.data(), d_out, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess);

        // Graphed execution using independent producer/consumer graphs + mapped-memory flag spin.
        const unsigned gr_seq = ++seq;
        if (g_prod.x == nullptr || cached_vram_epoch != cur_epoch) {
            g_prod.destroy();
            g_cons.destroy();
            graphs::Journal jp, jc;
            graphs::t_journal = &jp;
            graphs::t_mode = graphs::Mode::kCapture;
            CHECK(cudaStreamBeginCapture(st_prod, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            run_prod(gr_seq, b0);
            CHECK(cudaStreamEndCapture(st_prod, &g_prod.g) == cudaSuccess);
            graphs::t_journal = &jc;
            CHECK(cudaStreamBeginCapture(st_cons, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            run_cons(gr_seq, b1);
            CHECK(cudaStreamEndCapture(st_cons, &g_cons.g) == cudaSuccess);
            graphs::t_mode = graphs::Mode::kEager;
            graphs::t_journal = nullptr;

            CHECK(cudaGraphInstantiateWithFlags(&g_prod.x, g_prod.g, 0) == cudaSuccess);
            CHECK(cudaGraphInstantiateWithFlags(&g_cons.x, g_cons.g, 0) == cudaSuccess);
            g_prod.cap = std::move(jp.e);
            g_prod.capa = std::move(jp.a);
            g_cons.cap = std::move(jc.e);
            g_cons.capa = std::move(jc.a);
            CHECK(match_graph_nodes(g_prod));
            CHECK(match_graph_nodes(g_cons));
            cached_vram_epoch = cur_epoch;
            ++captures;
        } else {
            graphs::Journal fp, fc;
            graphs::t_mode = graphs::Mode::kFill;
            graphs::t_journal = &fp;
            run_prod(gr_seq, b0);
            graphs::t_journal = &fc;
            run_cons(gr_seq, b1);
            graphs::t_mode = graphs::Mode::kEager;
            graphs::t_journal = nullptr;
            CHECK(refill_graph(g_prod, fp));
            CHECK(refill_graph(g_cons, fc));
            ++replays;
        }
        CHECK(cudaGraphLaunch(g_prod.x, st_prod) == cudaSuccess);
        CHECK(cudaGraphLaunch(g_cons.x, st_cons) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st_prod) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st_cons) == cudaSuccess);
        CHECK(cudaMemcpy(h_got.data(), d_out, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess);

        // Bit-for-bit parity with eager path!
        CHECK(std::memcmp(h_ref.data(), h_got.data(), kBytes) == 0);

        // Verify DS4_SPEC_HMAP=1 host-mapped d_ints / d_confv read/write ordering right after graphed forward sync
        // (zero stale reads across both capture and replay steps).
        constexpr int kDrafts = 6;
        int drafts_in[kDrafts];
        for (int i = 0; i < kDrafts; ++i) drafts_in[i] = 1000 + step * 31 + i * 7;
        std::memcpy(hmap_ints + 3 * kSpecWin, drafts_in, (size_t) kDrafts * sizeof(int));
        std::atomic_thread_fence(std::memory_order_release);
        spec_hmap_verify_kernel<<<1, 32, 0, st_cons>>>(d_out, hmap_ints + 3 * kSpecWin, hmap_ints + 2 * kSpecWin,
                                                       hmap_conf, kDrafts, step);
        CHECK(cudaStreamSynchronize(st_cons) == cudaSuccess);
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int i = 0; i < kDrafts; ++i) {
            CHECK(hmap_ints[2 * kSpecWin + i] == (drafts_in[i] ^ (step * 17 + i * 3)));
            CHECK(hmap_conf[i] == h_ref[(size_t) i] + 0.5f * (float) i);
        }
    }

    CHECK(captures == 3);   // initial capture + vram_tab invalidation + kv_vmm invalidation
    CHECK(replays == 9);

    g_prod.destroy();
    g_cons.destroy();
    cudaStreamDestroy(st_prod);
    cudaStreamDestroy(st_cons);
    cudaFreeHost(hmap_conf);
    cudaFreeHost(hmap_ints);
    cudaFreeHost(h_stage);
    cudaFreeHost(h_flag);
    cudaFree(d_xcnt);
    cudaFree(d_in);
    cudaFree(d_mid_a);
    cudaFree(d_mid_b);
    cudaFree(d_out);
    std::puts("ds4_graph_handoff_test: PASS (bit-exact parity, 3 captures / 9 replays, spec_hmap ordering verified)");
    return 0;
}
#else
int main() {
    std::puts("ds4_graph_handoff_test: skipped (HIP build)");
    return 77;
}
#endif
