// Wave A Unit & On-GPU Verification Suite
// Tests: PinnedArena (large/regular/shared), PinnedRing<4>, copy_blobs_batched,
//        HostGraphLaunch (sync + async), DirectFileReader (IOCP/pread QD=16),
//        PDL helpers (pdl_device_supported / pdl_kernel_ready / launch_pdl), WAITPKG.
#include "../src/memory/pinned_arena.hpp"
#include "../src/transport/dma_batch.cuh"
#include "../src/transport/pinned_ring.cuh"
#include "../src/runtime/host_graph_launch.hpp"
#include "../src/platform/direct_file.hpp"
#include "../src/runtime/pdl.cuh"
#include "../src/hardware/waitpkg_pause.hpp"
#include "../src/runtime/split_schedule.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__); \
        ++g_fail; \
    } else { \
        std::printf("[PASS] %s\n", msg); \
    } \
} while (0)

__global__ void k_add_one(int *data, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += 1;
}

__global__ void k_pdl_tag(int *out, int val) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    wizza::runtime::pdl_wait();
    if (i == 0) out[0] = val;
    wizza::runtime::pdl_trigger();
}

int main() {
    // 1. PinnedArena
    {
        wizza::mem::PinnedArena arena;
        const size_t sz = 4u << 20;
        const bool ok = arena.allocate(sz, true);
        CHECK(ok && arena.data != nullptr && arena.size >= sz, "PinnedArena allocate 4 MiB");
        std::printf("       backing=%s large=%d avail=%.2f GiB\n",
                    wizza::mem::PinnedArena::backing_name(arena.backing),
                    int(arena.large),
                    double(wizza::mem::host_available_ram_bytes()) / 1073741824.0);
        std::memset(arena.data, 0x5A, 4096);
        CHECK(arena.data[0] == 0x5A && arena.data[4095] == 0x5A, "PinnedArena R/W");
        const bool reg = arena.register_cuda();
        CHECK(reg, "PinnedArena cudaHostRegister");
        arena.release();
        CHECK(arena.data == nullptr && !arena.cuda_registered, "PinnedArena release");
    }

#ifdef _WIN32
    // 1b. Named SharedArena create/attach/mismatch rejection
    {
        std::string err;
        const std::string name = "win:Local\\wizza-wavea-test-arena";
        wizza::mem::PinnedArena a1, a2, a3;
        CHECK(a1.open_shared(name, 65536, 0x123456789ABCDEF0ull, err), "SharedArena create");
        std::memset(a1.data, 0x3C, 128);
        CHECK(a2.open_shared(name, 65536, 0x123456789ABCDEF0ull, err), "SharedArena attach same hash");
        CHECK(a2.data[0] == 0x3C && a2.data[127] == 0x3C, "SharedArena coherent bytes");
        CHECK(!a3.open_shared(name, 65536, 0xDEADBEEFull, err), "SharedArena rejects wrong pack_hash");
    }
#endif

    // 2. PinnedRing<4> wrap-around H2D/D2H roundtrip
    {
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreate(&st) == cudaSuccess, "cudaStreamCreate");
        wizza::transport::PinnedRing<4> ring;
        CHECK(ring.reserve(128u << 10), "PinnedRing::reserve(128 KiB)");
        int *d_buf = nullptr;
        CHECK(cudaMalloc(&d_buf, 16384 * sizeof(int)) == cudaSuccess, "cudaMalloc for PinnedRing");
        std::vector<int> src(16384), dst(16384);
        bool exact = true;
        for (int round = 0; round < 12; ++round) {
            for (int i = 0; i < 16384; ++i) src[i] = round * 100000 + i;
            if (ring.h2d(d_buf, src.data(), src.size() * sizeof(int), st) != cudaSuccess) exact = false;
            if (ring.d2h_sync(dst.data(), d_buf, dst.size() * sizeof(int), st) != cudaSuccess) exact = false;
            if (std::memcmp(src.data(), dst.data(), src.size() * sizeof(int)) != 0) exact = false;
        }
        CHECK(exact, "PinnedRing<4> 12-round wrap-around exact roundtrip");
        ring.release();
        cudaFree(d_buf);

        // 3. copy_blobs_batched (3 independent pinned blobs + uniform blobs)
        constexpr size_t kN = 3;
        constexpr size_t kBytes = 4096 * sizeof(int);
        int *h_src[kN] = {}, *d_dst[kN] = {};
        const void *srcs[kN] = {};
        void *dsts[kN] = {};
        size_t lens[kN] = {kBytes, kBytes, kBytes};
        for (size_t b = 0; b < kN; ++b) {
            cudaHostAlloc(&h_src[b], kBytes, cudaHostAllocDefault);
            cudaMalloc(&d_dst[b], kBytes);
            for (size_t i = 0; i < 4096; ++i) h_src[b][i] = int(b * 10000 + i);
            srcs[b] = h_src[b];
            dsts[b] = d_dst[b];
        }
        CHECK(wizza::transport::copy_blobs_batched(dsts, srcs, lens, kN, st) == cudaSuccess,
              "copy_blobs_batched(3) H2D");
        bool batch_ok = true;
        for (size_t b = 0; b < kN; ++b) {
            std::vector<int> chk(4096);
            cudaMemcpyAsync(chk.data(), d_dst[b], kBytes, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            if (std::memcmp(chk.data(), h_src[b], kBytes) != 0) batch_ok = false;
            cudaFreeHost(h_src[b]);
            cudaFree(d_dst[b]);
        }
        CHECK(batch_ok, "copy_blobs_batched byte-exact verify");

        // 4. HostGraphLaunch (sync + async threaded)
        int *d_val = nullptr;
        cudaMalloc(&d_val, 256 * sizeof(int));
        cudaMemset(d_val, 0, 256 * sizeof(int));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "graph begin capture");
        k_add_one<<<1, 256, 0, st>>>(d_val, 256);
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess && graph != nullptr, "graph end capture");
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate");
        cudaGraphDestroy(graph);
        {
            wizza::runtime::HostGraphLaunch hgl_sync(exec, st, 0, false);
            CHECK(hgl_sync.finish() == cudaSuccess, "HostGraphLaunch sync");
        }
        {
            wizza::runtime::HostGraphLaunch hgl_thr(exec, st, 0, true);
            CHECK(hgl_thr.finish() == cudaSuccess, "HostGraphLaunch threaded");
        }
        cudaStreamSynchronize(st);
        std::vector<int> gchk(256, 0);
        cudaMemcpy(gchk.data(), d_val, 256 * sizeof(int), cudaMemcpyDeviceToHost);
        CHECK(gchk[0] == 2 && gchk[255] == 2, "HostGraphLaunch executed 2x accurately");

        // 5. PDL helpers (safe fallback on SM 89, real attribute on SM 90+)
        {
            wizza::runtime::PdlScopeGuard guard(true);
            wizza::runtime::launch_pdl(k_pdl_tag, dim3(1), dim3(32), 0, st, d_val, 777);
            cudaStreamSynchronize(st);
            int got = 0;
            cudaMemcpy(&got, d_val, sizeof(int), cudaMemcpyDeviceToHost);
            CHECK(got == 777, "launch_pdl executed safely");
            std::printf("       pdl_device_supported=%d pdl_kernel_ready=%d\n",
                        int(wizza::runtime::pdl_device_supported(0)),
                        int(wizza::runtime::pdl_kernel_ready(reinterpret_cast<const void *>(k_pdl_tag))));
        }

        cudaGraphExecDestroy(exec);
        cudaFree(d_val);
        cudaStreamDestroy(st);
    }

    // 6. DirectFileReader (multi-thread IOCP/pread QD=16)
    {
        const std::string path =
#ifdef _WIN32
            "C:\\Temp\\wizza_wavea_direct_test.bin";
#else
            "/tmp/wizza_wavea_direct_test.bin";
#endif
        constexpr size_t kPages = 16;
        constexpr size_t kPage = 4096;
        std::vector<uint8_t> ref(kPages * kPage);
        for (size_t p = 0; p < kPages; ++p) {
            std::memset(ref.data() + p * kPage, int(0x10 + p), kPage);
        }
        std::FILE *wf = std::fopen(path.c_str(), "wb");
        CHECK(wf != nullptr, "DirectFileReader temp write open");
        if (wf) {
            std::fwrite(ref.data(), 1, ref.size(), wf);
            std::fclose(wf);
        }
        wizza::platform::DirectFileReader rdr;
        std::string err;
        CHECK(rdr.open(path, err, true, 4), "DirectFileReader open (direct/fallback)");
        uint8_t *buf = static_cast<uint8_t *>(wizza::platform::DirectFileReader::alloc_aligned(ref.size()));
        CHECK(buf != nullptr, "DirectFileReader alloc_aligned");
        if (buf && rdr.is_open()) {
            for (size_t p = 0; p < kPages; ++p) {
                rdr.submit(uint64_t(p * kPage), buf + p * kPage, uint32_t(kPage), uint64_t(p));
            }
            size_t seen = 0;
            wizza::platform::DirectCompletion comps[kPages];
            while (seen < kPages) {
                const size_t got = rdr.wait(comps + seen, kPages - seen, 5000);
                if (got == 0) break;
                seen += got;
            }
            bool io_ok = (seen == kPages);
            for (size_t i = 0; i < seen; ++i) io_ok &= (comps[i].ok && comps[i].bytes == kPage);
            io_ok &= (std::memcmp(buf, ref.data(), ref.size()) == 0);
            CHECK(io_ok, "DirectFileReader QD=16 exact parallel read");
            std::printf("       direct=%d threads=4 file_size=%llu\n",
                        int(rdr.is_direct()), (unsigned long long)rdr.file_size());
        }
        wizza::platform::DirectFileReader::free_aligned(buf);
        rdr.close();
        std::remove(path.c_str());
    }

    // 7. WAITPKG pause + PrefillCpuShare gate
    {
        volatile uint64_t line = 0;
        wizza::hw::wait_on_line(const_cast<const uint64_t *>(&line), 1, 10000);
        wizza::hw::wait_on_line(const_cast<const uint64_t *>(&line), 256, 10000);
        std::printf("       cpu_has_waitpkg=%d\n", int(wizza::hw::cpu_has_waitpkg()));
        CHECK(!wizza::core_v3::PrefillCpuShare::should_share(true, 12, 14108, 256, 8, 2700, 730),
              "PrefillCpuShare skips dense 14K prefill");
        CHECK(wizza::core_v3::PrefillCpuShare::should_share(true, 12, 512, 512, 10, 50.0, 20.0),
              "PrefillCpuShare enables sparse DMA-bound medium prefill");
    }

    std::printf("\n=== WAVE A TEST %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
