// Qwen4 IQ8R expert GEMM diagnosis: what limits a decode-sized grouped GEMM to about 250 GB/s when the dense GEMMs reach 700-760?
//
// rad-kbench shows moe_gemm_q (gate+up, N=1024 K=2048, int8) at about 7.4-8.8 us for each unique expert (2.1 MB), linear in the number
// of experts; the stamps show the same in the engine. Hardware counters are not exposed on the lab host, so this isolates the memory
// side: kernels with the GEMM's exact load pattern and nothing else (a K loop of 16 passes, each pass a block's 64 rows x 128 bytes,
// one pass of loads in flight as the real kernel keeps, an LDS store, two barriers and a sink), and variants that change ONE thing:
//
//   depth   how many passes of loads are in flight per thread (the real kernel: 1)
//   layout  row-major rows 2048 B apart (the real weights) or the block's 64 rows contiguous (128 KB, pass after pass)
//   cols    64 columns a block (the real tile, 4 waves of 32) or 32 (2 waves; twice the blocks)
//
// and a streaming ceiling (the same bytes, contiguous, eight loads in flight a thread, no barriers).
// Each launch reads `nexp` experts drawn at random from a pool far larger than the caches, a different draw every launch, so every
// weight read is cold, as in a decode step. Time is the events' span over many launches; GB/s = bytes read / time.
//
// Build: hipcc -O3 --offload-arch=gfx1100 -DROW_BYTES=<bytes of a weight row> -DPASS_BYTES=<bytes of a row a K pass reads> expert-stream-bench.hip -o expert-stream-bench
// Run (one XTX under an agent-lease; seconds):  expert-stream-bench --rows <rows of one expert> [nexp list: 8 12 16 32]
// Bounded: every kernel is a finite loop; no waits on memory it does not own.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

// The weight's shape is given at build time (-DROW_BYTES=<bytes of a weight row> -DPASS_BYTES=<bytes of a row one K pass reads>) and the rows of one
// expert at run time (--rows N): int8 gate+up of Qwen4 is 2048-byte rows read 128 bytes a pass; a 4-bit expert row is half its K, read 64 bytes a pass.
#ifndef ROW_BYTES
#error "build with -DROW_BYTES=<bytes of a weight row> -DPASS_BYTES=<bytes of a row a pass reads>"
#endif
constexpr uint32_t kK = ROW_BYTES, kPass = PASS_BYTES, kPasses = kK / kPass, kLanes = kPass / 16;   // 16-byte loads a row in a pass
static_assert(kK % kPass == 0 && kPass % 16 == 0, "shape");
size_t g_rows = 0, g_expert_bytes = 0;                                                              // rows of one expert (--rows), bytes of one
constexpr uint32_t kPool = 256;                                                                     // experts in the pool, past every cache

// grid (expert, column tile); blockDim = COLS * 2 threads (64 cols -> 128 threads, 32 -> 64); each thread loads COLS / (threads / 8) 16-byte pieces a pass
template <uint32_t COLS, bool TILED>
__device__ __forceinline__ const uint4* pat_addr(const uint8_t* w, uint32_t pass, uint32_t j, uint32_t row0, uint32_t lane) {
    constexpr uint32_t T = COLS * 2;
    if (TILED) return reinterpret_cast<const uint4*>(w + (size_t)pass * COLS * kPass + (size_t)(j * (T / kLanes) + row0) * kPass + lane * 16);
    return reinterpret_cast<const uint4*>(w + (size_t)(j * (T / kLanes) + row0) * kK + (size_t)pass * kPass + lane * 16);
}
template <uint32_t COLS, uint32_t DEPTH, bool TILED>
__global__ void gemm_pattern(const uint8_t* const* experts, float* sink) {
    constexpr uint32_t T = COLS * 2, LD = COLS / (T / kLanes);   // loads a thread a pass
    static_assert(T % kLanes == 0 && COLS % (T / kLanes) == 0, "shape");
    __shared__ uint4 s[T * LD];
    const uint8_t* w = experts[blockIdx.x] + (size_t)blockIdx.y * COLS * kK;
    const uint32_t t = threadIdx.x, lane = t % kLanes, row0 = t / kLanes;
    uint4 ring[DEPTH * LD];
#pragma unroll
    for (uint32_t d = 0; d < DEPTH; ++d)
#pragma unroll
        for (uint32_t j = 0; j < LD; ++j) ring[d * LD + j] = *pat_addr<COLS, TILED>(w, d, j, row0, lane);
    uint32_t acc = 0;
#pragma unroll
    for (uint32_t p = 0; p < kPasses; ++p) {
        uint32_t x[LD * 4];
#pragma unroll
        for (uint32_t j = 0; j < LD; ++j) {
            const uint4 v = ring[(p % DEPTH) * LD + j];
            s[j * T + t] = v;
            (void)x;
        }
        if (p + DEPTH < kPasses) {
#pragma unroll
            for (uint32_t j = 0; j < LD; ++j) ring[(p % DEPTH) * LD + j] = *pat_addr<COLS, TILED>(w, p + DEPTH, j, row0, lane);
        }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0; j < LD; ++j) { const uint4 v = s[j * T + (t ^ 1)]; acc += v.x ^ v.y ^ v.z ^ v.w; }
        __syncthreads();
    }
    if (acc == 0x9e3779b9u) sink[0] = (float)acc;   // keep the loads alive
}

// the ceiling: the same bytes of the same experts, contiguous, eight 16-byte loads in flight a thread, no barriers
__global__ void stream_ceiling(const uint8_t* const* experts, float* sink) {
    const uint4* w = reinterpret_cast<const uint4*>(experts[blockIdx.x] + (size_t)blockIdx.y * 64 * kK);
    constexpr uint32_t per_block = 64 * kK / 16;   // vectors
    uint32_t acc = 0;
    for (uint32_t i = threadIdx.x; i < per_block; i += blockDim.x * 8) {
        uint4 v[8];
#pragma unroll
        for (uint32_t u = 0; u < 8; ++u) { const uint32_t k = i + u * blockDim.x; v[u] = k < per_block ? w[k] : make_uint4(0, 0, 0, 0); }
#pragma unroll
        for (uint32_t u = 0; u < 8; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0x9e3779b9u) sink[0] = (float)acc;
}

int main(int argc, char** argv) {
    std::vector<uint32_t> nexps;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--rows" && i + 1 < argc) g_rows = (size_t)std::atoll(argv[++i]);
        else nexps.push_back((uint32_t)std::atoi(argv[i]));
    }
    if (!g_rows || g_rows % 64) { std::fprintf(stderr, "give --rows N (rows of one expert, a multiple of 64)\n"); return 2; }
    g_expert_bytes = g_rows * kK;
    if (nexps.empty()) nexps = {8, 12, 16, 32};
    uint8_t* pool = nullptr; float* sink = nullptr;
    CK(hipMalloc(&pool, (size_t)kPool * g_expert_bytes)); CK(hipMalloc(&sink, 64));
    CK(hipMemset(pool, 0x5a, (size_t)kPool * g_expert_bytes));
    constexpr int kDraws = 64, kLaunches = 512;
    std::mt19937 rng(7);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    hipStream_t st; CK(hipStreamCreate(&st));
    std::printf("%-30s", "variant");
    for (uint32_t n : nexps) std::printf("  n=%-2u us   GB/s", n);
    std::printf("\n");
    auto run = [&](const char* name, auto launch, uint32_t colsPerBlockTiles) {
        std::printf("%-30s", name);
        for (uint32_t n : nexps) {
            std::vector<const uint8_t*> host((size_t)kDraws * n);
            for (int d = 0; d < kDraws; ++d) {
                std::vector<uint32_t> ids(kPool); for (uint32_t i = 0; i < kPool; ++i) ids[i] = i;
                std::shuffle(ids.begin(), ids.end(), rng);
                for (uint32_t i = 0; i < n; ++i) host[(size_t)d * n + i] = pool + (size_t)ids[i] * g_expert_bytes;
            }
            const uint8_t** dev = nullptr; CK(hipMalloc(&dev, host.size() * sizeof(void*)));
            CK(hipMemcpy(dev, host.data(), host.size() * sizeof(void*), hipMemcpyHostToDevice));
            for (int w = 0; w < 32; ++w) launch(dev + (size_t)(w % kDraws) * n, n, st);
            CK(hipStreamSynchronize(st)); CK(hipEventRecord(e0, st));
            for (int i = 0; i < kLaunches; ++i) launch(dev + (size_t)(i % kDraws) * n, n, st);
            CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
            float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
            const double us = 1000.0 * ms / kLaunches, gbs = (double)n * g_expert_bytes / (us * 1e3);
            std::printf("  %8.1f %7.1f", us, gbs);
            CK(hipFree(dev));
        }
        std::printf("\n");
        (void)colsPerBlockTiles;
    };
    auto L = [&](auto kern, uint32_t cols) {
        return [=](const uint8_t* const* e, uint32_t n, hipStream_t s) { hipLaunchKernelGGL(kern, dim3(n, (uint32_t)(g_rows / cols)), dim3(cols * 2), 0, s, e, sink); };
    };
    run("ceiling (contiguous, 8 in flight)", L(stream_ceiling, 64), 0);   // blockDim 128
    run("pattern cols64 depth1 rowmajor", L(gemm_pattern<64, 1, false>, 64), 0);
    run("pattern cols64 depth2 rowmajor", L(gemm_pattern<64, 2, false>, 64), 0);
    run("pattern cols64 depth4 rowmajor", L(gemm_pattern<64, 4, false>, 64), 0);
    run("pattern cols64 depth1 tiled", L(gemm_pattern<64, 1, true>, 64), 0);
    run("pattern cols64 depth2 tiled", L(gemm_pattern<64, 2, true>, 64), 0);
    run("pattern cols32 depth1 rowmajor", L(gemm_pattern<32, 1, false>, 32), 0);
    run("pattern cols32 depth2 rowmajor", L(gemm_pattern<32, 2, false>, 32), 0);
    CK(hipFree(pool));
    return 0;
}
