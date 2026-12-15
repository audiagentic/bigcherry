// How many workgroups does it take to stream one weight? Small decode kernels (a mixing matrix of a couple of MB read by 4 to 16 workgroups)
// sit far under the card's streaming rate; this isolates the one variable that could explain it.
//
// One launch streams `--bytes` of contiguous weight (a different cold copy every launch, drawn from a pool far larger than the caches) with W workgroups
// of 256 threads, each workgroup a contiguous share, every thread keeping U 16-byte loads in flight (U = 4: a wave then holds 2 KB, the pattern
// of r4d_hc_bf16.hip's kDotU). Time is the events' span over many launches, GB/s = bytes / time; the launch floor of a trivial kernel is printed
// so a result near it is read as launch-bound. A real kernel's first part also reads h and norms; this is the weight stream alone.
//
// Build: hipcc -O3 --offload-arch=<gfx> wg-stream-bench.hip -o wg-stream-bench
// Run (one card, seconds):  wg-stream-bench --bytes <weight bytes> [W list ...]
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

template <uint32_t U>
__global__ void stream_wg(const uint8_t* const* copies, size_t share_vec, float* sink) {
    const uint4* w = reinterpret_cast<const uint4*>(copies[0]) + (size_t)blockIdx.x * share_vec;
    uint32_t acc = 0;
    for (size_t i = threadIdx.x; i < share_vec; i += (size_t)blockDim.x * U) {
        uint4 v[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) { const size_t k = i + (size_t)u * blockDim.x; v[u] = k < share_vec ? w[k] : make_uint4(0, 0, 0, 0); }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0x9e3779b9u) sink[0] = (float)acc;
}
__global__ void floor_kernel(float* sink) { if (threadIdx.x == 0 && blockIdx.x == 0xffffu) sink[0] = 1.0f; }

int main(int argc, char** argv) {
    size_t bytes = 0;
    std::vector<uint32_t> ws;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bytes" && i + 1 < argc) bytes = (size_t)std::atoll(argv[++i]);
        else ws.push_back((uint32_t)std::atoi(argv[i]));
    }
    if (!bytes) { std::fprintf(stderr, "give --bytes N (weight bytes)\n"); return 2; }
    if (ws.empty()) ws = {1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256};
    constexpr size_t kPoolBytes = (size_t)1 << 30;   // 1 GiB: many cold copies
    const size_t stride = (bytes + 4095) / 4096 * 4096;
    const size_t copies_n = kPoolBytes / stride;
    uint8_t* pool = nullptr; float* sink = nullptr;
    CK(hipMalloc(&pool, kPoolBytes)); CK(hipMalloc(&sink, 64)); CK(hipMemset(pool, 0x5a, kPoolBytes));
    constexpr int kLaunches = 600, kDraws = 64;
    std::mt19937 rng(11);
    std::vector<const uint8_t*> host(kDraws);
    for (int d = 0; d < kDraws; ++d) host[d] = pool + (size_t)(rng() % copies_n) * stride;
    const uint8_t** dev = nullptr; CK(hipMalloc(&dev, kDraws * sizeof(void*)));
    CK(hipMemcpy(dev, host.data(), kDraws * sizeof(void*), hipMemcpyHostToDevice));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    hipStream_t st; CK(hipStreamCreate(&st));
    auto time_us = [&](auto launch) {
        for (int i = 0; i < 40; ++i) launch(i);
        CK(hipStreamSynchronize(st)); CK(hipEventRecord(e0, st));
        for (int i = 0; i < kLaunches; ++i) launch(i);
        CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
        return 1000.0 * ms / kLaunches;
    };
    const double floor_us = time_us([&](int) { hipLaunchKernelGGL(floor_kernel, dim3(1), dim3(64), 0, st, sink); });
    std::printf("bytes %zu, launch floor %.2f us back to back\n%8s %10s %10s %10s\n", bytes, floor_us, "workgroups", "us", "GB/s", "net GB/s");
    for (uint32_t w : ws) {
        const size_t share_vec = (bytes / w + 15) / 16;
        if (share_vec * w * 16 > stride + 16 * w) { std::printf("%8u skipped (share rounds past the copy)\n", w); continue; }
        const double us = time_us([&](int i) {
            const uint8_t* const* c = reinterpret_cast<const uint8_t* const*>(dev + (i % kDraws));
            hipLaunchKernelGGL(stream_wg<4>, dim3(w), dim3(256), 0, st, c, share_vec, sink);
        });
        std::printf("%8u %10.2f %10.1f %10.1f\n", w, us, (double)bytes / (us * 1e3), us > floor_us ? (double)bytes / ((us - floor_us) * 1e3) : 0.0);
    }
    CK(hipFree(pool));
    return 0;
}
