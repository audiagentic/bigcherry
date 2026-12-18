/* One-card, no-model bench: the device-side gap between a kernel's last wave ending and the next dependent kernel's first wave starting
 * (same stream, so the second launches behind the first with the barrier bit), measured with the clock the waves themselves read.
 *
 * Why: the helper's recorded pass shows ~15 us between a W4 GEMV and the next dependent dispatch on gfx1030 (6900 XT) and ~3.3 us on gfx1100.
 * This isolates whether that is the card's dispatch boundary after a heavy kernel (cache release/acquire, wave drain) rather than
 * the Radiance AQL path: plain HIP launches here. Kernels: `big` streams MB of device memory (and optionally writes WRITE_KB of output),
 * `probe` stamps its start. gap = min(probe start) - max(big end) in clock ticks converted at the device's wall-clock rate.
 *
 * Usage: dispatch-gap-bench [--mb 64] [--write-kb 0] [--blocks 0 (= 2 per CU)] [--n 2000] [--empty-first]
 * Build: hipcc -O2 --offload-arch=<arch> dispatch-gap-bench.hip -o dispatch-gap-bench
 */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(2); } } while (0)

__global__ void big(const uint4* src, uint4* dst, uint32_t words_per_block, uint32_t write_words, unsigned long long* end_max, uint32_t* sink) {
    const uint4* p = src + (size_t)blockIdx.x * words_per_block;
    uint32_t acc = 0;
    for (uint32_t i = threadIdx.x; i < words_per_block; i += blockDim.x) { uint4 v = p[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (write_words) for (uint32_t i = threadIdx.x; i < write_words; i += blockDim.x) dst[(size_t)blockIdx.x * write_words + i] = make_uint4(acc, i, 0, 0);
    __syncthreads();
    if (threadIdx.x == 0) { if (acc == 0x12345678u) sink[0] = acc; atomicMax(end_max, (unsigned long long)wall_clock64()); }
}
__global__ void empty_first(uint32_t* sink) { if (threadIdx.x == 0 && sink[1] == 0xdeadbeefu) sink[1] = 1; }
__global__ void probe(unsigned long long* start_min) { if (threadIdx.x == 0) atomicMin(start_min, (unsigned long long)wall_clock64()); }

int main(int argc, char** argv) {
    size_t mb = 64, write_kb = 0; int blocks = 0, n = 2000; bool empty_first_k = false;
    for (int i = 1; i < argc; ++i) {
        auto next = [&] { return argv[++i]; };
        if (!std::strcmp(argv[i], "--mb")) mb = std::atoi(next()); else if (!std::strcmp(argv[i], "--write-kb")) write_kb = std::atoi(next());
        else if (!std::strcmp(argv[i], "--blocks")) blocks = std::atoi(next()); else if (!std::strcmp(argv[i], "--n")) n = std::atoi(next());
        else if (!std::strcmp(argv[i], "--empty-first")) empty_first_k = true;
    }
    CK(hipSetDevice(0)); hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    if (!blocks) blocks = pr.multiProcessorCount * 2;
    int clk_khz = 0; CK(hipDeviceGetAttribute(&clk_khz, hipDeviceAttributeWallClockRate, 0));
    const size_t bytes = mb << 20; const uint32_t words = (uint32_t)(bytes / 16 / blocks), wwords = (uint32_t)((write_kb << 10) / 16 / blocks);
    uint4 *src, *dst; unsigned long long* st; uint32_t* sink;
    CK(hipMalloc(&src, bytes + 64)); CK(hipMemset(src, 1, bytes + 64)); CK(hipMalloc(&dst, (write_kb << 10) + 64)); CK(hipMalloc(&st, 16)); CK(hipMalloc(&sink, 16)); CK(hipMemset(sink, 0, 16));
    std::vector<double> kern_us, gap_us;
    for (int it = 0; it < n; ++it) {
        unsigned long long init[2] = {0ull, ~0ull}; CK(hipMemcpy(st, init, 16, hipMemcpyHostToDevice));
        if (empty_first_k) hipLaunchKernelGGL(empty_first, dim3(1), dim3(64), 0, 0, sink);
        hipLaunchKernelGGL(big, dim3(blocks), dim3(256), 0, 0, src, dst, words, wwords, st, sink);
        hipLaunchKernelGGL(probe, dim3(1), dim3(64), 0, 0, st + 1);
        CK(hipDeviceSynchronize());
        unsigned long long r[2]; CK(hipMemcpy(r, st, 16, hipMemcpyDeviceToHost));
        gap_us.push_back((double)((long long)r[1] - (long long)r[0]) * 1000.0 / clk_khz);
    }
    std::vector<double> g(gap_us.begin() + n / 10, gap_us.end()); std::sort(g.begin(), g.end());
    std::printf("device=%s mb=%zu write_kb=%zu blocks=%d empty_first=%d  gap (last wave of big -> first wave of probe) us: p50 %.2f p95 %.2f min %.2f max %.2f\n",
                pr.gcnArchName, mb, write_kb, blocks, (int)empty_first_k, g[g.size() / 2], g[g.size() * 95 / 100], g.front(), g.back());
    return 0;
}
