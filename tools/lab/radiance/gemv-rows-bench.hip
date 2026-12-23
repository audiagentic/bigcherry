// RUM51: compare production W4 row GEMV with its predecessor.
// Synthetic seeded operands, identical device allocations for all arms.
// Usage: gemv-rows-bench gfxNNNN
// Run under a GPU lease. No model, plugin or serving process is needed.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../../../engines/radiance/components/kernel-shared/w4/moe_w4_gemv_rows.h"

#define CK(expr) do {                                                        \
    const hipError_t err_ = (expr);                                          \
    if (err_ != hipSuccess) {                                                \
        std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__,          \
                     #expr, hipGetErrorString(err_));                        \
        std::exit(2);                                                        \
    }                                                                        \
} while (0)

namespace {

using namespace r3_moe_gpu;

constexpr uint32_t hidden = 2560;
constexpr uint32_t mid = 640;
constexpr uint32_t top_k = 10;
constexpr uint32_t experts = 256;
constexpr uint32_t capacity = 8;
constexpr uint32_t slots = capacity * top_k;
constexpr uint32_t seed = 11;

// Same warmup and batch length as the persistence measurement.
constexpr int warmup = 100;
constexpr int iterations = 400;
constexpr int samples = 5;

static_assert(experts % 2 == 0 && top_k <= experts);
static_assert(hidden % 128 == 0 && mid % 128 == 0);

// Frozen kernel body from 02a2d5c60, before RUM51. Keep the reference
// independent of production dispatch and its general case.
template <bool TOKEN>
__global__ __launch_bounds__(256) void previous(
    const uint8_t* aq, const float* as, const int32_t* sorted, const int32_t* off, uint32_t top_k,
    void* const* code0, void* const* scale0, void* const* code1, void* const* scale1,
    uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1, uint32_t a_stride, uint32_t out_stride, uint16_t* out,
    uint32_t part_pitch, uint32_t n_expert) {
#pragma clang fp contract(fast)
    /* Blocks are dispatched in linear order, x fastest. Taking the grid as (row, tile) with the row slowest puts every block of a routed
     * row ahead of every block of an unrouted one, so a pass recorded at a larger row capacity than the step's live rows runs its live work
     * first instead of behind one dead block per row slot for each earlier column tile. Same blocks, same arithmetic, a different map. */
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x, tiles = gridDim.y;
    const uint32_t r = lin / tiles, tile = lin - r * tiles;
    if (r >= (uint32_t)off[n_expert]) {
        /* A slot no route filled. With one output width this kernel writes the op's zero rows itself (finish_zero_fill
         * launches nothing then): a decode step pays no second dispatch for them. */
        const uint32_t n = tile * kRowsGemvTile + threadIdx.x;
        if (n0 == n1 && threadIdx.x < kRowsGemvTile && n < n0) out[(uint64_t)r * out_stride + n] = 0u;
        return;
    }
    extern __shared__ __align__(16) unsigned char gemv_lds[];
    __shared__ uint32_t sh_e;
    if (threadIdx.x == 0) {
        uint32_t lo = 0, hi = n_expert;
        while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid; }
        sh_e = lo;
    }
    __syncthreads();
    const uint32_t e = sh_e, cls = e & 1u, ix = e >> 1;
    const uint32_t N = cls ? n1 : n0, K = cls ? k1 : k0;
    const uint32_t n_base = tile * kRowsGemvTile;
    if (n_base >= N || (K & 63u)) return;
    uint16_t* a = reinterpret_cast<uint16_t*>(gemv_lds);
    float* asc = reinterpret_cast<float*>(gemv_lds + (uint64_t)K * sizeof(uint16_t));
    const uint32_t arow = TOKEN ? (uint32_t)sorted[r] / top_k : r;
    const uint8_t* ar = aq + (uint64_t)arow * a_stride;
    const float* asr = as + (uint64_t)arow * (a_stride / 128u);
    for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t h = (((uint32_t)ar[k] & 0x7Fu) << 7) | (((uint32_t)ar[k] & 0x80u) << 8);
        a[k] = __builtin_bit_cast(uint16_t, (_Float16)(__builtin_bit_cast(_Float16, (uint16_t)h) * (_Float16)256.0f));
    }
    for (uint32_t g = threadIdx.x; g < K / 128u; g += blockDim.x) asc[g] = asr[g];
    __syncthreads();

    const uint8_t* codes = static_cast<const uint8_t*>(cls ? code1[ix] : code0[ix]);
    const uint8_t* scales = static_cast<const uint8_t*>(cls ? scale1[ix] : scale0[ix]);
    if (!codes || !scales) return;
    const uint32_t lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, waves = blockDim.x / warpSize;
    const uint32_t k32 = K / 32u;                 /* sixteen-byte groups of 32 codes in a row */
    constexpr uint32_t U = 4;
    const uint4* a4 = reinterpret_cast<const uint4*>(a);   /* eight f16 activations a uint4 */
    for (uint32_t j = wave; j < kRowsGemvTile; j += waves) {
        const uint32_t n = n_base + j;
        if (n >= N) break;
        const uint4* crow = reinterpret_cast<const uint4*>(codes + (uint64_t)n * (K / 2u));
        const uint8_t* srow = scales + (uint64_t)n * (K / 64u);
        float acc = 0.0f;
        for (uint32_t d0 = lane; d0 < k32; d0 += U * warpSize) {
            uint4 v[U];
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t d = d0 + u * warpSize;
                v[u] = d < k32 ? crow[d] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t d = d0 + u * warpSize;
                if (d >= k32) break;
                const uint32_t ws[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                float part = 0.0f;
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {        /* dword q: elements 32d + 8q .. +7 */
                    const uint4 x = a4[4u * d + q];       /* activations e0..e7 as four half2 */
                    h2v w01, w23, w45, w67;
                    w4nl_to_h2x2(ws[q] & 0x0F0F0F0Fu, &w01, &w23);
                    w4nl_to_h2x2((ws[q] >> 4) & 0x0F0F0F0Fu, &w45, &w67);
                    part = __builtin_amdgcn_fdot2(w01, __builtin_bit_cast(h2v, x.x), part, false);
                    part = __builtin_amdgcn_fdot2(w23, __builtin_bit_cast(h2v, x.y), part, false);
                    part = __builtin_amdgcn_fdot2(w45, __builtin_bit_cast(h2v, x.z), part, false);
                    part = __builtin_amdgcn_fdot2(w67, __builtin_bit_cast(h2v, x.w), part, false);
                }
                acc += part * (w4_gemv_e4m3_fast(srow[(32u * d) / 64u]) * asc[(32u * d) / 128u]);
            }
        }
        for (uint32_t o = warpSize / 2; o; o >>= 1) acc += __shfl_down(acc, o);
        if (lane == 0) {
            uint32_t u = __float_as_uint(acc * 0x1p-13f);
            u += 0x7fffu + ((u >> 16) & 1u);
            const uint32_t col = TOKEN && part_pitch && n >= N / 2 ? n - N / 2 + part_pitch : n;
            out[(uint64_t)r * out_stride + col] = (uint16_t)(u >> 16);
        }
    }
}

struct DeviceMemory {
    std::vector<void*> owned;

    DeviceMemory() = default;
    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;

    template <typename T>
    T* alloc(size_t count) {
        void* p = nullptr;
        CK(hipMalloc(&p, count * sizeof(T)));
        owned.push_back(p);
        return static_cast<T*>(p);
    }

    template <typename T>
    T* upload(const std::vector<T>& src) {
        T* dst = alloc<T>(src.size());
        CK(hipMemcpy(dst, src.data(), src.size() * sizeof(T),
                     hipMemcpyHostToDevice));
        return dst;
    }

    ~DeviceMemory() {
        for (void* p : owned) CK(hipFree(p));
    }
};

struct Events {
    hipEvent_t begin{}, end{};

    Events() {
        CK(hipEventCreate(&begin));
        CK(hipEventCreate(&end));
    }

    ~Events() {
        CK(hipEventDestroy(begin));
        CK(hipEventDestroy(end));
    }

    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
};

uint64_t fnv1a(const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

// Each token selects distinct experts. Every live count uses a prefix
// of the same choices, shared by gate/up and down.
std::vector<uint32_t> make_choices() {
    std::mt19937 rng(seed);
    std::vector<uint32_t> pool(experts), choices(slots);
    for (uint32_t t = 0; t < capacity; ++t) {
        std::iota(pool.begin(), pool.end(), 0u);
        std::shuffle(pool.begin(), pool.end(), rng);
        std::copy_n(pool.begin(), top_k, choices.begin() + t * top_k);
    }
    return choices;
}

struct Routes {
    int32_t* sorted;
    int32_t* off;
};

Routes make_routes(DeviceMemory& mem, const std::vector<uint32_t>& choices,
                   uint32_t live) {
    std::vector<int32_t> sorted(slots, -1), off(experts + 1, 0);
    for (uint32_t f = 0; f < live; ++f) ++off[choices[f] + 1];
    std::partial_sum(off.begin(), off.end(), off.begin());
    auto next = off;
    for (uint32_t f = 0; f < live; ++f)
        sorted[next[choices[f]]++] = int32_t(f);
    return {mem.upload(sorted), mem.upload(off)};
}

// Each expert has independent stored codes and E4M3 scale bytes.
// Pointer tables contain the even experts followed by the odd experts.
void** make_table(DeviceMemory& mem, size_t bytes, bool scale,
                  std::mt19937& rng) {
    std::vector<uint8_t> host(bytes);
    std::vector<void*> table(experts);
    uint8_t* plane = mem.alloc<uint8_t>(size_t(experts) * bytes);

    for (uint32_t e = 0; e < experts; ++e) {
        for (auto& b : host) {
            if (scale)
                b = uint8_t(1u + rng() % 0x7eu);
            else
                b = uint8_t(rng());
        }
        uint8_t* dst = plane + size_t(e) * bytes;
        CK(hipMemcpy(dst, host.data(), bytes, hipMemcpyHostToDevice));
        table[(e & 1u) * (experts / 2) + (e >> 1)] = dst;
    }
    return mem.upload(table);
}

struct Result {
    std::vector<uint16_t> output;
    std::array<double, samples> us{};
    uint64_t live_hash = 0;
    uint64_t all_hash = 0;
    bool valid = false;
};

template <bool TOKEN>
bool run_projection(const std::vector<uint32_t>& choices) {
    constexpr uint32_t n = TOKEN ? 2 * mid : hidden;
    constexpr uint32_t k = TOKEN ? hidden : mid;
    constexpr uint32_t a_rows = TOKEN ? capacity : slots;
    constexpr uint32_t pitch = TOKEN ? n / 2 : 0;
    constexpr uint32_t tiles = (n + kRowsGemvTile - 1) / kRowsGemvTile;
    constexpr uint32_t lds =
        k * sizeof(uint16_t) + (k / 128) * sizeof(float);
    constexpr size_t elements = size_t(slots) * n;
    constexpr size_t bytes = elements * sizeof(uint16_t);

    constexpr auto production = select_rows_gemv<TOKEN>(n, n, k, k);
    static_assert(production == lane_moe_rows_w4_gemv<TOKEN, k>);
    struct Arm {
        const char* name;
        decltype(&previous<TOKEN>) kernel;
    };
    const Arm arms[] = {
        {"previous", previous<TOKEN>},
        {"production", production},
    };
    constexpr int arm_count = std::size(arms);

    const char* name = TOKEN ? "gate_up" : "down";
    const dim3 grid(slots, tiles);
    const dim3 block(kRowsGemvThreads);
    hipStream_t stream = nullptr;

    DeviceMemory mem;
    Events events;
    std::mt19937 rng(seed);

    void** codes = make_table(mem, size_t(n) * k / 2, false, rng);
    void** scales = make_table(mem, size_t(n) * k / 64, true, rng);
    void** codes_odd = codes + experts / 2;
    void** scales_odd = scales + experts / 2;

    std::vector<uint8_t> h_aq(size_t(a_rows) * k);
    std::vector<float> h_as(size_t(a_rows) * (k / 128));
    for (auto& b : h_aq) {
        b = uint8_t(rng());
        if ((b & 0x7fu) == 0x7fu) --b;
    }
    std::uniform_real_distribution<float> unit;
    for (auto& v : h_as) v = 1.0f - unit(rng);

    uint8_t* aq = mem.upload(h_aq);
    float* as = mem.upload(h_as);
    uint16_t* out = mem.alloc<uint16_t>(elements);

    std::printf("projection=%s TOKEN=%u N=%u K=%u tiles=%u "
                "blocks=%u threads=%u lds=%u\n",
                name, unsigned(TOKEN), n, k, tiles, slots * tiles,
                kRowsGemvThreads, lds);

    bool passed = true;
    for (uint32_t tokens : {1u, 4u, capacity}) {
        const uint32_t live = tokens * top_k;
        const size_t live_elements = size_t(live) * n;
        const size_t live_bytes = live_elements * sizeof(uint16_t);
        const Routes routes = make_routes(mem, choices, live);
        Result result[arm_count];

        auto launch = [&](int arm) {
            hipLaunchKernelGGL(
                arms[arm].kernel, grid, block, lds, stream,
                aq, as, routes.sorted, routes.off, top_k,
                codes, scales, codes_odd, scales_odd,
                n, n, k, k, k, n, out, pitch, experts);
        };

        // Independent poisoned output for each correctness launch.
        // No zero-fill pass is needed for equal class widths.
        for (int arm = 0; arm < arm_count; ++arm) {
            Result& r = result[arm];
            r.output.resize(elements);
            CK(hipMemsetAsync(out, 0xff, bytes, stream));
            launch(arm);
            CK(hipGetLastError());
            CK(hipStreamSynchronize(stream));
            CK(hipMemcpy(r.output.data(), out, bytes,
                         hipMemcpyDeviceToHost));

            r.live_hash = fnv1a(r.output.data(), live_bytes);
            r.all_hash = fnv1a(r.output.data(), bytes);

            const auto first_dead = r.output.begin() + live_elements;
            const bool written =
                std::find(r.output.begin(), first_dead,
                          uint16_t{0xffff}) == first_dead;
            const bool zero =
                std::all_of(first_dead, r.output.end(),
                            [](uint16_t x) { return x == 0; });
            r.valid = written && zero;
            if (!r.valid) {
                std::fprintf(stderr,
                             "%s tokens=%u arm=%s written=%d zero_tail=%d\n",
                             name, tokens, arms[arm].name, int(written), int(zero));
            }
        }

        // Warm all kernels, then rotate the first arm across batches.
        for (int i = 0; i < warmup; ++i)
            for (int arm = 0; arm < arm_count; ++arm) launch(arm);
        CK(hipGetLastError());
        CK(hipStreamSynchronize(stream));

        for (int rep = 0; rep < samples; ++rep) {
            for (int pos = 0; pos < arm_count; ++pos) {
                const int arm = (pos + rep) % arm_count;
                CK(hipEventRecord(events.begin, stream));
                for (int i = 0; i < iterations; ++i) launch(arm);
                CK(hipGetLastError());
                CK(hipEventRecord(events.end, stream));
                CK(hipEventSynchronize(events.end));
                float ms = 0.0f;
                CK(hipEventElapsedTime(&ms, events.begin, events.end));
                result[arm].us[rep] = double(ms) * 1000.0 / iterations;
            }
        }

        for (int arm = 0; arm < arm_count; ++arm) {
            Result& r = result[arm];
            std::sort(r.us.begin(), r.us.end());
            std::printf(
                "%-7s tokens=%u routes=%u/%u %-10s "
                "median_us=%.4f min_us=%.4f max_us=%.4f "
                "live=%016" PRIx64 " all=%016" PRIx64 "\n",
                name, tokens, live, slots,
                arms[arm].name,
                r.us[samples / 2], r.us.front(), r.us.back(),
                r.live_hash, r.all_hash);

            if (arm == 0) continue;
            const Result& baseline = result[0];
            const auto mismatch = std::mismatch(baseline.output.begin(),
                                                baseline.output.end(),
                                                r.output.begin());
            const bool same = mismatch.first == baseline.output.end();
            const bool equal = baseline.valid && r.valid && same &&
                               baseline.live_hash == r.live_hash &&
                               baseline.all_hash == r.all_hash;
            if (!same) {
                const size_t i = size_t(mismatch.first - baseline.output.begin());
                std::fprintf(stderr,
                             "%s tokens=%u first difference row=%zu col=%zu "
                             "previous=%04x %s=%04x\n",
                             name, tokens, i / n, i % n,
                             unsigned(*mismatch.first), arms[arm].name,
                             unsigned(*mismatch.second));
            }
            std::printf("%s/previous=%.6f %s\n", arms[arm].name,
                        r.us[samples / 2] / baseline.us[samples / 2],
                        equal ? "equal to previous" : "DIFFER");
            passed = passed && equal;
        }
        std::fflush(stdout);
    }
    return passed;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: gemv-rows-bench gfxNNNN\n");
        return 2;
    }

    const auto choices = make_choices();
    int count = 0;
    CK(hipGetDeviceCount(&count));
    bool found = false;
    bool passed = true;

    for (int dev = 0; dev < count; ++dev) {
        hipDeviceProp_t p{};
        CK(hipGetDeviceProperties(&p, dev));
        const std::string arch(p.gcnArchName);
        if (arch.substr(0, arch.find(':')) != argv[1]) continue;

        found = true;
        CK(hipSetDevice(dev));
        std::printf("device=%d arch=%s CUs=%d wave=%d "
                    "seed=%u experts=%u top_k=%u capacity=%u "
                    "warmup=%d samples=%d iterations=%d\n",
                    dev, p.gcnArchName, p.multiProcessorCount,
                    p.warpSize, seed, experts, top_k, capacity,
                    warmup, samples, iterations);

        const bool gu = run_projection<true>(choices);
        const bool dn = run_projection<false>(choices);
        passed = passed && gu && dn;
    }

    if (!found) {
        std::fprintf(stderr, "no visible device for %s\n", argv[1]);
        return 2;
    }
    return passed ? 0 : 1;
}
