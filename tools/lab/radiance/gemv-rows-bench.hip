// RUM51: current W4 row GEMV against a flat, tile-fast grid.
// Synthetic seeded operands, identical device allocations for both arms.
// Usage: gemv-rows-bench gfxNNNN
// Run under a GPU lease. No model, plugin or serving process is needed.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../../../engines/radiance/components/moe-remote/moe_w4_gemv_rows.h"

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

bool check_map(uint32_t tiles, uint32_t rows) {
    const auto map = RowsGemvTiles::make(tiles);
    for (uint32_t i = 0; i < rows * tiles; ++i) {
        const uint32_t r = map.row(i);
        const uint32_t tile = i - r * tiles;
        if (r != i / tiles || tile != i % tiles) {
            std::fprintf(stderr,
                         "map error tiles=%u block=%u row=%u tile=%u\n",
                         tiles, i, r, tile);
            return false;
        }
    }
    return true;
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
    constexpr auto map = RowsGemvTiles::make(tiles);

    const char* name = TOKEN ? "gate_up" : "down";
    const dim3 current_grid(slots, tiles);
    const dim3 fast_grid(slots * tiles);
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
                "blocks=%u threads=%u lds=%u mul=%08x shift=%u\n",
                name, unsigned(TOKEN), n, k, tiles, slots * tiles,
                kRowsGemvThreads, lds, map.mul, map.shift);

    bool passed = true;
    for (uint32_t tokens : {1u, 4u, capacity}) {
        const uint32_t live = tokens * top_k;
        const size_t live_elements = size_t(live) * n;
        const size_t live_bytes = live_elements * sizeof(uint16_t);
        const Routes routes = make_routes(mem, choices, live);
        Result result[2];

        auto launch = [&](int arm) {
            if (arm == 0) {
                hipLaunchKernelGGL(
                    (lane_moe_rows_w4_gemv<TOKEN>),
                    current_grid, block, lds, stream,
                    aq, as, routes.sorted, routes.off, top_k,
                    codes, scales, codes_odd, scales_odd,
                    n, n, k, k, k, n, out, pitch, experts);
            } else {
                hipLaunchKernelGGL(
                    (lane_moe_rows_w4_gemv<TOKEN, true, RowsGemvTiles>),
                    fast_grid, block, lds, stream,
                    aq, as, routes.sorted, routes.off, top_k,
                    codes, scales, codes_odd, scales_odd,
                    n, n, k, k, k, n, out, pitch, experts, map);
            }
        };

        // Independent poisoned output for each correctness launch.
        // No zero-fill pass is needed for equal class widths.
        for (int arm = 0; arm < 2; ++arm) {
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
                             "%s tokens=%u arm=%d written=%d zero_tail=%d\n",
                             name, tokens, arm, int(written), int(zero));
            }
        }

        const bool equal =
            result[0].valid && result[1].valid &&
            result[0].live_hash == result[1].live_hash &&
            result[0].all_hash == result[1].all_hash &&
            result[0].output == result[1].output;

        if (!equal && result[0].output != result[1].output) {
            const auto mismatch =
                std::mismatch(result[0].output.begin(),
                              result[0].output.end(),
                              result[1].output.begin());
            const size_t i = size_t(mismatch.first - result[0].output.begin());
            std::fprintf(stderr,
                         "%s tokens=%u first difference row=%zu col=%zu "
                         "current=%04x tile_fast=%04x\n",
                         name, tokens, i / n, i % n,
                         unsigned(*mismatch.first), unsigned(*mismatch.second));
        }

        // Warm both kernels before measuring either one.
        for (int i = 0; i < warmup; ++i) {
            launch(0);
            launch(1);
        }
        CK(hipGetLastError());
        CK(hipStreamSynchronize(stream));

        // Alternate arm order across paired batches.
        for (int rep = 0; rep < samples; ++rep) {
            for (int pos = 0; pos < 2; ++pos) {
                const int arm = pos ^ (rep & 1);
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

        for (int arm = 0; arm < 2; ++arm) {
            Result& r = result[arm];
            std::sort(r.us.begin(), r.us.end());
            std::printf(
                "%-7s tokens=%u routes=%u/%u %-9s "
                "median_us=%.4f min_us=%.4f max_us=%.4f "
                "live=%016" PRIx64 " all=%016" PRIx64 "\n",
                name, tokens, live, slots,
                arm ? "tile_fast" : "current",
                r.us[samples / 2], r.us.front(), r.us.back(),
                r.live_hash, r.all_hash);
        }

        std::printf("tile_fast/current=%.6f\n",
                    result[1].us[samples / 2] /
                    result[0].us[samples / 2]);
        std::puts(equal ? "equal to current" : "DIFFER");
        std::fflush(stdout);
        passed = passed && equal;
    }
    return passed;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: gemv-rows-bench gfxNNNN\n");
        return 2;
    }

    // Check both measured maps and power-of-two divisors through the
    // largest measured tile count, including the one-tile case.
    constexpr uint32_t gu_tiles =
        (2 * mid + kRowsGemvTile - 1) / kRowsGemvTile;
    constexpr uint32_t dn_tiles =
        (hidden + kRowsGemvTile - 1) / kRowsGemvTile;
    for (uint32_t d = 1; d <= std::max(gu_tiles, dn_tiles); ++d)
        if (!check_map(d, slots)) return 1;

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
