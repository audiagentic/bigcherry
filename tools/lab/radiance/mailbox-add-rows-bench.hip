/* Card bench for the mailbox merge kernel (mailbox_add_rows_kernel) and a variant that issues every host-plane read of a
 * thread before the accumulate loop starts.
 *
 * Why: the stamped Flash-Next decode step spends about 38 us a layer in mailbox_add_rows. The kernel is one block a token
 * (1 to 4 blocks at decode), 256 threads, hidden/256 columns a thread, and each column reads the helpers' rows with a
 * nontemporal load from the mapped host segment, a link round trip. If the compiler leaves those reads serial, the kernel is
 * bound by columns x link latency. The variant loads them up front; the sum order is unchanged, so the output bits cannot
 * change, and this bench proves it by comparing the outputs word for word before it times anything.
 *
 * It uses the engine's own mapping of the segment: shm_open + mmap(MAP_SHARED), r3::moe_shm::init, hipHostRegister with
 * Portable|Mapped, hipHostGetDevicePointer: the same calls as moe_remote_hook.cpp (map at line ~673, register at ~682,
 * device pointer at ~1239). The kernels are the ones of moe_mailbox_ops.hip itself (the file is included).
 *
 * Bounds: every wait the kernel can poll (combine chunk done words) is set before the launch, so no kernel spins; the whole
 * run checks a wall limit between launches and stops at it; each launch batch is synchronised before the next.
 *
 * Usage: r3_mailbox_add_rows_bench [--limit-s N] [--iters N] [--seeds N] [--hidden N --top-k N]
 * It needs a GPU (the host-mapped read latency is the point); the identity pass is seconds, the timing a few minutes. *
 * Build: hipcc -std=c++17 -O2 --offload-arch=<gfx> -I engines/radiance/components/moe-remote -I <radiance>/abi -I <radiance> mailbox-add-rows-bench.hip -o mailbox-add-rows-bench
 * Run:   mailbox-add-rows-bench --hidden N --top-k N [--limit-s S] [--iters N] [--seeds N]   (the model's decode shape; no default)
 */
#include "moe_mailbox_ops.hip"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "mailbox_inverse_kernel.hip"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

/* The plugin's init path (not used here) refers to the engine's hook; the bench launches kernels only. */
extern "C" uint64_t r3_moe_hook_for_owner(uint64_t, long long, int, int) { return 0; }
extern "C" int r3_moe_mailbox_device(uint64_t, int, int, R3MoeMailboxDevice**) { return -1; }

namespace {

constexpr uint32_t kMaxHelpersV = 4;
constexpr uint32_t kMaxColsV = 16;   /* hidden / blockDim <= 16: hidden up to 4096 */

/* mailbox_add_rows_kernel with every helper-plane read of the thread issued before the accumulate loop. Everything else,
 * and the order of the f32 sums, is the original's. */
__global__ void add_rows_prefetch_kernel(
    uint8_t* base, const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const int32_t* inv, const uint32_t* rmask, const uint16_t* down, const void* ew, uint32_t ew_f32,
    const uint16_t* shared, const uint16_t* shared_gate, uint32_t gate_sigmoid, uint16_t* out,
    uint32_t rows, uint32_t hidden, uint32_t top_k) {
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    Header* h = reinterpret_cast<Header*>(base);
    const uint32_t combined = published[h->slot_count];
    __shared__ int32_t local_index[kMaxTopK];
    __shared__ uint8_t remote_slot[kMaxTopK];
    extern __shared__ uint32_t from[];
    __shared__ uint32_t use_combined;
    const uint16_t* combined_row = reinterpret_cast<const uint16_t*>(base + h->result_offset[combine_index(rank, h->slot_count)]) +
                                   (uint64_t)token * hidden;
    if (threadIdx.x == 0) {
        bool live = false;
        for (uint32_t k = 0; k < helpers; ++k) live |= published[slot_of(k, rank, world)] != 0u;
        for (uint32_t k = 0; k < helpers; ++k) from[k] = 0;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            local_index[slot] = inv[flat];
            const uint32_t m = live ? rmask[flat] : 0u;
            remote_slot[slot] = (uint8_t)m;
            if (m) from[m - 1u] = 1;
        }
        bool any = false;
        for (uint32_t k = 0; k < helpers; ++k) any |= from[k] != 0u;
        const CombineChunkWait wait = combine_chunk_wait(combined != 0u, token, any);
        if (wait != CombineChunkWait::None) {
            const uint32_t c = token / kCombineChunkRows;
            uint32_t* mirror = const_cast<uint32_t*>(published) + h->slot_count + 1u + c;
            unsigned long long spins = 0;
            if (wait == CombineChunkWait::Poll) {
                while (load_sys_acq(&h->chunks[rank].done[c]) != combined) {
                    if (load_sys_acq(&h->helper_fault)) __builtin_trap();
                    __builtin_amdgcn_s_sleep(8);
                    if (++spins > 4000000000ULL) __builtin_trap();
                }
                __hip_atomic_store(mirror, combined, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                while (__hip_atomic_load(mirror, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != combined) {
                    __builtin_amdgcn_s_sleep(8);
                    if (++spins > 4000000000ULL) __builtin_trap();
                }
            }
        }
        use_combined = combined && any &&
                       __builtin_nontemporal_load(combined_row) != kCombineFallback;
    }
    __syncthreads();

    float gate = 0.0f;
    if (shared) {
        const float v = bf16_to_f32(shared_gate[token]);
        gate = gate_sigmoid ? 1.0f / (1.0f + __expf(-v)) : v;
    }

    /* The host-plane reads, all of this thread's columns at once. */
    uint16_t hv[kMaxHelpersV][kMaxColsV];
    uint16_t cv[kMaxColsV];
#pragma unroll
    for (uint32_t i = 0; i < kMaxColsV; ++i) {
        const uint32_t col = threadIdx.x + i * blockDim.x;
        cv[i] = 0;
        if (col < hidden && use_combined) cv[i] = __builtin_nontemporal_load(combined_row + col);
#pragma unroll
        for (uint32_t k = 0; k < kMaxHelpersV; ++k) {
            hv[k][i] = 0;
            if (col < hidden && !use_combined && k < helpers && from[k]) {
                const uint32_t slot = slot_of(k, rank, world);
                const uint16_t* result = reinterpret_cast<const uint16_t*>(base + h->result_offset[slot]) +
                                         (uint64_t)token * hidden;
                hv[k][i] = __builtin_nontemporal_load(result + col);
            }
        }
    }

#pragma unroll
    for (uint32_t i = 0; i < kMaxColsV; ++i) {
        const uint32_t col = threadIdx.x + i * blockDim.x;
        if (col >= hidden) break;
        float acc = 0.0f;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            const uint16_t* src = nullptr;
            if (remote_slot[slot]) {
            } else if (local_index[slot] >= 0) {
                src = down + (uint64_t)(uint32_t)local_index[slot] * hidden;
            }
            if (src) acc = fmaf(router_weight(ew, ew_f32, flat), bf16_to_f32(src[col]), acc);
        }
        if (use_combined) {
            acc += f16_to_f32(cv[i]);
        } else {
#pragma unroll
            for (uint32_t k = 0; k < kMaxHelpersV; ++k)
                if (k < helpers && from[k]) acc += bf16_to_f32(hv[k][i]);
        }
        const uint16_t gathered = f32_to_bf16_rn(acc);
        if (!shared) {
            out[(uint64_t)token * hidden + col] = gathered;
            continue;
        }
        const uint16_t part = f32_to_bf16_rn(bf16_to_f32(shared[(uint64_t)token * hidden + col]) * gate);
        out[(uint64_t)token * hidden + col] = f32_to_bf16_rn(bf16_to_f32(part) + bf16_to_f32(gathered));
    }
}

/* The merge kernel as it was before the column split (one block a token), frozen here as the identity reference. */
__global__ void add_rows_reference_kernel(
    uint8_t* base, const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const int32_t* inv, const uint32_t* rmask, const uint16_t* down, const void* ew, uint32_t ew_f32,
    const uint16_t* shared, const uint16_t* shared_gate, uint32_t gate_sigmoid, uint16_t* out,
    const uint16_t* mask_ref, uint32_t mask_only,
    uint32_t rows, uint32_t hidden, uint32_t top_k) {
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    Header* h = reinterpret_cast<Header*>(base);
    const uint32_t combined = published[h->slot_count];   /* R3_MOE_WORKER_COMBINE generation, 0 when not combined */
    __shared__ int32_t local_index[kMaxTopK];
    __shared__ uint8_t remote_slot[kMaxTopK];
    extern __shared__ uint32_t from[];
    __shared__ uint32_t use_combined;
    const uint16_t* combined_row = reinterpret_cast<const uint16_t*>(base + h->result_offset[combine_index(rank, h->slot_count)]) +
                                   (uint64_t)token * hidden;
    if (threadIdx.x == 0) {
        bool live = false;
        for (uint32_t k = 0; k < helpers; ++k) live |= published[slot_of(k, rank, world)] != 0u;
        for (uint32_t k = 0; k < helpers; ++k) from[k] = 0;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            local_index[slot] = inv[flat];
            const uint32_t m = live ? rmask[flat] : 0u;
            remote_slot[slot] = (uint8_t)m;
            if (m) from[m - 1u] = 1;
            if (mask_only && m && local_index[slot] >= 0) __builtin_trap();
        }
        /* R3_MOE_WORKER_COMBINE: the combined row is fp16; a row the combiner could not hold in fp16 range carries
         * kCombineFallback in its first element and is read from the helpers' own planes instead (worker_combine.h). */
        bool any = false;
        for (uint32_t k = 0; k < helpers && k < helpers; ++k) any |= from[k] != 0u;
        const CombineChunkWait wait = combine_chunk_wait(combined != 0u, token, any);
        if (wait != CombineChunkWait::None) {   /* RAD42: this token's chunk is combined (so every helper's rows of it are written too) */
            /* Only a chunk's first block polls the host word (over the engine's link, gently), whatever its own token's
             * routing, and mirrors it into device memory, where the chunk's routed blocks wait (combine_chunk_wait). A
             * chunk's first block has the lowest index of the chunk, so it is dispatched before any of them. */
            const uint32_t c = token / kCombineChunkRows;
            uint32_t* mirror = const_cast<uint32_t*>(published) + h->slot_count + 1u + c;
            unsigned long long spins = 0;
            if (wait == CombineChunkWait::Poll) {
                while (load_sys_acq(&h->chunks[rank].done[c]) != combined) {
                    if (load_sys_acq(&h->helper_fault)) __builtin_trap();
                    __builtin_amdgcn_s_sleep(8);
                    if (++spins > 4000000000ULL) __builtin_trap();
                }
                __hip_atomic_store(mirror, combined, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                while (__hip_atomic_load(mirror, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != combined) {
                    __builtin_amdgcn_s_sleep(8);
                    if (++spins > 4000000000ULL) __builtin_trap();
                }
            }
        }
        use_combined = combined && any &&
                       __builtin_nontemporal_load(combined_row) != kCombineFallback;
    }
    __syncthreads();

    float gate = 0.0f;
    if (shared) {
        const float v = bf16_to_f32(shared_gate[token]);
        gate = gate_sigmoid ? 1.0f / (1.0f + __expf(-v)) : v;   /* ungated: the plane holds the factor itself */
    }
    for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            const uint16_t* src = nullptr;
            if (remote_slot[slot]) {
                if (mask_only == 1u) src = mask_ref + (uint64_t)flat * hidden;
            } else if (local_index[slot] >= 0) {
                src = down + (uint64_t)(uint32_t)local_index[slot] * hidden;
            }
            /* fmaf as the engine's f32 gather does; a bf16 x bf16 product is exact in f32, so the bits do not change there */
            if (src) acc = fmaf(router_weight(ew, ew_f32, flat), bf16_to_f32(src[col]), acc);
        }
        /* Host-mapped and rewritten every request by the helpers: read past the caches. */
        if (use_combined) {
            acc += f16_to_f32(__builtin_nontemporal_load(combined_row + col));
        } else if (mask_only != 1u)
            for (uint32_t k = 0; k < helpers; ++k) {
                if (!from[k]) continue;
                const uint32_t slot = slot_of(k, rank, world);
                const uint16_t* result = reinterpret_cast<const uint16_t*>(
                    base + h->result_offset[slot]) + (uint64_t)token * hidden;
                acc += bf16_to_f32(__builtin_nontemporal_load(result + col));
            }
        const uint16_t gathered = f32_to_bf16_rn(acc);
        if (!shared) {
            out[(uint64_t)token * hidden + col] = gathered;
            continue;
        }
        const uint16_t part = f32_to_bf16_rn(
            bf16_to_f32(shared[(uint64_t)token * hidden + col]) * gate);
        out[(uint64_t)token * hidden + col] =
            f32_to_bf16_rn(bf16_to_f32(part) + bf16_to_f32(gathered));
    }
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

struct Case {
    uint32_t rows, helpers_live;   /* live helpers: 0 to 3 helpers hold routes of each token */
    bool combine;
    uint32_t seed;
};

struct Rig {
    uint32_t hidden, top_k, experts = 512, max_rows = 64, helpers = 3;
    void* map = nullptr;
    size_t bytes = 0;
    std::string name;
    uint8_t* dev = nullptr;
    uint32_t slot_count = 0;
    uint32_t* published = nullptr;
    int32_t* inv = nullptr;
    uint32_t* rmask = nullptr;
    uint16_t* down = nullptr;
    float* ew = nullptr;
    uint16_t *shared = nullptr, *gate = nullptr, *out = nullptr, *out2 = nullptr;

    void open() {
        const LayoutShape shape{hidden, top_k, experts, max_rows, 128u, 640u};
        const Topology topo{helpers, 1u};
        Layout l{};
        if (layout_for(shape, 48u, topo, &l) != Refusal::None) { std::fprintf(stderr, "layout refused\n"); std::exit(2); }
        bytes = (size_t)l.bytes;
        name = "/r3_add_rows_bench_" + std::to_string(::getpid());
        const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0 || ::ftruncate(fd, (off_t)bytes) != 0) { std::perror("shm"); std::exit(2); }
        map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) { std::perror("mmap"); std::exit(2); }
        if (init(map, bytes, shape, 48u, topo, 0x1234567ull) != Refusal::None) { std::fprintf(stderr, "init refused\n"); std::exit(2); }
        CK(hipHostRegister(map, bytes, hipHostRegisterPortable | hipHostRegisterMapped));
        void* d = nullptr;
        CK(hipHostGetDevicePointer(&d, map, 0));
        dev = static_cast<uint8_t*>(d);
        slot_count = static_cast<Header*>(map)->slot_count;
        const size_t rt = (size_t)max_rows * top_k, rh = (size_t)max_rows * hidden;
        CK(hipMalloc(&published, sizeof(uint32_t) * (slot_count + 1 + 64)));
        CK(hipMalloc(&inv, rt * sizeof(int32_t)));
        CK(hipMalloc(&rmask, rt * sizeof(uint32_t)));
        CK(hipMalloc(&down, rt * hidden * sizeof(uint16_t)));
        CK(hipMalloc(&ew, rt * sizeof(float)));
        CK(hipMalloc(&shared, rh * sizeof(uint16_t)));
        CK(hipMalloc(&gate, max_rows * sizeof(uint16_t)));
        CK(hipMalloc(&out, rh * sizeof(uint16_t)));
        CK(hipMalloc(&out2, rh * sizeof(uint16_t)));
    }
    void close() {
        if (map) { (void)hipHostUnregister(map); ::munmap(map, bytes); ::shm_unlink(name.c_str()); map = nullptr; }
    }

    static uint16_t bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

    /* One case's data: routes (each slot local or on one of the live helpers), planes, flags. */
    void fill(const Case& c) {
        std::mt19937 rng(c.seed);
        auto* h = static_cast<Header*>(map);
        const uint32_t n = c.rows * top_k;
        std::vector<int32_t> vinv(n, -1);
        std::vector<uint32_t> vmask(n, 0);
        std::vector<float> vew(n);
        std::vector<uint16_t> vdown((size_t)n * hidden), vshared((size_t)c.rows * hidden), vgate(c.rows);
        uint32_t next_local = 0;
        for (uint32_t t = 0; t < c.rows; ++t) {
            for (uint32_t s = 0; s < top_k; ++s) {
                const uint32_t f = t * top_k + s;
                vew[f] = 0.02f + (rng() % 1000) / 4000.0f;
                const bool remote = c.helpers_live && (rng() % 3 == 0);
                if (remote) vmask[f] = 1 + rng() % c.helpers_live;
                else vinv[f] = (int32_t)next_local++;
            }
            vgate[t] = bf16(((int)(rng() % 400) - 200) / 100.0f);
        }
        for (auto& x : vdown) x = bf16(((int)(rng() % 4000) - 2000) / 997.0f);
        for (auto& x : vshared) x = bf16(((int)(rng() % 4000) - 2000) / 1997.0f);
        CK(hipMemcpy(inv, vinv.data(), n * sizeof(int32_t), hipMemcpyHostToDevice));
        CK(hipMemcpy(rmask, vmask.data(), n * sizeof(uint32_t), hipMemcpyHostToDevice));
        CK(hipMemcpy(ew, vew.data(), n * sizeof(float), hipMemcpyHostToDevice));
        CK(hipMemcpy(down, vdown.data(), vdown.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(shared, vshared.data(), vshared.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(gate, vgate.data(), vgate.size() * 2, hipMemcpyHostToDevice));
        /* helper planes (bf16) and the combined plane (fp16) of the segment, written through the host mapping */
        for (uint32_t k = 0; k < helpers; ++k) {
            auto* plane = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(map) + h->result_offset[slot_of(k, 0u, 1u)]);
            for (size_t i = 0; i < (size_t)c.rows * hidden; ++i) plane[i] = bf16(((int)(rng() % 4000) - 2000) / 311.0f);
        }
        auto* comb = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(map) + h->result_offset[combine_index(0u, slot_count)]);
        for (size_t i = 0; i < (size_t)c.rows * hidden; ++i) {
            const float f = ((int)(rng() % 4000) - 2000) / 313.0f;
            _Float16 hf = (_Float16)f; uint16_t u; std::memcpy(&u, &hf, 2);
            comb[i] = u == kCombineFallback ? 0 : u;
        }
        /* published: every helper slot live when the case has live helpers; the combine generation (and the chunk done words
         * its waits poll) only when the case combines, so no launch can spin. */
        std::vector<uint32_t> pub(slot_count + 1 + 64, 0);
        if (c.helpers_live) for (uint32_t k = 0; k < helpers; ++k) pub[slot_of(k, 0u, 1u)] = 1;
        const uint32_t gen = c.combine ? 7u : 0u;
        pub[slot_count] = gen;
        CK(hipMemcpy(published, pub.data(), pub.size() * 4, hipMemcpyHostToDevice));
        if (gen) for (uint32_t ch = 0; ch < (c.rows + kCombineChunkRows - 1) / kCombineChunkRows; ++ch) h->chunks[0].done[ch] = gen;
    }
};

}  // namespace

int main(int argc, char** argv) {
    int limit_s = 300, iters = 400, seeds = 4;
    Rig r{0, 0};
    r.max_rows = 2048;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const int v = std::atoi(argv[i + 1]);
        if (a == "--limit-s") limit_s = v; else if (a == "--iters") iters = v; else if (a == "--seeds") seeds = v;
        else if (a == "--hidden") r.hidden = (uint32_t)v; else if (a == "--top-k") r.top_k = (uint32_t)v;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (!r.hidden || !r.top_k) { std::fprintf(stderr, "give --hidden N --top-k N (the model's decode shape)\n"); return 2; }
    if (r.hidden > 256u * kMaxColsV || r.hidden % 128u) { std::fprintf(stderr, "hidden %u unsupported\n", r.hidden); return 2; }
    const auto t0 = std::chrono::steady_clock::now();
    auto over = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > limit_s; };
    r.open();
    hipStream_t st; CK(hipStreamCreate(&st));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const size_t smem = sizeof(uint32_t) * r.helpers;

    auto base_launch = [&](uint32_t rows) {
        hipLaunchKernelGGL(add_rows_reference_kernel, dim3(rows), dim3(256), smem, st, r.dev, r.published, 0u, 1u, r.helpers,
                           r.inv, r.rmask, r.down, r.ew, 1u, r.shared, r.gate, 1u, r.out, (const uint16_t*)nullptr, 0u,
                           rows, r.hidden, r.top_k);
    };
    auto split_launch = [&](uint32_t rows, uint32_t chunks) {
        hipLaunchKernelGGL(mailbox_add_rows_kernel, dim3(rows, chunks), dim3(256), smem, st, r.dev, r.published, 0u, 1u, r.helpers,
                           r.inv, r.rmask, r.down, r.ew, 1u, r.shared, r.gate, 1u, r.out2, (const uint16_t*)nullptr, 0u,
                           rows, r.hidden, r.top_k);
    };
    auto pre_launch = [&](uint32_t rows) {
        hipLaunchKernelGGL(add_rows_prefetch_kernel, dim3(rows), dim3(256), smem, st, r.dev, r.published, 0u, 1u, r.helpers,
                           r.inv, r.rmask, r.down, r.ew, 1u, r.shared, r.gate, 1u, r.out2,
                           rows, r.hidden, r.top_k);
    };
    /* variants: 0 = host-read prefetch; otherwise the column split with that many chunks */
    const std::vector<uint32_t> variants = {0u, 1u, 2u, 5u, 10u, 100u};   /* 100: the rule (add_rows_chunks) at this card */
    int cus = 0; CK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0));
    auto launch_v = [&](uint32_t v, uint32_t rows) {
        if (v == 0) pre_launch(rows);
        else split_launch(rows, v == 100 ? add_rows_chunks(rows, r.hidden, 256u, (uint32_t)cus) : v);
    };

    /* 1. identity: outputs word for word against the original kernel, several seeds, rows 1/4/8/16, live helpers 0-3,
     * combine off/on, every variant. */
    unsigned checked = 0, bad = 0;
    for (uint32_t rows : {1u, 4u, 8u, 16u, 64u, 512u, 2048u})
        for (uint32_t live = 0; live <= 3; ++live)
            for (int combine = 0; combine < 2; ++combine)
                for (int s = 0; s < (rows >= 512u ? 1 : seeds); ++s) {
                    if (over()) { std::fprintf(stderr, "wall limit reached in the identity pass\n"); r.close(); return 3; }
                    const Case c{rows, live, combine != 0, (uint32_t)(1000 + s)};
                    r.fill(c);
                    CK(hipMemsetAsync(r.out, 0xAB, (size_t)rows * r.hidden * 2, st));
                    base_launch(rows);
                    CK(hipStreamSynchronize(st));
                    std::vector<uint16_t> a((size_t)rows * r.hidden), b(a.size());
                    CK(hipMemcpy(a.data(), r.out, a.size() * 2, hipMemcpyDeviceToHost));
                    for (uint32_t v : variants) {
                        CK(hipMemsetAsync(r.out2, 0xCD, (size_t)rows * r.hidden * 2, st));
                        launch_v(v, rows);
                        CK(hipStreamSynchronize(st));
                        CK(hipMemcpy(b.data(), r.out2, b.size() * 2, hipMemcpyDeviceToHost));
                        ++checked;
                        if (std::memcmp(a.data(), b.data(), a.size() * 2) != 0) {
                            ++bad;
                            std::printf("MISMATCH variant %u rows %u live %u combine %d seed %d\n", v, rows, live, combine, s);
                        }
                    }
                }
    std::printf("identity: %u cases, %u mismatches (variants 0=prefetch, 2/5/10 column chunks; rows 1/4/8/16 x live helpers 0-3 x combine off/on x %d seeds)\n",
                checked, bad, seeds);
    if (bad) { r.close(); return 1; }

    /* 2. timing: ABBA batches of `iters` back-to-back launches each, device time from events, per variant. */
    std::printf("%-5s %-5s %-7s %10s", "rows", "live", "combine", "base_us");
    for (uint32_t v : variants) std::printf(" %9s%-3u", v ? "split" : "prefetch", v);
    std::printf("\n");
    for (uint32_t rows : {1u, 4u, 8u})
        for (uint32_t live : {0u, 1u, 3u})
            for (int combine = 0; combine < 2; ++combine) {
                if (live == 0 && combine) continue;
                if (over()) { std::fprintf(stderr, "wall limit reached in the timing pass\n"); r.close(); return 3; }
                r.fill(Case{rows, live, combine != 0, 77u});
                auto time = [&](int v) {   /* v < 0: the original */
                    auto go = [&] { v < 0 ? base_launch(rows) : launch_v((uint32_t)v, rows); };
                    for (int w = 0; w < 20; ++w) go();
                    CK(hipStreamSynchronize(st));
                    CK(hipEventRecord(e0, st));
                    for (int it = 0; it < iters; ++it) go();
                    CK(hipEventRecord(e1, st));
                    CK(hipEventSynchronize(e1));
                    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
                    return 1000.0 * ms / iters;
                };
                std::printf("%-5u %-5u %-7s", rows, live, combine ? "on" : "off");
                std::vector<double> col;
                for (uint32_t v : variants) {
                    const double b1 = time(-1), v1 = time((int)v), v2 = time((int)v), b2 = time(-1);
                    if (col.empty()) { col.push_back((b1 + b2) / 2); std::printf(" %10.2f", col[0]); }
                    std::printf(" %11.2f", (v1 + v2) / 2);
                }
                std::printf("\n");
            }
    std::printf("wall %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.close();
    return 0;
}
