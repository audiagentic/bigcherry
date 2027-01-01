// ENG37. A single-producer, single-consumer channel per participating rank.
// Each rank publishes selected top-16 slots before local expert dispatch.
// The expert-only device returns BF16 rows into the normal gather's unused tail.
#define HY_CHECK
#include "helper_w4.hip"
#include "fourth_order.h"
#include "fourth_weights.h"
#include "../../../engines/radiance/components/kernel-shared/mailbox/moe_remote_shm.h"
#include "../../../engines/radiance/components/moe-remote/moe_lane_common.h"
#include "../../../engines/radiance/components/moe-remote/native_prequeue_contract.h"
#include "gen_common.h"
#include "rad_abi_layout.h"
#include "rad_format.h"
#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace fourth {
using r3_moe_gpu::lane_load_sys_acq;
using r3_moe_gpu::lane_store_sys_rel;
struct alignas(64) Input {
    int weight, slot, span;
    float score;
    unsigned q[hidden / 4];
    float s[12];
};
static_assert(sizeof(Input) == 1600);
static_assert(active(0, 8, 96) == 8 && active(96, 8, 96) == 9 && active(8800, 8, 96) == copies);
// All three counters use only the producer clock. Report completed
// requests on the next publication, never with an added host copy.
struct Wait {
    unsigned long long local, ticks, ready;
};
void report_primary(const Wait &w, int khz, unsigned long long calls, int owner) {
    if (!khz || !calls)
        return;
    std::fprintf(stderr, "HY01 fourth primary calls=%llu ready=%llu local_us=%.3f wait_us=%.3f owner=%d\n",
                 calls, w.ready, 1000. * w.local / khz / calls, 1000. * w.ticks / khz / calls, owner);
}
// Each stream has a separate cache line for its completion. Only the
// primary resets a lane. At most one layer owns the channel at a time.
struct alignas(64) Lane {
    unsigned state; // 0 idle, 1 request, 2 complete
    int width, held, routes, total, early, returned;
    unsigned long long ticks;
    Wait prior;
};
struct alignas(64) Channel {
    Lane lane[2];
    alignas(64) int count, held, width, layer, first;
    Wait prior;
    Input in[max_routes];
    alignas(64) uint16_t out[max_routes][hidden];
};
struct Device {
    bool i8, sum;
    int owner, first_expert, end_expert, capacity, returned, head[max_routes];
    int split_at, first;
    unsigned long long issued;
    Wait wait;
    int order[layers + 1][local], count, slots[max_routes], floor, step;
};
template <int Capacity> struct Scratch {
    // Only the device front and finish change this cursor. A large
    // request can span several bounded tiles but publishes just once.
    int cursor, rows;
    unsigned long long started;
    bool early;
    Input in[Capacity];
    uint16_t gu[Capacity][2 * hidden];
    unsigned q[Capacity][hidden / 4];
    float s[Capacity][12];
    uint16_t out[Capacity][hidden];
};
using Work = Scratch<max_routes>;
__global__ void send(Device *d, Channel *h, int *ids, const unsigned *q, const float *scales, const int *held,
                     const float *scores, int rows, int layer) {
    const int t = threadIdx.x;
    __shared__ int n;
    if (!t) {
        const int width = min(d->capacity, active(*held, d->floor, d->step));
        n = 0;
        for (int i = 0; i < rows * top; ++i) {
            int id = ids[i];
            if (id < d->first_expert || id >= d->end_expert)
                continue;
            int index = d->order[layer][id - d->first_expert];
            if (!eligible(index, width))
                continue;
            ids[i] = -1;
            d->slots[n] = i;
            h->in[n].weight = (layer - 1) * d->capacity + index;
            h->in[n].slot = i;
            ++n;
        }
        d->count = n;
        if (n) {
            h->count = n;
            h->first = d->first = partition(n, d->split_at);
            d->returned = 0;
            for (int j = 0; j < n; ++j) {
                int slot = d->slots[j];
                if (!d->sum || starts_group(j, d->first, slot, j ? d->slots[j - 1] : 0))
                    d->head[d->returned++] = j;
                h->in[j].score = scores[slot];
            }
            for (int j = 0; j < d->returned; ++j) {
                int begin = d->head[j], end = j + 1 < d->returned ? d->head[j + 1] : n;
                h->in[begin].span = end - begin;
            }
            h->prior = d->wait;
            h->held = *held;
            h->width = width;
            h->layer = layer;
        }
    }
    __syncthreads();
    if (!n)
        return;
    for (int r = 0; r < n; ++r) {
        int row = d->slots[r] / top;
        for (int i = t; i < hidden / 4; i += blockDim.x) {
            unsigned a = q[row * (hidden / 4) + i];
            h->in[r].q[i] =
                d->i8 ? gen_q8_pack4_i8(e4(a), e4(a >> 8), e4(a >> 16), e4(a >> 24), 127.f / 448.f) : a;
        }
        if (t < 12)
            h->in[r].s[t] = scales[row * 12 + t] * (d->i8 ? 448.f / 127.f : 1.f);
    }
    __threadfence_system();
    __syncthreads();
    if (!t) {
        d->issued = wall_clock64();
        if (n > d->first)
            lane_store_sys_rel(&h->lane[1].state, 1u);
        lane_store_sys_rel(&h->lane[0].state, 1u);
    }
}
__global__ void join(Device *d, Channel *h, uint16_t *y, int *map, float *scores, int rows, bool inverse) {
    int t = threadIdx.x, n = d->count;
    if (!n)
        return;
    if (!t) {
        auto begin = wall_clock64();
        unsigned spins = 0;
        for (int i = 0; i < (n > d->first ? 2 : 1); ++i)
            while (lane_load_sys_acq(&h->lane[i].state) != 2u) {
                if (++spins == 20000000u)
                    __builtin_trap();
                __builtin_amdgcn_s_sleep(1);
            }
        d->wait.ticks += wall_clock64() - begin;
        d->wait.local += begin - d->issued;
        d->wait.ready += spins == 0;
    }
    __syncthreads();
    int returned = d->returned;
    for (int i = t; i < returned; i += blockDim.x) {
        int j = d->head[i], target = rows * top - returned + i, slot = d->slots[j];
        if ((i + 1 < returned ? d->head[i + 1] : n) - j > 1)
            scores[slot] = 1.f;
        if (inverse)
            map[slot] = target;
        else
            map[target] = slot;
    }
    for (int i = t; i < returned * (hidden / 8); i += blockDim.x) {
        int j = d->head[i / (hidden / 8)];
        reinterpret_cast<uint4 *>(y + (rows * top - returned) * hidden)[i] =
            reinterpret_cast<const uint4 *>(h->out[j])[i % (hidden / 8)];
    }
    __syncthreads();
    if (!t)
        for (int i = 0; i < (n > d->first ? 2 : 1); ++i)
            lane_store_sys_rel(&h->lane[i].state, 0u);
}

// One wave per sixteen outputs. The upload packs the adjacent gate/up
// and down planes into signed I4 fragment order.
// Unpack eight signed nibbles into two signed byte vectors using the
// same fragment address and per-128 scales as hy_dot.
__device__ float i8_dot(const unsigned *x, const float *scale, const uint4 *code, const uint16_t *scales,
                        unsigned lane) {
    float sum = 0;
    for (unsigned g = 0; g < 12; ++g) {
        int partial = 0;
#pragma unroll
        for (unsigned b = 0; b < 2; ++b) {
            const uint4 p = code[(2 * g + b) * 32];
            unsigned ws[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned i = g * 32 + b * 16 + j * 4 + (lane / 16) * 2;
                const unsigned u = ws[j];
                const unsigned v = ws[j] >> 4;
                // Replicate each nibble sign bit across bits 3 through 7.
                const unsigned a = (u & 0x07070707u) | ((u & 0x08080808u) * 31u);
                const unsigned c = (v & 0x07070707u) | ((v & 0x08080808u) * 31u);
#if defined(__gfx1030__)
                partial = __builtin_amdgcn_sdot4(x[i], a, partial, false);
                partial = __builtin_amdgcn_sdot4(x[i + 1], c, partial, false);
#else
                partial = __builtin_amdgcn_sudot4(true, x[i], true, a, partial, false);
                partial = __builtin_amdgcn_sudot4(true, x[i + 1], true, c, partial, false);
#endif
            }
        }
        sum += partial * scale[g] * __uint_as_float(unsigned(scales[g]) << 16);
    }
    return sum + __shfl_xor(sum, 16, 32);
}
template <bool Down, bool I8, bool Queued = false, int Offset = 0, int Capacity = max_routes>
__global__ void project(const unsigned char *weights, Scratch<Capacity> *w) {
    constexpr int N = Down ? hidden : 2 * hidden;
    unsigned r = blockIdx.y + Offset, t = threadIdx.x, tile = blockIdx.x * 4 + t / 32, lane = t % 32;
    if (Queued && r >= unsigned(w->rows))
        return;
    unsigned col = tile * 16 + lane % 16;
    const auto *base = weights + size_t(w->in[r].weight) * expert_bytes + (Down ? gate_bytes : 0);
    const auto *code = reinterpret_cast<const uint4 *>(base) + tile * 24 * 32 + lane;
    const auto *scales = reinterpret_cast<const uint16_t *>(base + N * hidden / 2) + col * 12;
    const auto *x = Down ? w->q[r] : w->in[r].q;
    const auto *s = Down ? w->s[r] : w->in[r].s;
    float v = I8 ? i8_dot(x, s, code, scales, lane) : hy_dot(x, s, code, scales, 0, lane);
    if (lane < 16)
        (Down ? w->out[r] : w->gu[r])[col] = f32_to_bf16(v);
}
template <bool I8, bool Queued = false, int Offset = 0, int Capacity = max_routes> __global__ void gate(Scratch<Capacity> *w) {
    int r = blockIdx.x + Offset, group = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (Queued && r >= w->rows)
        return;
    int c = group * 128 + lane * 4;
    float x[4], mx = 0;
    for (int j = 0; j < 4; ++j) {
        float g = fminf(10.f, bf16_to_f32(w->gu[r][c + j]));
        float u = fminf(10.f, fmaxf(-10.f, bf16_to_f32(w->gu[r][hidden + c + j])));
        x[j] = bf16_to_f32(f32_to_bf16((g / (1.f + expf(-g))) * u));
        mx = fmaxf(mx, fabsf(x[j]));
    }
    for (int i = 16; i; i /= 2)
        mx = fmaxf(mx, __shfl_xor(mx, i, 32));
    float scale = mx > 0 ? mx * (I8 ? 1.f / 127.f : 1.f / 448.f) : 1.f;
    if (!lane)
        w->s[r][group] = scale;
    w->q[r][c / 4] = gen_q8_pack4<I8>(x[0], x[1], x[2], x[3], 1.f / scale);
}

[[noreturn]] void fail(const char *what) {
    std::fprintf(stderr, "HY01 fourth failed: %s\n", what);
    std::abort(); // A route may already have left the primary gather.
}
void check(hipError_t e) {
    if (e != hipSuccess)
        fail(hipGetErrorString(e));
}
template <class T> T *alloc(size_t n = 1) {
    T *p = nullptr;
    check(hipMalloc(&p, n * sizeof(T)));
    return p;
}

void upload(unsigned char *dst, Device &d) {
    std::ifstream model(std::getenv("HY41_FOURTH_MODEL"), std::ios::binary);
    Order order;
    if (!order.load(std::getenv("HY41_FOURTH_HEAT"), d.owner))
        fail("heat order");
    std::vector<unsigned char> h(12582912);
    unsigned char digest[32];
    char hex[65];
    if (!model.read((char *)h.data(), h.size()) || !SHA256(h.data(), h.size(), digest))
        fail("header");
    for (int i = 0; i < 32; ++i)
        std::sprintf(hex + i * 2, "%02x", digest[i]);
    if (std::strcmp(hex, "a038c784edef35b85c38dd998b048c8012508e7b6d003632b39156d7aa1f7d0e"))
        fail("requires HY01 RAM conversion");
    const auto &hdr = *(const RadFileHeader *)h.data();
    const auto *dir = (const RadFileEntry *)(h.data() + hdr.dir_off);
    const int offset = base(d.owner), size = base(d.owner + 1) - offset;
    uint64_t first[layers + 1][local] = {};
    for (size_t i = 0; i < hdr.dir_count; i++) {
        auto &e = dir[i];
        if (e.layer < 1 || e.layer > layers || unsigned(e.expert - offset) >= unsigned(size))
            continue;
        if (e.enc != 5 || e.n_planes != 2 || e.shape[1] != hidden)
            fail("expert encoding");
        auto &pos = first[e.layer][e.expert - offset];
        if (e.slot == 0 && !pos && e.bytes == gate_bytes)
            pos = e.offset;
        else if (e.slot != 1 || !pos || e.offset != pos + gate_bytes || e.bytes != expert_bytes - gate_bytes)
            fail("gate/down layout");
    }
    std::vector<unsigned char> buf(8 * expert_bytes);
    for (int l = 1; l <= layers; ++l) {
        std::vector<int> ids(size);
        for (int i = 0; i < size; ++i) {
            d.order[l][i] = order.index[l][i];
            ids[d.order[l][i]] = i;
        }
        // Pack eight whole experts in priority order for one upload.
        for (int i = 0; i < d.capacity; i += 8) {
            const int count = std::min(8, d.capacity - i);
            for (int j = 0; j < count; ++j) {
                const auto pos = first[l][ids[i + j]];
                if (!pos || !model.seekg(pos).read((char *)buf.data() + j * expert_bytes, expert_bytes))
                    fail("short expert read");
                pack_expert(buf.data() + j * expert_bytes);
            }
            check(hipMemcpy(dst + size_t((l - 1) * d.capacity + i) * expert_bytes, buf.data(),
                            size_t(count) * expert_bytes, hipMemcpyHostToDevice));
        }
    }
}
#include "fourth_queue.h"

#include "fourth_prefill.h"
struct Executor {
    Prefill prompt;
    Queue queues[2];
    int queued = 0, primary_khz = 0;
    void arm(int lanes, int weight_count, bool paired) {
        if (!i8 || (lanes != 1 && lanes != 2) || (paired && lanes != 1))
            fail("queue geometry");
        queued = lanes;
        for (int i = 0; i < lanes; ++i)
            queues[i].start(i, aux, primary_khz, stop, weights, h, weight_count, primary, paired);
        std::fprintf(stderr, "HY01 fourth queued lanes=%d tile=%d paired=%d\n", lanes, tile_size,
                     int(paired));
    }
    Device *d = nullptr;
    Channel *h = nullptr;
    Work *w = nullptr;
    unsigned char *weights = nullptr;
    hipStream_t stream{};
    std::thread thread;
    std::atomic<bool> stop{false};
    int primary = -1, aux = -1;
    unsigned long long calls = 0, routes = 0, service_ns = 0;
    bool i8 = false;
    template <bool I8> void compute(int n) {
        project<false, I8><<<dim3(48, n), 128, 0, stream>>>(weights, w);
        gate<I8><<<n, 384, 0, stream>>>(w);
        project<true, I8><<<dim3(24, n), 128, 0, stream>>>(weights, w);
    }
    // A graph per common route count. Each replay keeps both coherent
    // buffers alive through the final copy. Larger batches stay uncaptured.
    static constexpr int cached = 8;
    hipGraphExec_t sequence[cached + 1]{};
    void enqueue(int n) {
        check(hipMemcpyAsync(w->in, h->in, sizeof(Input) * n, hipMemcpyHostToDevice, stream));
        if (i8)
            compute<true>(n);
        else
            compute<false>(n);
        check(hipGetLastError());
        check(hipMemcpyAsync(h->out, w->out, sizeof(w->out[0]) * n, hipMemcpyDeviceToHost, stream));
    }
    void capture(bool benchmark = false) {
        for (int n = 1; n <= cached; ++n) {
            // With the pinned runtime, only batches of 4 and 5 routes
            // beat immediate dispatch including both copies.
            if (!benchmark && n != 4 && n != 5)
                continue;
            hipGraph_t graph = nullptr;
            check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            enqueue(n);
            check(hipStreamEndCapture(stream, &graph));
            check(hipGraphInstantiate(&sequence[n], graph, nullptr, nullptr, 0));
            check(hipGraphDestroy(graph));
        }
    }
    void serve() {
        check(hipSetDevice(aux));
        int prev = -1;
        auto idle = std::chrono::steady_clock::now();
        unsigned spins = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            if (__atomic_load_n(&h->lane[0].state, __ATOMIC_ACQUIRE) != 1) {
                // Stay responsive between layers but yield during long prefills.
                if ((++spins & 1023u) == 0 &&
                    std::chrono::steady_clock::now() - idle > std::chrono::milliseconds(40))
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                else
                    __builtin_ia32_pause();
                continue;
            }
            auto begin = std::chrono::steady_clock::now();
            int n = h->count;
            if (n < 1 || n > max_routes)
                fail("route count");
            if ((n == 4 || n == 5) && sequence[n])
                check(hipGraphLaunch(sequence[n], stream));
            else
                enqueue(n);
            check(hipStreamSynchronize(stream));
            service_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin)
                    .count();
            idle = std::chrono::steady_clock::now();
            ++calls;
            routes += n;
            if (prev != h->width || calls % 2048 == 0) {
                std::fprintf(stderr,
                             "HY01 fourth active=%d held_mib=%d calls=%llu routes=%llu service_ns=%llu\n",
                             h->width, h->held, calls, routes, service_ns);
                prev = h->width;
            }
            if (calls % 512 == 0)
                report_primary(h->prior, primary_khz, calls - 1, primary);
            __atomic_store_n(&h->lane[0].state, 2u, __ATOMIC_RELEASE);
        }
    }
    void start(int owner, bool spread) {
        int old = -1, count = 0;
        check(hipGetDevice(&old));
        check(hipGetDeviceCount(&count));
        // Front-admitted tensor ranks come first. The launcher appends
        // one expert-only device from the role map, irrespective of ISA.
        if (count != owners + 1 || unsigned(owner) >= owners)
            fail("expected the tensor group and one expert-only device");
        aux = owners;
        primary = owner;
        check(hipSetDevice(aux));
        hipFuncAttributes attr{};
        check(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(project<false, true>)));
        check(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(project<true, true>)));
        Device init{};
        if (!hy41_split::current().valid()) fail("invalid expert partition");
        init.owner = owner;
        init.first_expert = base(owner);
        init.end_expert = base(owner + 1);
        init.capacity = spread ? copies / owners : copies;
        init.sum = std::getenv("HY41_FOURTH_SUM") != nullptr;
        check(hipDeviceGetAttribute(&primary_khz, hipDeviceAttributeWallClockRate, primary));
        const char *queues_env = std::getenv("HY41_FOURTH_QUEUES");
        int lanes = queues_env ? std::atoi(queues_env) : 0;
        if (lanes < 0 || lanes > 2 || (lanes && std::getenv("HY41_FOURTH_GRAPH")))
            fail("queue policy");
        init.split_at = lanes == 2 ? 4 : 0;
        init.i8 = i8 = std::getenv("HY41_FOURTH_I8") != nullptr;
        std::fprintf(stderr, "HY01 fourth INT8=%d\n", int(i8));
        init.floor = std::atoi(std::getenv("HY41_FOURTH_FLOOR"));
        init.step = std::atoi(std::getenv("HY41_FOURTH_STEP"));
        if (std::getenv("HY41_XTX_BANK")) {
            if (!spread || !lanes || bank_width(owner) < 0)
                fail("invalid XTX bank or missing queues");
            // Rank zero lends its KV. Cover the other ranks at every pressure.
            if (owner)
                init.floor = init.capacity = bank_width(owner);
            else
                init.capacity = bank_width(owner);
        }
        if (init.floor < 0 || init.floor > init.capacity || init.step < 1 || (spread && !lanes) ||
            (init.sum && !spread))
            fail("pressure policy");
        std::fprintf(stderr, "HY01 fourth starting device=%d floor=%d step=%d\n", aux, init.floor, init.step);
        weights = alloc<unsigned char>(size_t(init.capacity) * layers * expert_bytes);
        // A queued owner has its own graph stream and scratch. Avoid
        // reserving an unused hardware queue for the immediate path.
        if (!lanes) {
            w = alloc<Work>();
            check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        }
        upload(weights, init);
        check(hipSetDevice(primary));
        check(hipHostMalloc(&h, sizeof(Channel),
                            hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
        std::memset(h, 0, sizeof(*h));
        d = alloc<Device>();
        check(hipMemcpy(d, &init, sizeof(init), hipMemcpyHostToDevice));
        if (std::getenv("HY41_FOURTH_GRAPH")) {
            check(hipSetDevice(aux));
            capture();
            std::fprintf(stderr, "HY01 fourth captured routes=4,5\n");
        }
        if constexpr (row_limit > batch) {
            if (!i8 || !lanes || !spread) fail("prompt needs queued INT8 and spread");
            prompt.start(primary, aux, weights, stop);
        }
        if (lanes)
            arm(lanes, init.capacity * layers, std::getenv("HY41_FOURTH_PAIR") != nullptr);
        else
            thread = std::thread(&Executor::serve, this);
        check(hipSetDevice(old));
        std::fprintf(stderr, "HY01 fourth ready weights=%d owner=%d sum=%d\n", init.capacity * layers, owner,
                     int(init.sum));
    }
    ~Executor() {
        if (!thread.joinable() && !queued)
            return;
        stop.store(true);
        prompt.close();
        if (thread.joinable())
            thread.join();
        for (int i = 0; i < queued; ++i)
            queues[i].drain();
        if (queued) {
            for (int lane = 0; lane < queued; ++lane) {
                const auto &q = queues[lane];
                std::fprintf(
                    stderr,
                    "HY01 queue final lane=%d calls=%llu routes=%llu early=%llu split=%llu tiles=%llu\n",
                    lane, q.calls, q.routes, q.early, q.splits, q.tiles);
            }
        } else {
            std::fprintf(stderr, "HY01 fourth final calls=%llu routes=%llu service_ns=%llu\n", calls, routes,
                         service_ns);
        }
        check(hipSetDevice(aux));
        for (auto graph : sequence)
            if (graph)
                check(hipGraphExecDestroy(graph));
        if (stream)
            check(hipStreamDestroy(stream));
        if (w)
            check(hipFree(w));
        check(hipFree(weights));
        check(hipSetDevice(primary));
        check(hipFree(d));
        check(hipHostFree(h));
    }
};
Executor executors[owners];
Executor *channel(const RadArgs *a) {
    const int rank = r4d_geti_or(a, "owner", -1);
    return unsigned(rank) < owners && executors[rank].d ? &executors[rank] : nullptr;
}
std::once_flag once;

int launch_send(const RadArgs *a, RadStream s) {
    if (!a || !s || a->n_t != 5 || !channel(a))
        return RAD_E_INVAL;
    auto &ex = *channel(a);
    const auto *t = a->t;
    const int layer = r4d_geti_or(a, "block_id", -1), rows = t[0].shape[0];
    if (layer < 1 || layer > layers || rows < 1 || rows > row_limit || t[0].dtype != RAD_I32 ||
        t[1].dtype != RAD_F8E4M3 || t[2].dtype != RAD_F32 || t[3].dtype != RAD_I32 ||
        r4d_numel(t) != rows * top || r4d_numel(t + 1) != rows * hidden || r4d_numel(t + 2) != rows * 12 ||
        r4d_numel(t + 3) != 1 || t[4].dtype != RAD_F32 || r4d_numel(t + 4) != rows * top)
        return RAD_E_SHAPE;
    for (int i = 0; i < 5; ++i)
        if (!t[i].data || !rad_tensor_is_contiguous(t + i))
            return RAD_E_SHAPE;
    if (rows > batch)
        return ex.prompt.send(ex.d, t, rows, layer, (hipStream_t)s);
    send<<<1, 256, 0, (hipStream_t)s>>>(ex.d, ex.h, (int *)t[0].data, (unsigned *)t[1].data,
                                        (float *)t[2].data, (int *)t[3].data, (float *)t[4].data, rows,
                                        layer);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
int launch_join(const RadArgs *a, RadStream s) {
    if (!a || !s || a->n_t != 3 || !channel(a))
        return RAD_E_INVAL;
    auto &ex = *channel(a);
    const auto *t = a->t;
    auto nr = r4d_numel(t + 1);
    if (!t[2].data || t[2].dtype != RAD_F32 || r4d_numel(t + 2) != nr || !rad_tensor_is_contiguous(t + 2) ||
        nr < top || nr > row_limit * top || nr % top || t[0].dtype != RAD_BF16 || t[1].dtype != RAD_I32 ||
        r4d_numel(t) != nr * hidden || !t[0].data || !t[1].data || !rad_tensor_is_contiguous(t) ||
        !rad_tensor_is_contiguous(t + 1))
        return RAD_E_SHAPE;
    if (nr > max_routes)
        return ex.prompt.join(t, nr, r4d_geti_or(a, "inverse", 0) != 0, (hipStream_t)s);
    join<<<1, 256, 0, (hipStream_t)s>>>(ex.d, ex.h, (uint16_t *)t[0].data, (int *)t[1].data,
                                        (float *)t[2].data, nr / top, r4d_geti_or(a, "inverse", 0) != 0);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
const RadParamSpec params[] = {{"M", RAD_P_INT, RAD_REQUIRED},
                               {"block_id", RAD_P_INT, RAD_REQUIRED},
                               {"owner", RAD_P_INT, RAD_REQUIRED},
                               {"inverse", RAD_P_INT, RAD_REQUIRED}};
const RadOperandSpec a[] = {{"ids", RAD_OPD_INOUT, 0},
                            {"q", RAD_OPD_IN, 0},
                            {"scale", RAD_OPD_IN, 0},
                            {"held", RAD_OPD_IN, 0},
                            {"scores", RAD_OPD_IN, 0}};
const RadOperandSpec b[] = {
    {"down", RAD_OPD_INOUT, 0}, {"map", RAD_OPD_INOUT, 0}, {"scores", RAD_OPD_INOUT, 0}};
const RadOpSchema schemas[] = {{"hy41_send", params, 3, a, 5, "Cold routes to the expert device"},
                               {"hy41_join", params, 4, b, 3, "Fold into original gather"}};
RadKernelInfo info(bool finish) {
    RadKernelInfo k{};
    k.name = finish ? "hy41_cold_join" : "hy41_cold_send";
    k.op = schemas[finish].op;
    k.family = "moe";
    k.shape = "M x 16";
    k.computes = "in-engine expert device";
    k.dtypes = "w4a8";
    k.domain = RAD_DOMAIN_DEVICE;
    k.priority = 1000;
    k.launch = finish ? launch_join : launch_send;
    return k;
}
const RadKernelInfo kernels[] = {info(false), info(true)};
} // namespace fourth
extern "C" uint32_t rad_plugin_abi_version() {
    return RAD_ABI_VERSION;
}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo *rad_plugin_info() {
    static const RadPluginInfo info = {RAD_PLUGIN_KERNEL, "libhyfour", "0.1.0", "Hy4.1 fourth card",
                                       "gfx1201,gfx1100,gfx1030"};
    return &info;
}
extern "C" int rad_kernel_count() {
    if (std::getenv("HY41_FOURTH_MODEL") && std::getenv("HY41_FOURTH_HEAT") &&
        std::getenv("HY41_FOURTH_FLOOR") && std::getenv("HY41_FOURTH_STEP"))
        std::call_once(fourth::once, [] {
            const bool spread = std::getenv("HY41_FOURTH_SPREAD") != nullptr;
            for (int i = 0; i < (spread ? fourth::owners : 1); ++i)
                fourth::executors[i].start(i, spread);
        });
    return 2;
}
extern "C" int rad_kernel_schema_count() {
    return 2;
}
extern "C" const RadOpSchema *rad_kernel_schema_at(int i) {
    return unsigned(i) < 2 ? fourth::schemas + i : nullptr;
}
extern "C" const RadKernelInfo *rad_kernel_at(int i) {
    return unsigned(i) < 2 ? fourth::kernels + i : nullptr;
}
extern "C" int rad_kernel_concurrent(int) {
    return 0;
}
