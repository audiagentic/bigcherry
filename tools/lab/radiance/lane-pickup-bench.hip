/* Card bench (one card, no model, no engine): request pickup and completion latency of a helper lane, in isolation.
 *
 * The host plays the engine: it writes a request into mapped host memory, then stores request_sequence and measures, on one CPU clock,
 * the time until done_sequence shows the sequence. The device side is the worker's real kernels (moe_lane_front.h, moe_lane_reduce.h)
 * on synthetic fixed routes; the work between front and publish is K empty one-block kernels (the recorded block ops' launch cost, no
 * arithmetic), the same in every variant, so a difference between variants is the pickup / completion protocol.
 *
 *   private       hipStreamWaitValue32(request_sequence) ; lane_prepare_activation ; K kernels ; lane_publish_done
 *   private-small  as private, with the real fused front lane_front_small<256> (the private small lane's front) in place of lane_prepare_activation
 *   nowait        native_dynamic_front (polls the mapped words itself; needs a tree where it polls: -DFRONT_POLLS=1) ; K ; native_dynamic_finish
 *   stream        hipStreamWaitValue32 ; native_dynamic_front ; K ; native_dynamic_finish
 *   nowait-pub    as nowait, with lane_publish_done in place of native_dynamic_finish (isolates the finish kernel)
 *   stream-pub    as stream, with lane_publish_done in place of native_dynamic_finish
 *
 * Usage: lane-pickup-bench --variant V [--n 2000] [--rows 1..8] [--k 4] [--gap-us 100] [--nosort] [--label S]
 * Prints publish->done p50/p95/p99/min/max in microseconds. Take the card first (agent-lease acquire gpuN ...); no other process on it.
 * Bounded: every wait has a wall limit (5 s a request); nothing waits on a word the host has not set. */
#define R3MOE_NATIVE_PREQUEUE 1
#include "moe_remote_shm.h"
#include "moe_lane_common.h"
#include "moe_lane_front.h"
#include "moe_lane_reduce.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace r3_moe_gpu;
using r3::moe_shm::Request;
using r3::moe_shm::Route;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

/* The result rows' write across the link as the private lane's reduce does it: plain stores, no fence, the publish a kernel later. */
__global__ void copy_rows(const uint4* src, uint4* dst, uint32_t n) { for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i]; }
__global__ void empty_record(uint32_t* sink) { if (threadIdx.x == 0 && sink && *sink == 0xdeadbeefu) *sink = 1; }

/* Finish candidates (the copy and release of native_dynamic_finish, with the fence after the copy loop changed):
 *   A  the private lane's per-wave store drain (s_waitcnt_vscnt / s_wait_storecnt), the barrier, thread 0's system release
 *   C  A with the loads of eight rows' worth in flight before the stores
 *   B  the barrier and thread 0's system release only (the barrier's workgroup fence is the only ordering of the other waves' stores) */
template <int MODE>
__global__ void finish_variant(r3::moe_shm::Request* q, uint32_t* done, const uint32_t* state, const uint4* src, uint4* dst, uint32_t seq, uint32_t hidden) {
    if (*state == 0) return;
    if (threadIdx.x == 0) q->stage_trace[1] = wall_clock64();
    if (*state == 1) {
        const uint32_t n = q->rows * (hidden / 8);
        if (MODE == 3) {   /* candidate C: A's drain, with the loads of a chunk of eight in flight before its stores (one wait a chunk, not one a row) */
            for (uint32_t base = 0; base < n; base += 8 * blockDim.x) {
                uint4 t[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) { const uint32_t i = base + u * blockDim.x + threadIdx.x; if (i < n) t[u] = src[i]; }
                #pragma unroll
                for (int u = 0; u < 8; ++u) { const uint32_t i = base + u * blockDim.x + threadIdx.x; if (i < n) dst[i] = t[u]; }
            }
        } else
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
        if (MODE == 1 || MODE == 3) {
#if defined(__GFX12__)
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
            asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { q->trace[4] = wall_clock64(); lane_store_sys_rel(done, seq); }
}
/* A per-sequence pattern in the result rows, so a consumer can tell a stale or partial copy from this request's. */
__global__ void fill_pattern(uint4* rows_, uint32_t n, uint32_t seq) {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) rows_[i] = make_uint4(seq, i, seq ^ i, ~seq);
}

/* The engine's wait, on another card: one thread spins on the lane's done word in mapped host memory (system scope loads) and sets `seen`
 * when it reads the sequence; the host times publish -> seen, which is when an engine's wait kernel would let the next op go. */
__global__ void engine_poll(uint32_t* done, uint32_t* seen, uint32_t seq) {
    if (threadIdx.x != 0) return;
    const unsigned long long t0 = wall_clock64();
    while (__hip_atomic_load(done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != seq)
        if (wall_clock64() - t0 > 400000000ull) break;
    __hip_atomic_store(seen, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

namespace {
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> T* host_mapped(size_t n) { void* p = nullptr; CK(hipHostMalloc(&p, n * sizeof(T) + 256, hipHostMallocMapped | hipHostMallocCoherent)); std::memset(p, 0, n * sizeof(T) + 256); return (T*)p; }
template <class T> T* dev_of(T* h) { void* d = nullptr; CK(hipHostGetDevicePointer(&d, (void*)h, 0)); return (T*)d; }
template <class T> T* dev_alloc(size_t n) { void* p = nullptr; CK(hipMalloc(&p, n * sizeof(T) + 64)); CK(hipMemset(p, 0, n * sizeof(T) + 64)); return (T*)p; }
}

int main(int argc, char** argv) {
    std::string variant = "stream", label; bool verify = false; int poller_dev = -1, helper_dev = 0;
    int n = 2000, rows = 4, k = 4, gap_us = 100; bool nosort = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? argv[++i] : (std::fprintf(stderr, "missing value\n"), std::exit(2), nullptr); };
        if (a == "--verify") verify = true; else if (a == "--poller-dev") poller_dev = std::atoi(next()); else if (a == "--helper-dev") helper_dev = std::atoi(next()); else if (a == "--variant") variant = next(); else if (a == "--n") n = std::atoi(next()); else if (a == "--rows") rows = std::atoi(next());
        else if (a == "--k") k = std::atoi(next()); else if (a == "--gap-us") gap_us = std::atoi(next()); else if (a == "--label") label = next(); else if (a == "--nosort") nosort = true;
        else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    int fin = 0;   /* 0: native_dynamic_finish as it is; 1: candidate A; 2: candidate B (suffix -finA / -finB on a native variant) */
    for (const char* sfx : {"-finA", "-finB", "-finC"}) {
        const size_t l = std::strlen(sfx);
        if (variant.size() > l && variant.compare(variant.size() - l, l, sfx) == 0) { fin = sfx[4] == 'A' ? 1 : sfx[4] == 'B' ? 2 : 3; variant.resize(variant.size() - l); }
    }
    const bool copy = variant == "private-small-copy" || variant == "nowait-copypub";
    const bool nowait = variant == "nowait" || variant == "nowait-pub" || variant == "nowait-copypub";
    const bool priv = variant == "private" || variant == "private-small" || variant == "private-small-copy";
    const bool small = variant == "private-small" || variant == "private-small-copy";
    const bool pub = priv || variant == "nowait-pub" || variant == "stream-pub" || copy;
    if (!(priv || nowait || variant == "stream" || pub)) { std::fprintf(stderr, "bad variant\n"); return 2; }
#if !FRONT_POLLS
    if (nowait) { std::fprintf(stderr, "this tree's front does not poll: variant %s needs -DFRONT_POLLS=1 on the tree where it does\n", variant.c_str()); return 2; }
#endif
    if (rows < 1 || rows > 8) return 2;
    CK(hipSetDevice(helper_dev));
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, helper_dev));

    LaneShape shape{4096, 8, 128, 256, 1, 1};
    const uint32_t hidden = shape.hidden, top_k = shape.top_k, experts = shape.experts, layers = 1;
    struct Words { uint32_t request_sequence; char p0[60]; uint32_t done_sequence; char p1[60]; uint32_t burst; char p2[60]; uint32_t fault; char p3[60]; uint32_t seen; char p4[60]; };
    auto* w = host_mapped<Words>(1);
    auto* q = host_mapped<Request>(1);
    auto* routes = host_mapped<Route>(8 * top_k);
    auto* src_q = host_mapped<uint8_t>(8 * hidden);
    auto* src_s = host_mapped<float>(8 * hidden / shape.act_group);
    auto* out = host_mapped<uint16_t>(8 * hidden);
    for (uint32_t i = 0; i < 8 * hidden; ++i) src_q[i] = (uint8_t)(i * 7);
    for (uint32_t i = 0; i < 8 * hidden / shape.act_group; ++i) src_s[i] = 0.5f;
    for (int r = 0; r < rows; ++r) for (uint32_t s = 0; s < top_k; ++s) routes[r * top_k + s] = r3::moe_shm::make_route(r, (r * 37 + s * 11) % experts, 0.125f, s);
    auto* d_q = dev_of(q);
    auto* d_w = dev_of(w);
    uint8_t* dst_q = dev_alloc<uint8_t>(8 * hidden); float* dst_s = dev_alloc<float>(8 * hidden / shape.act_group);
    int32_t* ids = dev_alloc<int32_t>(8 * top_k); float* wts = dev_alloc<float>(8 * top_k);
    int32_t* sorted = dev_alloc<int32_t>(8 * top_k); int32_t* offsets = dev_alloc<int32_t>(experts + 1); int32_t* counts = dev_alloc<int32_t>(experts);
    uint8_t* live = dev_alloc<uint8_t>(layers * experts); CK(hipMemset(live, 1, layers * experts));
    uint32_t* state = dev_alloc<uint32_t>(1); uint32_t* limit = dev_alloc<uint32_t>(1); CK(hipMemset(limit, 0xff, 4));
    uint64_t* stats = dev_alloc<uint64_t>(4); uint32_t* sink = dev_alloc<uint32_t>(1);
    uint4* result_rows = dev_alloc<uint4>(8 * hidden / 8);
    void*** dst_tab = nullptr; void* const* src_tab = nullptr;
    /* lane_front_small's tables: one layer, every expert slot pointing at zero tables (nothing is read from them but the pointers). */
    DeviceLayerTables* ltab = nullptr; uint16_t* eslot = dev_alloc<uint16_t>(experts);
    { void* arr[8]; for (auto& a : arr) a = dev_alloc<void*>(experts); DeviceLayerTables t{}; for (int i = 0; i < 2; ++i) { t.gu_code[i] = arr[i]; t.gu_scale[i] = arr[2 + i]; t.dn_code[i] = arr[4 + i]; t.dn_scale[i] = arr[6 + i]; }
      t.expert_slot = eslot; ltab = dev_alloc<DeviceLayerTables>(16); CK(hipMemcpy(ltab, &t, sizeof(t), hipMemcpyHostToDevice));
      for (uint32_t g = 0; g < 2; ++g) CK(hipMemcpy(ltab + r3::worker_tables::table_index(g, 0, 1), &t, sizeof(t), hipMemcpyHostToDevice)); }
    void** tabs[8]; for (auto& a : tabs) a = dev_alloc<void*>(experts);
    int32_t* f_off = dev_alloc<int32_t>(experts + 1); int32_t* f_sorted = dev_alloc<int32_t>(8 * top_k); int32_t* f_inv = dev_alloc<int32_t>(8 * top_k); float* f_ew = dev_alloc<float>(8 * top_k);
    hipStream_t s; CK(hipStreamCreate(&s));
    hipStream_t sp = nullptr; uint32_t *p_done = nullptr, *p_seen = nullptr;   /* the poller card's views of the two words */
    if (poller_dev >= 0) {
        hipDeviceProp_t pp; CK(hipGetDeviceProperties(&pp, poller_dev));
        std::fprintf(stderr, "helper device %d (%s), poller device %d (%s)\n", helper_dev, pr.gcnArchName, poller_dev, pp.gcnArchName);
        CK(hipSetDevice(poller_dev)); CK(hipStreamCreate(&sp));
        void* dv = nullptr; CK(hipHostGetDevicePointer(&dv, (void*)w, 0));
        p_done = (uint32_t*)((char*)dv + offsetof(Words, done_sequence)); p_seen = (uint32_t*)((char*)dv + offsetof(Words, seen));
        CK(hipSetDevice(helper_dev));
    }

    auto fill_request = [&](uint32_t seq) {
        Request* p = q;
        p->sequence = seq; p->slot = 0; p->world = 1; p->layer = 0; p->rows = rows; p->hidden = hidden;
        p->route_count = rows * top_k; p->activation_stride = hidden * 2; p->activation_q_stride = hidden;
        p->activation_s_stride = hidden / shape.act_group * 4; p->lane = 0; p->generation_slot = 0; p->placement_epoch = 1;
        p->route_offset = 0; p->activation_offset = 0; p->status = 0;
    };
    auto enqueue = [&](uint32_t seq) {
        if (!nowait) CK(hipStreamWaitValue32(s, (uint32_t*)&d_w->request_sequence, seq, hipStreamWaitValueGte, 0xffffffffu));
        if (small) {
            hipLaunchKernelGGL((lane_front_small<256>), dim3(1), dim3(256), 0, s, dev_of(routes), d_q, (const DeviceLayerTables*)ltab, (const uint16_t*)eslot,
                               (const uint4*)dev_of(src_q), (const uint4*)dev_of(src_s), (uint4*)dst_q, (uint4*)dst_s, stats, 0u, seq, 8u, layers, 8u * top_k,
                               experts, f_off, f_sorted, f_inv, f_ew, tabs[0], tabs[1], tabs[2], tabs[3], tabs[4], tabs[5], tabs[6], tabs[7], shape);
        } else if (priv) {
            hipLaunchKernelGGL(lane_prepare_activation, dim3(1), dim3(256), 0, s, d_q, dev_of(src_q), dev_of(src_s), dst_q, dst_s, 0u, seq, 8u, layers, stats, shape);
        } else {
            hipLaunchKernelGGL(native_dynamic_front, dim3(1), dim3(256), 0, s, d_q, (const uint32_t*)&d_w->request_sequence,
                               dev_of(routes), (const uint4*)dev_of(src_q), (const uint4*)dev_of(src_s), (uint4*)dst_q, (uint4*)dst_s, ids, wts,
                               dst_tab, src_tab, live, 0u, layers, 0u, 0u, seq, (uint32_t)rows, 0u, 1ull, 0ull, 0ull, shape, state,
                               (const uint32_t*)limit, (const uint32_t*)&d_w->burst, (uint32_t*)&d_w->fault, stats,
                               sorted, offsets, counts, nosort ? 0u : experts);
        }
        for (int i = 0; i < k; ++i) hipLaunchKernelGGL(empty_record, dim3(1), dim3(64), 0, s, sink);
        if (copy) hipLaunchKernelGGL(copy_rows, dim3(1), dim3(256), 0, s, (const uint4*)result_rows, (uint4*)dev_of(out), (uint32_t)(rows * hidden / 8));
        if (verify) hipLaunchKernelGGL(fill_pattern, dim3(1), dim3(256), 0, s, result_rows, (uint32_t)(rows * hidden / 8), seq);
        if (pub) hipLaunchKernelGGL(lane_publish_done, dim3(1), dim3(64), 0, s, d_q, (uint32_t*)&d_w->done_sequence, seq, (const uint32_t*)limit);
        else if (fin) hipLaunchKernelGGL(fin == 1 ? finish_variant<1> : fin == 2 ? finish_variant<2> : finish_variant<3>, dim3(1), dim3(256), 0, s, d_q, (uint32_t*)&d_w->done_sequence, (const uint32_t*)state,
                                (const uint4*)result_rows, (uint4*)dev_of(out), seq, hidden);
        else hipLaunchKernelGGL(native_dynamic_finish, dim3(1), dim3(256), 0, s, d_q, (uint32_t*)&d_w->done_sequence, (const uint32_t*)state,
                                (const uint4*)result_rows, (uint4*)dev_of(out), seq, hidden);
        CK(hipGetLastError());
    };
    /* native_dynamic_front reads the request's route_offset / activation_offset against its arguments: they are 0 here. */
    std::vector<double> lat; lat.reserve(n); uint64_t bad_words = 0;
    for (int i = 1; i <= n; ++i) {
        const uint32_t seq = (uint32_t)i;
        fill_request(seq);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        enqueue(seq);
        if (poller_dev >= 0) { CK(hipSetDevice(poller_dev)); hipLaunchKernelGGL(engine_poll, dim3(1), dim3(64), 0, sp, p_done, p_seen, seq); CK(hipSetDevice(helper_dev)); }
        CK(hipStreamQuery(s) == hipErrorNotReady || true ? hipSuccess : hipSuccess);
        const double idle_until = now_us() + gap_us;
        while (now_us() < idle_until) {}
        const double t0 = now_us();
        __atomic_store_n(&w->request_sequence, seq, __ATOMIC_RELEASE);
        while (__atomic_load_n(poller_dev >= 0 ? &w->seen : &w->done_sequence, __ATOMIC_ACQUIRE) != seq) {
            if (now_us() - t0 > 5e6) { std::fprintf(stderr, "timeout at seq %u (fault=%u status=%d)\n", seq, w->fault, q->status); return 3; }
        }
        lat.push_back(now_us() - t0);
        if (verify && !pub) {   /* the consumer: every output word of this request, read at once after done_sequence (not after the stream sync) */
            const uint4* o = (const uint4*)out; const uint32_t m = rows * hidden / 8;
            for (uint32_t j = 0; j < m; ++j) {
                const volatile uint32_t* wv = (const volatile uint32_t*)(o + j);
                const uint4 g = make_uint4(wv[0], wv[1], wv[2], wv[3]);
                if (g.x != seq || g.y != j || g.z != (seq ^ j) || g.w != ~seq) { ++bad_words; break; }
            }
        }
        CK(hipStreamSynchronize(s));
        if (poller_dev >= 0) { CK(hipSetDevice(poller_dev)); CK(hipStreamSynchronize(sp)); CK(hipSetDevice(helper_dev)); }
        if (q->status != 0) { std::fprintf(stderr, "request %u refused (status %d): the synthetic request is not valid\n", seq, q->status); return 4; }
    }
    std::vector<double> v(lat.begin() + std::min<size_t>(50, lat.size() / 10), lat.end()); std::sort(v.begin(), v.end());
    auto pc = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
    std::printf("label=%s variant=%s device=%s rows=%d k=%d gap_us=%d n=%zu  %s us: p50 %.1f p95 %.1f p99 %.1f min %.1f max %.1f\n",
                label.c_str(), (variant + (fin == 1 ? "-finA" : fin == 2 ? "-finB" : fin == 3 ? "-finC" : "")).c_str(), pr.gcnArchName, rows, k, gap_us, v.size(), poller_dev >= 0 ? "publish->seen-by-poller-card" : "publish->done", pc(.5), pc(.95), pc(.99), v.front(), v.back());
    if (verify) std::printf("verify: %llu of %d requests had a stale or partial result at done_sequence\n", (unsigned long long)bad_words, n);
    return 0;
}
