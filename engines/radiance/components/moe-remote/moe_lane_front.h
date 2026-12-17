#pragma once

// Lane front end: activation prep, table select, route count/prefix/scatter, fused small front (pure move of moe_remote_gpu.h, RCS02).
#include "moe_lane_common.h"
#if R3MOE_NATIVE_PREQUEUE
#include "lane_publish_contract.h"
#endif

namespace r3_moe_gpu {

__global__ void lane_prepare_activation(
    r3::moe_shm::Request* q, const uint8_t* src_q, const float* src_s,
    uint8_t* dst_q, float* dst_s,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers,
    uint64_t* stats, LaneShape shape) {
    using namespace r3::moe_shm;
    const bool valid = lane_request_valid(q, rank, sequence, max_rows, layers, shape);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        q->status = valid ? 0 : -EINVAL;
        q->trace[3] = wall_clock64();   /* R3_MOE_WORKER_TRACE: this device's clock */
        if (valid) {
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 0, 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 1,
                      (unsigned long long)q->rows);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 2,
                      (unsigned long long)q->route_count);
        }
    }
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t q_total = (uint64_t)max_rows * shape.hidden;
    if (i < q_total) {
        const uint32_t row = (uint32_t)(i / shape.hidden);
        dst_q[i] = valid && row < q->rows ? src_q[i] : 0;
    }
    const uint32_t scale_cols = shape.hidden / shape.act_group;
    const uint64_t s_total = (uint64_t)max_rows * scale_cols;
    if (i < s_total) {
        const uint32_t row = (uint32_t)(i / scale_cols);
        dst_s[i] = valid && row < q->rows ? src_s[i] : 0.0f;
    }
}

/* The same copy, 16 bytes a thread. The byte-a-thread form above reads the engine's mapped host memory (uncached,
 * over PCIe) one byte at a time: 5 MB took ~0.35-0.8 ms. Rows past q->rows or an invalid request zero-fill as before;
 * the host checks the sources are 16-byte aligned. */
__global__ void lane_prepare_activation_v(
    r3::moe_shm::Request* q, const uint4* src_q, const uint4* src_s,
    uint4* dst_q, uint4* dst_s,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers,
    uint64_t* stats, LaneShape shape) {
    using namespace r3::moe_shm;
    const bool valid = lane_request_valid(q, rank, sequence, max_rows, layers, shape);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        q->status = valid ? 0 : -EINVAL;
        q->trace[3] = wall_clock64();   /* R3_MOE_WORKER_TRACE: this device's clock */
        if (valid) {
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 0, 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 1,
                      (unsigned long long)q->rows);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 2,
                      (unsigned long long)q->route_count);
        }
    }
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t q_per_row = shape.hidden / 16;                              // 16-byte pieces of a row of codes
    const uint32_t s_per_row = (shape.hidden / shape.act_group) * 4 / 16;    // and of a row of scales (set_shape checks whole pieces)
    if (i < (uint64_t)max_rows * q_per_row) {
        const uint32_t row = (uint32_t)(i / q_per_row);
        dst_q[i] = valid && row < q->rows ? src_q[i] : make_uint4(0, 0, 0, 0);
    }
    if (i < (uint64_t)max_rows * s_per_row) {
        const uint32_t row = (uint32_t)(i / s_per_row);
        dst_s[i] = valid && row < q->rows ? src_s[i] : make_uint4(0, 0, 0, 0);
    }
}

#if R3MOE_NATIVE_PREQUEUE

/* The routing sort the block's moe_scatter does, for a caller that wrote the block's ids itself (MoeQ::step with ext_scatter): a stable
 * counting sort of the T = rows * top_k slots by expert, ids outside [0, experts) dropped. Writes sorted (-1 past the live count),
 * offsets (experts + 1) and counts, and needs one workgroup of 256 threads, T <= kNativeSortSlots and experts <= kNativeSortExperts.
 * The caller has written ids and passes a barrier first. */
constexpr uint32_t kNativeSortSlots = 256, kNativeSortExperts = 512;
__device__ __forceinline__ void native_sort_routes(const int32_t* ids, int32_t* sorted, int32_t* offsets, int32_t* counts,
                                                   uint32_t slots, uint32_t experts) {
    __shared__ int32_t sl_e[kNativeSortSlots], sl_rank[kNativeSortSlots], sl_cnt[kNativeSortExperts], sl_scan[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < experts; e += blockDim.x) sl_cnt[e] = 0;
    for (uint32_t i = tid; i < slots; i += blockDim.x) {
        const int32_t e = ids[i];
        sl_e[i] = (e >= 0 && uint32_t(e) < experts) ? e : -1;
    }
    __syncthreads();
    for (uint32_t i = tid; i < slots; i += blockDim.x) {
        const int32_t e = sl_e[i];
        if (e < 0) continue;
        int32_t r = 0;
        for (uint32_t j = 0; j < i; ++j) r += sl_e[j] == e;
        sl_rank[i] = r;
        atomicAdd(&sl_cnt[e], 1);
    }
    __syncthreads();
    /* Exclusive prefix over the experts: each thread sums its two (experts <= 512), then an inclusive scan of the 256 pair sums. */
    const int32_t c0 = 2 * tid < experts ? sl_cnt[2 * tid] : 0, c1 = 2 * tid + 1 < experts ? sl_cnt[2 * tid + 1] : 0;
    sl_scan[tid] = c0 + c1;
    for (uint32_t d = 1; d < 256; d <<= 1) {
        __syncthreads();
        const int32_t v = tid >= d ? sl_scan[tid - d] : 0;
        __syncthreads();
        sl_scan[tid] += v;
    }
    __syncthreads();
    const int32_t o0 = sl_scan[tid] - c0 - c1, o1 = o0 + c0;
    if (2 * tid < experts) { offsets[2 * tid] = o0; counts[2 * tid] = c0; sl_cnt[2 * tid] = o0; }
    if (2 * tid + 1 < experts) { offsets[2 * tid + 1] = o1; counts[2 * tid + 1] = c1; sl_cnt[2 * tid + 1] = o1; }
    const uint32_t live = uint32_t(sl_scan[255]);
    if (tid == 0) offsets[experts] = int32_t(live);
    __syncthreads();
    for (uint32_t i = tid; i < slots; i += blockDim.x) {
        const int32_t e = sl_e[i];
        if (e >= 0) sorted[sl_cnt[e] + sl_rank[i]] = int32_t(i);
        if (i >= live) sorted[i] = -1;
    }
}

__global__ void native_sort_kernel(const int32_t* ids, int32_t* sorted, int32_t* offsets, int32_t* counts, uint32_t slots, uint32_t experts) {
    native_sort_routes(ids, sorted, offsets, counts, slots, experts);
}

// Stage a queued native IQ8R small-lane request and its selected layer table.
// Route, layer and generation are read after publication on the device.
__global__ void native_dynamic_front(
    r3::moe_shm::Request* q, const uint32_t* published,
    const r3::moe_shm::Route* routes, const uint4* src_q, const uint4* src_s,
    uint4* dst_q, uint4* dst_s, int32_t* ids, float* weights,
    void*** dst, void* const* src, const uint8_t* live,
    uint32_t entries, uint32_t layers, uint32_t slot, uint32_t lane,
    uint32_t seq, uint32_t rows, uint32_t bank, uint64_t epoch,
    uint64_t route_off, uint64_t activation_off, LaneShape shape,
    uint32_t* state, const uint32_t* publish_limit, const uint32_t* burst, uint32_t* fault, uint64_t* stats,
    int32_t* sorted, int32_t* offsets, int32_t* counts, uint32_t sort_experts) {
    using namespace r3::moe_shm;
    __shared__ uint32_t valid, selected, actual, released;
    if (threadIdx.x == 0) {
        while (lane_load_sys_acq(published) < seq && !lane_load_sys_acq(fault) &&
               !(lane_load_sys_acq(burst)&kBurstStop) &&
               r3::lane_publish::permitted(seq, lane_load_sys_acq(publish_limit)))
            __builtin_amdgcn_s_sleep(1);
        if (lane_load_sys_acq(published)<seq && !(lane_load_sys_acq(burst)&kBurstStop) &&
            r3::lane_publish::permitted(seq, lane_load_sys_acq(publish_limit)))
            lane_store_sys_rel(fault,1u);
        released = lane_load_sys_acq(published) >= seq && !lane_load_sys_acq(fault) &&
                   !(lane_load_sys_acq(burst)&kBurstStop) &&
                   r3::lane_publish::permitted(seq,lane_load_sys_acq(publish_limit));
        /* The request's start (R3_MOE_WORKER_TRACE), before the table update and the input staging, where the unqueued
         * path stamps it too, so helper_gpu_us covers the same work either way. */
        if (released) q->trace[3] = wall_clock64();
        valid = released && lane_request_valid(q, slot, seq, rows, layers, shape) &&
            q->lane == lane && q->generation_slot == bank &&
            q->placement_epoch == epoch && q->route_offset == route_off &&
            q->activation_offset == activation_off;
        selected = valid ? q->layer : 0;
        actual = valid ? q->rows : 0;
    }
    for (uint32_t i=threadIdx.x;i<rows*shape.top_k;i+=blockDim.x) {
        ids[i]=-1; weights[i]=0;
    }
    __syncthreads();
    /* The routes sit in the engine's mapped host memory: each read crosses the link (~1 us). One thread a route reads them all in
     * flight together (a serial walk cost ~0.7 us a route, ~6 us a row of 8); a duplicate (token, slot) is the one winner of the
     * compare-and-swap on its id cell, and any bad route flags the whole request invalid. */
    __shared__ uint32_t route_bad;
    if (threadIdx.x==0) route_bad=0;
    __syncthreads();
    if (valid) {
        const uint32_t nroutes=q->route_count;
        for (uint32_t i=threadIdx.x;i<nroutes;i+=blockDim.x) {
            const Route r=routes[i];
            if (uint32_t(r.token)>=actual || r.slot>=shape.top_k ||
                uint32_t(r.expert)>=shape.experts ||
                !live[selected*shape.experts+r.expert]) {atomicOr(&route_bad,1u);continue;}
            const uint32_t at=uint32_t(r.token)*shape.top_k+r.slot;
            if (atomicCAS(&ids[at],-1,int32_t(r.expert))!=-1) {atomicOr(&route_bad,1u);continue;}
            weights[at]=r.weight;
        }
    }
    __syncthreads();
    if (threadIdx.x==0 && valid) {
        if (route_bad) valid=0;
        if(released) q->status=valid?0:-EINVAL;
    }
    __syncthreads();
    if (!valid) {
        if(threadIdx.x==0 && released) q->status=-EINVAL;
        for(uint32_t i=threadIdx.x;i<rows*shape.top_k;i+=blockDim.x){ids[i]=-1;weights[i]=0;}
    }
    for (uint32_t i=threadIdx.x;i<entries;i+=blockDim.x)
        *dst[i]=src[selected*entries+i];
    /* The activation rows are read from mapped host memory: eight loads a thread in flight at once, then the stores, so a request
     * of eight rows pays about one link round trip, not eight in a row. */
    {
        const uint32_t nq=rows*(shape.hidden/16), live_q=valid?actual*(shape.hidden/16):0, st=blockDim.x;
        for (uint32_t base=threadIdx.x; base<nq; base+=8u*st) {
            uint4 v[8];
#pragma unroll
            for (uint32_t j=0;j<8;++j) {
                const uint32_t i=base+j*st;
                v[j]=i<live_q?src_q[i]:make_uint4(0,0,0,0);
            }
#pragma unroll
            for (uint32_t j=0;j<8;++j) {
                const uint32_t i=base+j*st;
                if (i<nq) dst_q[i]=v[j];
            }
        }
    }
    /* One f32 scale a group: a row's groups need not be a multiple of four, so the last words go one at a time. */
    const uint32_t scales=rows*(shape.hidden/shape.act_group), filled=valid?actual*(shape.hidden/shape.act_group):0;
    for(uint32_t i=threadIdx.x;i<scales/4;i+=blockDim.x) {
        uint4 v=4*i<filled?src_s[i]:make_uint4(0,0,0,0);
        if(4*i+1>=filled)v.y=0;
        if(4*i+2>=filled)v.z=0;
        if(4*i+3>=filled)v.w=0;
        dst_s[i]=v;
    }
    for(uint32_t i=(scales&~3u)+threadIdx.x;i<scales;i+=blockDim.x)
        reinterpret_cast<uint32_t*>(dst_s)[i]=i<filled?reinterpret_cast<const uint32_t*>(src_s)[i]:0u;
    /* RAD40 stage split for the native lane: the front's end (activations staged), on this device's clock; the finish kernel
     * stamps stage_trace[1] when it starts, so gemm_us is the recorded block ops plus the launch gaps between them. */
    __syncthreads();
    if (threadIdx.x==0 && released) q->stage_trace[0] = wall_clock64();
    if(threadIdx.x==0) {
        *state=valid?1u:released?2u:0u;
        if(valid){stats[0]++;stats[1]+=actual;stats[2]+=q->route_count;}
    }
    /* sort_experts: the block reads sorted, offsets and counts from here (MoeQ::step with ext_scatter), not from its own scatter. */
    if (sort_experts) {
        __syncthreads();
        native_sort_routes(ids, sorted, offsets, counts, rows * shape.top_k, sort_experts);
    }
}

#endif

/* Sparse activation copy (RAD23). A helper behind a narrow link (a card on PCIe 3.0 x4 reads the engine's mapped memory at ~3.5 GB/s) that
 * owns few routes needs few of the request's rows, yet the copy above moves them all: 2048 rows of hidden 2560 are ~5.5 MB, ~1.5 ms.
 * lane_mark_rows flags the rows the routes name (the mask is zeroed first); lane_prepare_activation_sparse then copies only flagged rows.
 * A row no route names is never read by the GEMMs, so it is left as it was (an invalid request still zero-fills). */
__global__ void lane_mark_rows(
    const r3::moe_shm::Route* route, const r3::moe_shm::Request* q, uint8_t* mask,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers, LaneShape shape) {
    using namespace r3::moe_shm;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!lane_request_valid(q, rank, sequence, max_rows, layers, shape) || i >= q->route_count) return;
    const uint32_t t = route[i].token;
    if (t < q->rows) mask[t] = 1;
}

__global__ void lane_prepare_activation_sparse(
    r3::moe_shm::Request* q, const uint8_t* mask, const uint4* src_q, const uint4* src_s,
    uint4* dst_q, uint4* dst_s,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers,
    uint64_t* stats, LaneShape shape) {
    using namespace r3::moe_shm;
    const bool valid = lane_request_valid(q, rank, sequence, max_rows, layers, shape);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        q->status = valid ? 0 : -EINVAL;
        q->trace[3] = wall_clock64();
        if (valid) {
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 0, 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 1, (unsigned long long)q->rows);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 2, (unsigned long long)q->route_count);
        }
    }
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t q_per_row = shape.hidden / 16;
    const uint32_t s_per_row = (shape.hidden / shape.act_group) * 4 / 16;
    if (i < (uint64_t)max_rows * q_per_row) {
        const uint32_t row = (uint32_t)(i / q_per_row);
        if (!valid) dst_q[i] = make_uint4(0, 0, 0, 0);
        else if (row < q->rows && mask[row]) dst_q[i] = src_q[i];
    }
    if (i < (uint64_t)max_rows * s_per_row) {
        const uint32_t row = (uint32_t)(i / s_per_row);
        if (!valid) dst_s[i] = make_uint4(0, 0, 0, 0);
        else if (row < q->rows && mask[row]) dst_s[i] = src_s[i];
    }
}

__global__ void lane_select_tables(
    r3::moe_shm::Request* q, const DeviceLayerTables* layers_table,
    uint32_t layers, uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t experts,
    void** guc0, void** gus0, void** dnc0, void** dns0,
    void** guc1, void** gus1, void** dnc1, void** dns1, LaneShape shape) {
    using namespace r3::moe_shm;
    const uint32_t generation = q->generation_slot; // +36: the existing validation's first 64-byte line
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= experts / 2) return;
    const bool valid = lane_request_valid(q, rank, sequence, max_rows, layers, shape) &&
                       r3::worker_tables::valid_generation(generation);
    if (!valid) {
        if (i == 0 && q && !r3::worker_tables::valid_generation(generation)) q->status = -EINVAL;
        guc0[i] = gus0[i] = dnc0[i] = dns0[i] = nullptr;
        guc1[i] = gus1[i] = dnc1[i] = dns1[i] = nullptr;
        return;
    }
    const DeviceLayerTables t = layers_table[r3::worker_tables::table_index(generation, q->layer, layers)];
    guc0[i] = static_cast<void**>(t.gu_code[0])[i];
    gus0[i] = static_cast<void**>(t.gu_scale[0])[i];
    dnc0[i] = static_cast<void**>(t.dn_code[0])[i];
    dns0[i] = static_cast<void**>(t.dn_scale[0])[i];
    guc1[i] = static_cast<void**>(t.gu_code[1])[i];
    gus1[i] = static_cast<void**>(t.gu_scale[1])[i];
    dnc1[i] = static_cast<void**>(t.dn_code[1])[i];
    dns1[i] = static_cast<void**>(t.dn_scale[1])[i];
}

__global__ void lane_route_count(
    const r3::moe_shm::Route* route, r3::moe_shm::Request* q,
    const uint16_t* runtime_slots,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers, uint32_t experts,
    uint32_t* counts, int32_t* flat, float* ew, LaneShape shape) {
    using namespace r3::moe_shm;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!lane_request_valid(q, rank, sequence, max_rows, layers, shape) ||
        i >= q->route_count) return;
    const Route r = route[i];
    if ((uint32_t)r.token >= q->rows || (uint32_t)r.expert >= experts || r.slot >= shape.top_k) {
        flat[i] = -1;
        return;
    }
    const uint16_t es = runtime_slots[size_t(q->layer) * experts + (uint32_t)r.expert];
    if (es >= experts) {
        flat[i] = -1;
        atomicExch(&q->status, -EINVAL);
        return;
    }
    const uint32_t f = (uint32_t)r.token * shape.top_k + r.slot;
    flat[i] = (int32_t)f;
    ew[f] = r.weight;
    atomicAdd(counts + (uint32_t)es, 1u);
}

/* Exclusive prefix over the expert counts in one block of N threads (N a power of two, at least the expert count: threads past it
 * count zero; was one thread walking all 512: ~43 us a request). off holds experts + 1 entries, the last the total. */
template <uint32_t N>
__global__ __launch_bounds__(N) void lane_route_prefix(const uint32_t* counts, int32_t* off, uint32_t* cursor, uint32_t experts) {
    constexpr uint32_t n = N;
    __shared__ uint32_t s[n];
    const uint32_t e = threadIdx.x;
    if (blockIdx.x || e >= n) return;
    const uint32_t mine = e < experts ? counts[e] : 0u;
    s[e] = mine;
    __syncthreads();
    for (uint32_t d = 1; d < n; d <<= 1) {
        const uint32_t add = e >= d ? s[e - d] : 0u;
        __syncthreads();
        s[e] += add;
        __syncthreads();
    }
    const uint32_t excl = s[e] - mine;
    if (e < experts) {
        off[e] = (int32_t)excl;
        cursor[e] = excl;
    }
    if (e == n - 1) off[experts] = (int32_t)s[e];
}

__global__ void lane_route_scatter(
    const r3::moe_shm::Route* route, const r3::moe_shm::Request* q,
    const uint16_t* runtime_slots,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers, uint32_t experts,
    const int32_t* flat, uint32_t* cursor, int32_t* sorted, int32_t* sorted_expert, LaneShape shape) {
    using namespace r3::moe_shm;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!lane_request_valid(q, rank, sequence, max_rows, layers, shape) ||
        i >= q->route_count || flat[i] < 0) return;
    const uint32_t e = (uint32_t)route[i].expert;
    const uint32_t es = runtime_slots[size_t(q->layer) * experts + e];
    if (es >= experts) return;
    const uint32_t pos = atomicAdd(cursor + es, 1u);
    sorted[pos] = flat[i];
    if (sorted_expert) sorted_expert[pos] = (int32_t)e;
}

/* R3_MOE_WORKER_FUSEROUTE: a small (decode) lane request's whole front end in one block: activation copy, table
 * selection and the routing prologue. A request has at most
 * 8 rows x top-k routes, so one block of N threads (N a power of two, at least 256 and the expert count) does what four memsets and lane_route_count / _prefix /
 * _scatter / _inverse did across ten launches: clear the sorted order, its inverse and the weights; count the routes
 * of each expert slot; scan the counts into the expert offsets; place every route and its inverse. A route's place in
 * its expert's run is the number of earlier routes with the same slot (the atomic cursor made that order arbitrary), so
 * the sorted order is now deterministic. A route's output does not depend on its place and the reduce reads through the
 * inverse, so the result is the same. */
constexpr uint32_t kFuseMaxRoutes = 256;
template <uint32_t N>
__global__ __launch_bounds__(N) void lane_front_small(
    const r3::moe_shm::Route* route, r3::moe_shm::Request* q, const DeviceLayerTables* layers_table,
    const uint16_t* runtime_slots, const uint4* src_q, const uint4* src_s, uint4* dst_q, uint4* dst_s, uint64_t* stats,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers, uint32_t routes_cap,
    uint32_t experts, int32_t* off, int32_t* sorted, int32_t* inv, float* ew,
    void** guc0, void** gus0, void** dnc0, void** dns0, void** guc1, void** gus1, void** dnc1, void** dns1, LaneShape shape) {
    using namespace r3::moe_shm;
    constexpr uint32_t n = N;
    static_assert(N >= kFuseMaxRoutes, "one thread a route");
    __shared__ uint32_t s_cnt[n];
    __shared__ uint32_t s_excl[n];
    __shared__ uint16_t r_es[kFuseMaxRoutes];
    __shared__ int32_t r_f[kFuseMaxRoutes];
    const uint32_t t = threadIdx.x;
    const uint32_t generation = q->generation_slot; // +36: the existing validation's first 64-byte line
    /* What lane_prepare_activation_v and lane_select_tables did, ahead of the routing: the request's own status and
     * stats, the activation rows copied from the engine's mapped host memory (their PCIe reads in flight together
     * with the routes' below), and the lane's expert tables. */
    const bool valid0 = lane_request_valid(q, rank, sequence, max_rows, layers, shape) &&
                        r3::worker_tables::valid_generation(generation);
    if (t == 0) {
        q->status = valid0 ? 0 : -EINVAL;
        q->trace[3] = wall_clock64();   /* R3_MOE_WORKER_TRACE: this device's clock */
        if (valid0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 0, 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 1, (unsigned long long)q->rows);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 2, (unsigned long long)q->route_count);
        }
    }
    {
        const uint32_t q_per_row = shape.hidden / 16;
        const uint32_t s_per_row = (shape.hidden / shape.act_group) * 4 / 16;
        for (uint32_t i = t; i < max_rows * q_per_row; i += n)
            dst_q[i] = valid0 && i / q_per_row < q->rows ? src_q[i] : make_uint4(0, 0, 0, 0);
        for (uint32_t i = t; i < max_rows * s_per_row; i += n)
            dst_s[i] = valid0 && i / s_per_row < q->rows ? src_s[i] : make_uint4(0, 0, 0, 0);
    }
    if (t < experts / 2) {
        const uint32_t i = t;
        if (!valid0) {
            guc0[i] = gus0[i] = dnc0[i] = dns0[i] = nullptr;
            guc1[i] = gus1[i] = dnc1[i] = dns1[i] = nullptr;
        } else {
            const DeviceLayerTables tl = layers_table[r3::worker_tables::table_index(generation, q->layer, layers)];
            guc0[i] = static_cast<void**>(tl.gu_code[0])[i];
            gus0[i] = static_cast<void**>(tl.gu_scale[0])[i];
            dnc0[i] = static_cast<void**>(tl.dn_code[0])[i];
            dns0[i] = static_cast<void**>(tl.dn_scale[0])[i];
            guc1[i] = static_cast<void**>(tl.gu_code[1])[i];
            gus1[i] = static_cast<void**>(tl.gu_scale[1])[i];
            dnc1[i] = static_cast<void**>(tl.dn_code[1])[i];
            dns1[i] = static_cast<void**>(tl.dn_scale[1])[i];
        }
    }
    __syncthreads();   /* the status above is written before a route error below can overwrite it */
    for (uint32_t i = t; i < routes_cap; i += n) {
        sorted[i] = -1;
        inv[i] = -1;
        ew[i] = 0;
    }
    s_cnt[t] = 0;
    const bool valid = valid0 && q->route_count <= kFuseMaxRoutes && q->route_count <= routes_cap;
    const uint32_t nr = valid ? q->route_count : 0u;
    __syncthreads();
    if (t < nr) {
        const Route r = route[t];
        r_f[t] = -1;
        r_es[t] = 0;
        if (!((uint32_t)r.token >= q->rows || (uint32_t)r.expert >= experts ||
              r.slot >= shape.top_k)) {
            const uint16_t es = runtime_slots[size_t(q->layer) * experts + (uint32_t)r.expert];
            if (es >= experts) {
                atomicExch(&q->status, -EINVAL);
            } else {
                const uint32_t f = (uint32_t)r.token * shape.top_k + r.slot;
                r_f[t] = (int32_t)f;
                r_es[t] = es;
                ew[f] = r.weight;
                atomicAdd(&s_cnt[es], 1u);
            }
        }
    }
    __syncthreads();
    const uint32_t mine = s_cnt[t];
    for (uint32_t d = 1; d < n; d <<= 1) {
        const uint32_t add = t >= d ? s_cnt[t - d] : 0u;
        __syncthreads();
        s_cnt[t] += add;
        __syncthreads();
    }
    const uint32_t excl = s_cnt[t] - mine;
    if (t < experts) off[t] = (int32_t)excl;
    s_excl[t] = excl;
    if (t == n - 1) off[experts] = (int32_t)s_cnt[t];
    __syncthreads();
    if (t < nr && r_f[t] >= 0) {
        uint32_t before = 0;
        for (uint32_t j = 0; j < t; ++j) before += (r_f[j] >= 0 && r_es[j] == r_es[t]) ? 1u : 0u;
        const uint32_t pos = s_excl[r_es[t]] + before;
        sorted[pos] = r_f[t];
        inv[r_f[t]] = (int32_t)pos;
    }
}

}  // namespace r3_moe_gpu
