/* Card bench for the mailbox publish and route-mark kernels.
 *
 *  - route_mark: the real mailbox_route_mark_kernel (one 64-thread group a helper in a one-block step with two or more helpers, so a
 *    layer pays one helper's link round trips, not one a helper in sequence) against route_mark_ref_kernel, the kernel as it was
 *    (one loop over every helper), frozen in this file.
 *  - publish: the real mailbox_publish_kernel (one routes pass for all helpers, one system fence for all headers) against
 *    publish_ref_kernel, the kernel as it was, frozen in this file.
 *
 * No helper process: the bench is the engine side only; a host step plays the helper's part where route_mark needs it (each
 * helper's done_sequence set to the lane's sequence after a publish). The segment is mapped as the engine maps it (shm_open, mmap
 * MAP_SHARED, r3::moe_shm::init, hipHostRegister Portable|Mapped, hipHostGetDevicePointer).
 *
 * Identity (before any timing): outputs after one launch of each kernel from identical state compare equal: the masked ids, each
 * helper's Request word for word (the engine-clock trace words zeroed) and request_sequence word, the combine signal (half the
 * seeds ask for a combined step, half for shadow mode, half for the heat histogram), the histogram, the set of its routes (their order comes
 * from an atomicAdd and is not defined), the staged activation bytes, published words, sequence counters and the stamp's count;
 * rmask word for word for route_mark.
 *
 * --complete 1 runs only the completeness check (RUM31): after the real publish kernel, every top-k slot of every token is
 * either left in the ids for this rank's own GEMMs, or masked and, on the layer's consumer rank, present in exactly one owning
 * helper's request with the router's weight; the other rank masks the same slots and publishes nothing. Two ranks, no / all /
 * split helper ownership. Two broken cases must fail: the other rank's output judged as the consumer's (masked, never
 * published), and a request with its last route cut off.
 *
 * Usage: r3_mailbox_publish_bench [--limit-s N] [--iters N] [--helpers N] [--complete 1]
 * No helper reads the segment, so the bench compares what was written, not the order in which another processor sees it.
 * Bounded: no kernel waits on anything the bench has not already set; a wall limit is checked between batches. *
 * Build: hipcc -std=c++17 -O2 --offload-arch=<gfx> -I engines/radiance/components/moe-remote -I <radiance>/abi -I <radiance> mailbox-publish-bench.hip -o mailbox-publish-bench
 * Run:   mailbox-publish-bench --hidden N --top-k N --experts N --expert-width N [--helpers 1..4] [--limit-s S] [--iters N]   (no shape default)
 */
#include "moe_mailbox_ops.hip"
#include "mailbox_inverse_kernel.hip"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" uint64_t r3_moe_hook_for_owner(uint64_t, long long, int, int) { return 0; }
extern "C" int r3_moe_mailbox_device(uint64_t, int, int, const R3MoeMailboxLaunch*, R3MoeMailboxDevice**) { return -1; }

namespace {

/* The publish kernel as it was (a routes pass, three block barriers and a system fence a helper), frozen. */
__global__ void publish_ref_kernel(
    uint8_t* base, const uint8_t* owner0, const uint8_t* owner1, const R3MoeOwnerBinding* bindings,
    const StepTicket* ticket_cell, ConsumptionStamp* stamps, uint32_t capacity,
    uint32_t* sequence, uint32_t* published, uint32_t rank,
    uint32_t helpers, int32_t* ids, const void* ew, uint32_t ew_f32, uint32_t* heat,
    const uint8_t* aq, const uint8_t* aq_base,
    uint32_t layer, uint32_t rows, uint32_t hidden, uint32_t top_k,
    int32_t expert_base, uint32_t n_expert, uint32_t max_rows,
    uint32_t shadow, uint32_t world,
    const uint8_t* st_aq, const float* st_as, const uint16_t* st_x, uint32_t st_bf16, uint32_t combine,
    uint32_t trace_every) {
    __shared__ uint32_t nr;
    __shared__ const uint8_t* selected_owner;
    // Counted producer scratch, ahead of the optional per-expert heat table.
    extern __shared__ uint32_t step_scratch[];
    uint32_t* step_nr = step_scratch;
    uint32_t* step_seq = step_nr + helpers;
    uint32_t* step_heat = step_seq + helpers;
    __shared__ uint32_t gen;
    /* R3_MOE_WORKER_HISTOGRAM (RHP02): this step's routes are counted in LDS and added to the histogram (pinned host memory)
     * once an expert. This kernel is one block and a rank's steps run in order, so the adds are plain loads and stores. */
    /* step_heat is the optional per-expert tail of the counted LDS allocation. */

    Header* h = reinterpret_cast<Header*>(base);
    /* Every published request takes its immutable epoch/slot from this play's
     * ticket. Later mailbox kernels refer to the Request, not this cell. */
    StepTicket ticket{};
    ConsumptionStamp* stamp = nullptr;
    uint64_t trace_enter = 0;  // thread zero's engine GPU clock; only with trace enabled
    /* One thread validates the ticket, device stamp and owner binding ONCE
     * per pass, before the already-existing block barrier. Other threads
     * neither load the ticket cell nor repeat device-stamp comparisons. */
    if (threadIdx.x == 0) {
        if (trace_every) trace_enter = wall_clock64();
        ticket = *ticket_cell;
        if (!stamps || !capacity) __builtin_trap();
        stamp = stamps + ticket.ticket_id % capacity;
        if (!r3::consumption::owns(*stamp, ticket.ticket_id, ticket.placement_epoch,
                                   ticket.generation_slot)) __builtin_trap();
        selected_owner=r3_moe_select_owner_bitmap(ticket,bindings,owner0,owner1);
        if (!selected_owner) __builtin_trap();
        published[published_ticket_offset(h->slot_count, h->max_rows)+0] = (uint32_t)ticket.ticket_id;
        published[published_ticket_offset(h->slot_count, h->max_rows)+1] = (uint32_t)(ticket.ticket_id >> 32);
        published[published_ticket_offset(h->slot_count, h->max_rows)+2] = ticket.placement_epoch;
        published[published_ticket_offset(h->slot_count, h->max_rows)+3] = ticket.generation_slot;
    }
    if (threadIdx.x < h->slot_count) published[threadIdx.x] = 0;
    if (threadIdx.x == 0) published[h->slot_count] = 0;   /* [slots]: the combine generation */
    __syncthreads();
    const uint8_t* owner=selected_owner;
    if (rows == 0 || rows > max_rows || rows > h->max_rows ||
        layer >= h->layer_count || !load_sys_acq(&h->layer_map_ready[layer])) return;
    /* FULL WIDTH ONCE (RAD49): only the layer's consumer stages, writes routes and publishes; every rank masks the
     * helper-owned routes out of its own GEMMs (the same owner bitmap, the same ids), so the helper rows enter the
     * all-reduce once, from the consumer. */
    const bool consume = consumer_of(layer, world) == rank;

    const int32_t* slot_map = reinterpret_cast<const int32_t*>(
        base + h->regions[v26::index(Region::LayerMap)].offset) + (uint64_t)layer * h->expert_count;
    uint32_t cls = kSmallClasses;                    /* the large lane unless a small class fits the step */
    for (uint32_t c = 0; c < h->small_class_count && c < kSmallClasses; ++c)
        if (rows <= h->small_class_rows[c]) { cls = c; break; }
    const uint32_t scale_cols = hidden / kActGroup;
    const uintptr_t qptr = reinterpret_cast<uintptr_t>(aq);
    const uintptr_t qbase = reinterpret_cast<uintptr_t>(aq_base);
    if (qptr < qbase || ((qptr - qbase) % hidden) != 0) __builtin_trap();

    /* R3_MOE_WORKER_FUSESTAGE: a small step's activation staging (what mailbox_stage_kernel does across a grid) done by
     * this block, ahead of the routes: ~28 KB at a decode step, so a launch and its gap saved in front of every helper
     * request. The system fence below orders these stores before the release of each request, as it does the routes'. */
    if (st_aq && consume) {
        const uint32_t slot0 = slot_of(0, rank, world);
        uint8_t* staged_q = base + h->activation_offset[slot0] + seg_activation_q_off(h);
        float* staged_s = reinterpret_cast<float*>(
            base + h->activation_offset[slot0] + seg_activation_scale_off(h));
        if (st_bf16 != 2) for (uint32_t i = threadIdx.x; i < rows * hidden / 16u; i += blockDim.x)
            reinterpret_cast<uint4*>(staged_q)[i] = reinterpret_cast<const uint4*>(st_aq)[i];
        if (st_bf16 != 2) for (uint32_t i = threadIdx.x; i < rows * scale_cols; i += blockDim.x) staged_s[i] = st_as[i];
        if (st_bf16) {
            uint16_t* staged_x = reinterpret_cast<uint16_t*>(base + h->activation_offset[slot0]);
            for (uint32_t i = threadIdx.x; i < rows * hidden / 8u; i += blockDim.x)
                reinterpret_cast<uint4*>(staged_x)[i] = reinterpret_cast<const uint4*>(st_x)[i];
        }
    }

    if (heat) {
        for (uint32_t e = threadIdx.x; e < h->expert_count; e += blockDim.x) step_heat[e] = 0;
        __syncthreads();
    }
    for (uint32_t k = 0; k < helpers; ++k) {
        const uint32_t slot = slot_of(k, rank, world);
        const uint8_t* own = owner + (size_t)k * ((h->owner_map_bytes + 7u) / 8u);
        if (threadIdx.x == 0) nr = 0;
        __syncthreads();
        Route* route = reinterpret_cast<Route*>(base + h->route_offset[slot]);
        for (uint32_t i = threadIdx.x; i < rows * top_k; i += blockDim.x) {
            /* Routes, the layer map and ownership are in the model's expert numbering. The consumer publishes every
             * helper-owned route of the step, whichever rank holds the expert (an expert split); a tensor-parallel width
             * split holds them all on every rank, from expert 0. */
            const int32_t le = ids[i];
            const bool in_range = le >= 0 && (uint32_t)le < h->expert_count;
            /* R3_MOE_WORKER_HISTOGRAM: every route to an expert this rank holds, owned or not, counted once (first
             * slot), in LDS (route_role's count_heat: on every rank). */
            if (heat && k == 0 && in_range && (uint32_t)(le - expert_base) < n_expert) atomicAdd(&step_heat[(uint32_t)le], 1u);
            if (!in_range || slot_map[(uint32_t)le] < 0 || !r3_moe_owner_has(own, layer, (uint32_t)le, h->expert_count))
                continue;
            const RouteRole role = route_role(consume, true, true, shadow != 0u);   /* an owned route's role */
            if (role.publish) {
                const uint32_t p = atomicAdd(&nr, 1u);
                route[p] = make_route(i / top_k, (uint32_t)le, router_weight(ew, ew_f32, i), i % top_k);
            }
            if (role.mask_local) ids[i] = -1;
        }
        __syncthreads();
        if (threadIdx.x == 0) step_nr[k] = nr;
        __syncthreads();
    }
    if (heat)   /* the loop's last barrier ordered every LDS count before this */
        for (uint32_t e = threadIdx.x; e < h->expert_count; e += blockDim.x)
            if (const uint32_t c = step_heat[e]) {
                uint32_t* p = heat + (size_t)layer * h->expert_count + e;
                __hip_atomic_store(p, __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + c,
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }

    /* Every helper's sequence, and R3_MOE_WORKER_COMBINE's decision, before any request is released: helper 0 finds the
     * generation in its own Request and the other helpers' lane/seq in combine, so no side polls for them. */
    if (threadIdx.x == 0) {
        gen = 0;
        for (uint32_t k = 0; k < helpers; ++k) {
            step_seq[k] = 0;
            if (!step_nr[k]) continue;
            const uint32_t s = atomicAdd(sequence + lane_of(slot_of(k, rank, world), cls, h->slot_count), 1u) + 1u;
            if (s == 0) __builtin_trap();
            step_seq[k] = s;
        }
        /* One device-scope add for every request this pass publishes, before any is released (L2, no link trip).
         * Ordered before this parent's seal by the stream; the seal checks consumed <= published. */
        uint32_t requests = 0;
        for (uint32_t k = 0; k < helpers; ++k) requests += step_seq[k] != 0u;
        if (requests)
            (void)__hip_atomic_fetch_add(&stamp->published_count, requests, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        /* helper 0 combines, so it needs a request of its own, and at least one other helper must have one */
        bool others = false;
        for (uint32_t k = 1; k < helpers; ++k) others |= step_nr[k] != 0u;
        CombineSignal& cs = h->combine[rank];   /* this rank's own: it is the only engine writer */
        if (combine_shape_wanted(combine != 0u, helpers, cls, step_nr[0] != 0u, others) &&
            load_sys_acq(&cs.enabled) && rows >= cs.min_rows) {
            uint32_t g = cs.request + 1u;
            if (g == 0) g = 1;
            for (uint32_t k = 0; k < helpers; ++k) {
                cs.lane[k] = lane_of(slot_of(k, rank, world), cls, h->slot_count);
                cs.seq[k] = step_seq[k];
            }
            cs.rows = rows;
            cs.request = g;
            gen = g;
        }
    }
    __syncthreads();

    for (uint32_t k = 0; k < helpers; ++k) {
        if (!step_nr[k]) continue;
        const uint32_t slot = slot_of(k, rank, world);

        const uint32_t lane = lane_of(slot, cls, h->slot_count);
        const uint32_t seq = step_seq[k];
        Request* ring = reinterpret_cast<Request*>(base + h->regions[v26::index(Region::Requests)].offset);
        Request* q = ring + lane * kLaneSlots + ((seq - 1u) % kLaneSlots);
        if (threadIdx.x == 0) {
            q->completion_sequence = 0;
            q->completion_epoch = 0;
            q->completion_slot = 0;
            q->consumer = rank;
            q->generation_slot = ticket.generation_slot;
            q->placement_epoch = ticket.placement_epoch;
            q->status = 0;
            q->layer = layer;
            q->slot = slot;
            q->world = world;
            q->rows = rows;
            q->hidden = hidden;
            q->route_count = step_nr[k];
            q->row_base = (uint32_t)((qptr - qbase) / hidden);
            q->route_offset = h->route_offset[slot];
            q->activation_offset = h->activation_offset[slot];
            q->activation_q_offset = h->activation_offset[slot] + seg_activation_q_off(h);
            q->activation_s_offset =
                h->activation_offset[slot] + seg_activation_scale_off(h);
            q->activation_stride = hidden * (uint32_t)sizeof(uint16_t);
            q->activation_q_stride = hidden;
            q->activation_s_stride = scale_cols * (uint32_t)sizeof(float);
            q->result_offset = h->result_offset[slot];
            q->result_stride = hidden * (uint32_t)sizeof(uint16_t);
            q->helper = k;
            q->lane = lane;
            q->lane_slot = (seq - 1u) % kLaneSlots;
            q->reserved = 0;
            q->sequence = seq;
            if (trace_every && seq % trace_every == 0) {
                q->mailbox_trace[0] = trace_enter;   // start of publish kernel
                for (unsigned t = 1; t < 6; ++t) q->mailbox_trace[t] = 0;
            }
            q->trace[0] = wall_clock64();
            q->trace[1] = 0;
            q->trace[2] = 0;
            q->trace[3] = 0;
            q->trace[4] = 0;
            q->stage_trace[0] = 0; q->stage_trace[1] = 0; q->stage_trace[2] = 0;   /* RAD40 */
            q->combine_generation = k == 0 ? gen : 0u;
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            // After activation/route system fence, immediately before the
            // request's release store. This span includes the mandatory fence.
            if (trace_every && seq % trace_every == 0)
                q->mailbox_trace[1] = wall_clock64();
            store_sys_rel(&h->lane[lane].request_sequence, seq);
            published[slot] = 1u + cls;   /* 0: nothing published to this slot; else 1 + the lane class */
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && gen) published[h->slot_count] = gen;   /* the merge of this step waits for combine.done */
}


__device__ __forceinline__ void route_mark_body_ref(
    uint8_t* base, const uint32_t* sequence,
    const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const void* ew, uint32_t ew_f32, uint32_t* rmask, uint32_t rows, uint32_t hidden, uint32_t top_k) {
    Header* h = reinterpret_cast<Header*>(base);
    /* The four immutable ticket words are L2-resident from publish, and
     * independent threads can decode them. No per-block LDS exchange/barrier.
     * This is the only Request identity gate before all add/shadow reads. */
    StepTicket ticket{};
    if (!r3::mailbox_completion::pass_ticket(published, published_ticket_offset(h->slot_count, h->max_rows), &ticket)) __builtin_trap();
    for (uint32_t k = 0; k < helpers; ++k) {
        const uint32_t slot = slot_of(k, rank, world);
        const Request* q = slot_request(base, sequence, published, slot);
        if (!q) continue;
        const uint32_t lane = lane_of(slot, published[slot] - 1u, h->slot_count);
        /* The routes are the engine's own, so marking them needs no helper to be done. Outside a combined step the wait
         * kernel has seen every helper finish, which is checked here; a combined step's helpers may still be writing
         * (RAD42), and its tail wait checks them after the add. */
        const bool chunked = published[h->slot_count] != 0u;
        if (!chunked && (load_sys_acq(&h->lane[lane].done_sequence) != sequence[lane] || q->status != 0))
            __builtin_trap();
        /* publish wrote rank/rows/hidden/layer, with the layer already
         * range-checked. They are engine-owned, immutable until retirement.
         * Only the sequence/epoch/slot must be revalidated at the consumer. */
        if (!r3::mailbox_completion::matches_request(ticket, sequence[lane], *q) ||
            q->route_count == 0 || q->route_count > rows * top_k)
            __builtin_trap();
        const Route* route = reinterpret_cast<const Route*>(base + q->route_offset);
        for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < q->route_count;
             j += gridDim.x * blockDim.x) {
            const Route r = route[j];
            if ((uint32_t)r.token >= rows || r.slot >= top_k) __builtin_trap();
            const uint32_t flat = (uint32_t)r.token * top_k + r.slot;
            /* Publish generated this Route from the ticket-selected bitmap;
             * route-mark only checks its identity and router-weight integrity. */
            if (__float_as_uint(r.weight) != __float_as_uint(router_weight(ew, ew_f32, flat))) __builtin_trap();
            if (atomicCAS(rmask + flat, 0u, k + 1u) != 0u) __builtin_trap();   /* two routes for one slot */
        }
    }
}

__global__ void route_mark_ref_kernel(
    uint8_t* base, const uint32_t* sequence,
    const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const void* ew, uint32_t ew_f32, uint32_t* rmask, uint32_t rows, uint32_t hidden, uint32_t top_k) {
    route_mark_body_ref(base, sequence, published, rank, world, helpers, ew, ew_f32, rmask, rows, hidden, top_k);
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

uint32_t kHidden_ = 0, kTopK_ = 0, kExperts_ = 0, kExpertWidth_ = 0;   /* the model's decode shape, from the command line */
constexpr uint32_t kMaxRows_ = 64, kLayers_ = 48, kLayer = 0;
constexpr uint64_t kTicketId = 5;
constexpr uint32_t kEpoch = 3, kCapacity = 8;

struct Rig {
    uint32_t helpers = 3;
    uint32_t ranks = 1, max_rows = kMaxRows_;
    int owned = 2;   /* 0 no expert is a helper's, 1 every expert is, 2 helper k owns e % (helpers + 1) == k */
    void* map = nullptr; size_t bytes = 0; std::string name;
    uint8_t* dev = nullptr; Header* h = nullptr;
    uint32_t slot_count = 0;
    uint32_t *published = nullptr, *sequence = nullptr;
    uint8_t *owner0 = nullptr, *owner1 = nullptr;
    R3MoeOwnerBinding* binding = nullptr;
    StepTicket* ticket = nullptr;
    ConsumptionStamp* stamps = nullptr;
    int32_t *ids = nullptr, *ids_ref = nullptr;
    float* ew = nullptr;
    uint8_t *aq = nullptr; float* as = nullptr;
    uint32_t* rmask = nullptr;
    uint32_t* heat = nullptr;

    int owner_of(uint32_t e) const {
        if (owned == 0) return -1;
        if (owned == 1) return (int)(e % helpers);
        return e % (helpers + 1) < helpers ? (int)(e % (helpers + 1)) : -1;
    }
    void open() {
        const LayoutShape shape{kHidden_, kTopK_, kExperts_, max_rows, 128u, kExpertWidth_};
        const Topology topo{helpers, ranks};
        Layout l{};
        if (layout_for(shape, kLayers_, topo, &l) != Refusal::None) { std::fprintf(stderr, "layout refused\n"); std::exit(2); }
        bytes = (size_t)l.bytes;
        name = "/r3_publish_bench_" + std::to_string(::getpid());
        const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0 || ::ftruncate(fd, (off_t)bytes) != 0) { std::perror("shm"); std::exit(2); }
        map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) { std::perror("mmap"); std::exit(2); }
        if (init(map, bytes, shape, kLayers_, topo, 0x1234567ull) != Refusal::None) { std::fprintf(stderr, "init refused\n"); std::exit(2); }
        CK(hipHostRegister(map, bytes, hipHostRegisterPortable | hipHostRegisterMapped));
        void* d = nullptr;
        CK(hipHostGetDevicePointer(&d, map, 0));
        dev = static_cast<uint8_t*>(d);
        h = static_cast<Header*>(map);
        slot_count = h->slot_count;
        h->layer_map_ready[kLayer] = 1;
        auto* slot_map = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(map) + h->regions[v26::index(Region::LayerMap)].offset) +
                         (uint64_t)kLayer * h->expert_count;
        for (uint32_t e = 0; e < h->expert_count; ++e) slot_map[e] = (int32_t)e;
        /* owner bitmaps: helper k owns experts e % (helpers + 1) == k of the layer, the rest are local (bit layer * experts + e of its stride) */
        const size_t stride = (h->owner_map_bytes + 7u) / 8u;
        std::vector<uint8_t> own(stride * helpers + 64, 0);
        for (uint32_t k = 0; k < helpers; ++k)
            for (uint32_t e = 0; e < h->expert_count; ++e)
                if (owner_of(e) == (int)k) { const uint64_t bit = (uint64_t)kLayer * h->expert_count + e; own[k * stride + (bit >> 3)] |= (uint8_t)(1u << (bit & 7u)); }
        CK(hipMalloc(&owner0, own.size())); CK(hipMalloc(&owner1, own.size()));
        CK(hipMemcpy(owner0, own.data(), own.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(owner1, own.data(), own.size(), hipMemcpyHostToDevice));
        R3MoeOwnerBinding bind[2] = {{kEpoch, 0x77}, {kEpoch, 0x77}};
        CK(hipMalloc(&binding, sizeof(bind))); CK(hipMemcpy(binding, bind, sizeof(bind), hipMemcpyHostToDevice));
        StepTicket t; t.placement_epoch = kEpoch; t.generation_slot = 0; t.ticket_id = kTicketId;
        CK(hipMalloc(&ticket, sizeof(t))); CK(hipMemcpy(ticket, &t, sizeof(t), hipMemcpyHostToDevice));
        CK(hipMalloc(&stamps, sizeof(ConsumptionStamp) * kCapacity));
        CK(hipMalloc(&published, sizeof(uint32_t) * (slot_count + 1 + 64 + 8)));
        CK(hipMalloc(&sequence, sizeof(uint32_t) * 64));
        const size_t n = (size_t)max_rows * kTopK_;
        CK(hipMalloc(&ids, n * 4)); CK(hipMalloc(&ids_ref, n * 4)); CK(hipMalloc(&ew, n * 4));
        CK(hipMalloc(&aq, (size_t)max_rows * kHidden_)); CK(hipMalloc(&as, (size_t)max_rows * (kHidden_ / 128) * 4));
        CK(hipMalloc(&rmask, n * 4));
        CK(hipMalloc(&heat, (size_t)kLayers_ * kExperts_ * 4));
    }
    void close() { if (map) { (void)hipHostUnregister(map); ::munmap(map, bytes); ::shm_unlink(name.c_str()); map = nullptr; } }

    /* A fresh state: the stamp armed, counters zero, the segment's request and route regions cleared, a new random step. */
    void reset(uint32_t rows, uint32_t seed) {
        std::mt19937 rng(seed);
        ConsumptionStamp st{kTicketId, kEpoch, 0, 0, 0};
        std::vector<ConsumptionStamp> sv(kCapacity); sv[kTicketId % kCapacity] = st;
        CK(hipMemcpy(stamps, sv.data(), sv.size() * sizeof(st), hipMemcpyHostToDevice));
        CK(hipMemset(heat, 0, (size_t)kLayers_ * kExperts_ * 4)); CK(hipMemset(sequence, 0, 64 * 4)); CK(hipMemset(published, 0, sizeof(uint32_t) * (slot_count + 1 + 64 + 8)));
        auto clear = [&](Region r) { const auto& s = h->regions[v26::index(r)]; std::memset(static_cast<uint8_t*>(map) + s.offset, 0, (size_t)s.bytes); };
        clear(Region::Requests); clear(Region::Routes);
        std::memset(&h->combine[0], 0, sizeof(h->combine[0]));
        for (uint32_t l = 0; l < h->lane.count; ++l) { h->lane[l].request_sequence = 0; h->lane[l].done_sequence = 0; }
        const uint32_t n = rows * kTopK_;
        std::vector<int32_t> vid(n); std::vector<float> vew(n);
        for (uint32_t t = 0; t < rows; ++t) {   /* top_k distinct experts a token */
            std::vector<int32_t> pick;
            while (pick.size() < kTopK_) { const int32_t e = (int32_t)(rng() % kExperts_); if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e); }
            for (uint32_t s = 0; s < kTopK_; ++s) { vid[t * kTopK_ + s] = pick[s]; vew[t * kTopK_ + s] = 0.05f + (rng() % 1000) / 5000.0f; }
        }
        CK(hipMemcpy(ids_ref, vid.data(), n * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(ids, vid.data(), n * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(ew, vew.data(), n * 4, hipMemcpyHostToDevice));
        std::vector<uint8_t> vq((size_t)rows * kHidden_); for (auto& x : vq) x = (uint8_t)rng();
        std::vector<float> vs((size_t)rows * (kHidden_ / 128)); for (auto& x : vs) x = 0.01f + (rng() % 100) / 1000.0f;
        CK(hipMemcpy(aq, vq.data(), vq.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(as, vs.data(), vs.size() * 4, hipMemcpyHostToDevice));
    }
};

struct Snap {
    std::vector<int32_t> ids; std::vector<uint32_t> published, sequence; ConsumptionStamp st;
    std::vector<std::vector<uint64_t>> req;       /* per helper: the identity fields */
    std::vector<std::vector<uint64_t>> routes;    /* per helper: sorted route words */
    std::vector<uint8_t> staged;
    std::vector<uint32_t> reqseq;
    std::vector<uint8_t> combine;
    std::vector<uint32_t> heat;
};

/* The slots of one publish that are neither kept nor published exactly once (0: complete). `cut`: routes dropped from the
 * end of each request before judging, for the broken case. */
unsigned incomplete(Rig& r, hipStream_t st, uint32_t rows, uint32_t rank, bool as_consumer, uint32_t cut) {
    const uint32_t n = rows * kTopK_;
    std::vector<int32_t> was(n), now(n); std::vector<float> ew(n); std::vector<uint32_t> seq(64);
    CK(hipMemcpy(was.data(), r.ids_ref, n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ew.data(), r.ew, n * 4, hipMemcpyDeviceToHost));
    const size_t lds = 2u * sizeof(uint32_t) * r.helpers;
    hipLaunchKernelGGL(mailbox_publish_kernel, dim3(1), dim3(256), lds, st, r.dev, (const uint8_t*)r.owner0,
                       (const uint8_t*)r.owner1, (const R3MoeOwnerBinding*)r.binding, (const StepTicket*)r.ticket, r.stamps,
                       kCapacity, r.sequence, r.published, rank, r.helpers, r.ids, (const void*)r.ew, 1u, (uint32_t*)nullptr,
                       (const uint8_t*)r.aq, (const uint8_t*)r.aq, kLayer, rows, kHidden_, kTopK_, 0, kExperts_, r.max_rows,
                       0u, r.ranks, (const uint8_t*)r.aq, (const float*)r.as, (const uint16_t*)nullptr, 0u, 0u, 0u);
    CK(hipStreamSynchronize(st));
    CK(hipMemcpy(now.data(), r.ids, n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(seq.data(), r.sequence, 64 * 4, hipMemcpyDeviceToHost));
    std::vector<unsigned> published(n, 0), wrong(n, 0);
    unsigned stray = 0;
    uint32_t cls = kSmallClasses;
    for (uint32_t k = 0; k < r.h->small_class_count && k < kSmallClasses; ++k)
        if (rows <= r.h->small_class_rows[k]) { cls = k; break; }
    for (uint32_t k = 0; k < r.helpers; ++k) {
        const uint32_t lane = lane_of(slot_of(k, rank, r.ranks), cls, r.slot_count);
        if (!seq[lane]) continue;
        const Request* q = lane_request(r.map, lane, seq[lane]);
        const Route* route = reinterpret_cast<const Route*>(static_cast<uint8_t*>(r.map) + q->route_offset);
        for (uint32_t j = 0; j + cut < q->route_count; ++j) {
            const Route x = route[j];
            if ((uint32_t)x.token >= rows || x.slot >= kTopK_) { ++stray; continue; }
            const uint32_t flat = (uint32_t)x.token * kTopK_ + x.slot;
            ++published[flat];
            const float weight = x.weight;
            if ((int)k != r.owner_of((uint32_t)was[flat]) || (int32_t)x.expert != was[flat] || std::memcmp(&weight, &ew[flat], 4))
                ++wrong[flat];
        }
    }
    unsigned bad = stray;
    for (uint32_t i = 0; i < n; ++i) {
        const bool theirs = r.owner_of((uint32_t)was[i]) >= 0;
        const bool ok = !wrong[i] && now[i] == (theirs ? -1 : was[i]) && published[i] == (theirs && as_consumer ? 1u : 0u);
        bad += !ok;
    }
    return bad;
}

int completeness(uint32_t helpers, hipStream_t st, int limit_s) {
    const auto t0 = std::chrono::steady_clock::now();
    unsigned cases = 0, bad = 0, missed = 0;
    for (int owned = 0; owned < 3; ++owned) {
        Rig r; r.helpers = helpers; r.ranks = 2; r.max_rows = 512; r.owned = owned;
        r.open();
        for (uint32_t rows : {1u, 2u, 4u, 8u, 16u, 64u, 256u, 512u})
            for (uint32_t seed = 0; seed < 4; ++seed) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > limit_s) {
                    std::fprintf(stderr, "wall limit in the completeness check\n"); r.close(); return 3;
                }
                for (uint32_t rank = 0; rank < 2; ++rank) {   /* the layer's consumer is rank 0 */
                    r.reset(rows, seed);
                    const unsigned b = incomplete(r, st, rows, rank, rank == consumer_of(kLayer, 2u), 0);
                    ++cases; bad += b != 0;
                    if (b) std::printf("INCOMPLETE owned %d rows %u seed %u rank %u: %u slots\n", owned, rows, seed, rank, b);
                }
                bool any = false;   /* a step with no helper slot has nothing a broken case could lose */
                {
                    std::vector<int32_t> was(rows * kTopK_);
                    CK(hipMemcpy(was.data(), r.ids_ref, was.size() * 4, hipMemcpyDeviceToHost));
                    for (int32_t e : was) any |= r.owner_of((uint32_t)e) >= 0;
                }
                if (any) {   /* the broken cases: each must be caught */
                    r.reset(rows, seed);
                    missed += incomplete(r, st, rows, 1u, true, 0) == 0;
                    r.reset(rows, seed);
                    missed += incomplete(r, st, rows, 0u, true, 1) == 0;
                }
            }
        r.close();
    }
    std::printf("completeness: %u cases, %u incomplete, %u broken cases not caught (helpers %u)\n", cases, bad, missed, helpers);
    return bad || missed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    int limit_s = 300, iters = 300, complete = 0;
    Rig r;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i]; const int v = std::atoi(argv[i + 1]);
        if (a == "--limit-s") limit_s = v; else if (a == "--iters") iters = v; else if (a == "--helpers") r.helpers = (uint32_t)v;
        else if (a == "--complete") complete = v;
        else if (a == "--hidden") kHidden_ = (uint32_t)v; else if (a == "--top-k") kTopK_ = (uint32_t)v;
        else if (a == "--experts") kExperts_ = (uint32_t)v; else if (a == "--expert-width") kExpertWidth_ = (uint32_t)v;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (!kHidden_ || !kTopK_ || !kExperts_ || !kExpertWidth_) { std::fprintf(stderr, "give --hidden N --top-k N --experts N --expert-width N (the model's decode shape)\n"); return 2; }
    if (r.helpers < 1 || r.helpers > 4) { std::fprintf(stderr, "helpers 1..4\n"); return 2; }
    const auto t0 = std::chrono::steady_clock::now();
    auto over = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > limit_s; };
    if (complete) {
        hipStream_t cs; CK(hipStreamCreate(&cs));
        return completeness(r.helpers, cs, limit_s);
    }
    r.open();
    hipStream_t st; CK(hipStreamCreate(&st));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    const size_t lds = 2u * sizeof(uint32_t) * r.helpers, heat_lds = sizeof(uint32_t) * (size_t)kExperts_;

    uint32_t combine = 0, shadow = 0;
    bool heat = false;
    auto publish = [&](bool real, uint32_t rows) {
        auto args = [&](auto kernel) {
            hipLaunchKernelGGL(kernel, dim3(1), dim3(256), lds + (heat ? heat_lds : 0), st, r.dev, (const uint8_t*)r.owner0,
                               (const uint8_t*)r.owner1, (const R3MoeOwnerBinding*)r.binding, (const StepTicket*)r.ticket, r.stamps,
                               kCapacity, r.sequence, r.published, 0u, r.helpers, r.ids, (const void*)r.ew, 1u,
                               heat ? r.heat : (uint32_t*)nullptr, (const uint8_t*)r.aq, (const uint8_t*)r.aq, kLayer, rows, kHidden_,
                               kTopK_, 0, kExperts_, kMaxRows_, shadow, 1u, (const uint8_t*)r.aq, (const float*)r.as,
                               (const uint16_t*)nullptr, 0u, combine, 0u);
        };
        if (real) args(mailbox_publish_kernel); else args(publish_ref_kernel);
    };
    auto rmark = [&](bool variant, uint32_t rows) {
        auto args = [&](auto kernel) {
            hipLaunchKernelGGL(kernel, dim3(1), dim3(256), 0, st, r.dev, (const uint32_t*)r.sequence, (const uint32_t*)r.published, 0u, 1u,
                               r.helpers, (const void*)r.ew, 1u, r.rmask, rows, kHidden_, kTopK_);
        };
        if (variant) args(mailbox_route_mark_kernel); else args(route_mark_ref_kernel);
    };
    auto cls_of = [&](uint32_t rows) { uint32_t c = kSmallClasses; for (uint32_t k = 0; k < r.h->small_class_count && k < kSmallClasses; ++k) if (rows <= r.h->small_class_rows[k]) { c = k; break; } return c; };

    auto take = [&](uint32_t rows) {
        CK(hipStreamSynchronize(st));
        Snap s; const uint32_t n = rows * kTopK_;
        s.ids.resize(n); s.published.resize(r.slot_count + 1 + 64 + 8); s.sequence.resize(64);
        CK(hipMemcpy(s.ids.data(), r.ids, n * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(s.published.data(), r.published, s.published.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(s.sequence.data(), r.sequence, 64 * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(&s.st, r.stamps + kTicketId % kCapacity, sizeof(s.st), hipMemcpyDeviceToHost));
        const uint32_t cls = cls_of(rows);
        auto* ring = reinterpret_cast<const Request*>(static_cast<uint8_t*>(r.map) + r.h->regions[v26::index(Region::Requests)].offset);
        for (uint32_t k = 0; k < r.helpers; ++k) {
            const uint32_t slot = slot_of(k, 0u, 1u), lane = lane_of(slot, cls, r.slot_count);
            const uint32_t seq = s.sequence[lane];
            s.reqseq.push_back(r.h->lane[lane].request_sequence);
            std::vector<uint64_t> f, rt;
            if (seq) {
                const Request* q = ring + lane * kLaneSlots + ((seq - 1u) % kLaneSlots);
                Request c; std::memcpy(&c, q, sizeof c);
                std::memset(c.mailbox_trace, 0, sizeof c.mailbox_trace);
                std::memset(c.trace, 0, sizeof c.trace);
                std::memset(c.stage_trace, 0, sizeof c.stage_trace);
                f.resize((sizeof c + 7u) / 8u);
                std::memcpy(f.data(), &c, sizeof c);
                const auto* route = reinterpret_cast<const uint64_t*>(static_cast<uint8_t*>(r.map) + q->route_offset);
                for (uint32_t j = 0; j < q->route_count; ++j) rt.push_back(route[j]);
                std::sort(rt.begin(), rt.end());
            }
            s.req.push_back(f); s.routes.push_back(rt);
        }
        const auto* cs = reinterpret_cast<const uint8_t*>(&r.h->combine[0]);
        s.combine.assign(cs, cs + sizeof(r.h->combine[0]));
        s.heat.resize((size_t)kLayers_ * kExperts_);
        CK(hipMemcpy(s.heat.data(), r.heat, s.heat.size() * 4, hipMemcpyDeviceToHost));
        const uint32_t slot0 = slot_of(0, 0u, 1u);
        const uint8_t* act = static_cast<uint8_t*>(r.map) + r.h->activation_offset[slot0];
        s.staged.assign(act + seg_activation_q_off(r.h), act + seg_activation_q_off(r.h) + (size_t)rows * kHidden_);
        const uint8_t* sc = act + seg_activation_scale_off(r.h);
        s.staged.insert(s.staged.end(), sc, sc + (size_t)rows * (kHidden_ / 128) * 4);
        return s;
    };
    auto same = [](const Snap& a, const Snap& b) {
        return a.ids == b.ids && a.published == b.published && a.sequence == b.sequence && std::memcmp(&a.st, &b.st, sizeof(a.st)) == 0 &&
               a.req == b.req && a.routes == b.routes && a.staged == b.staged && a.reqseq == b.reqseq && a.combine == b.combine && a.heat == b.heat;
    };
    auto set_done = [&](uint32_t rows) {   /* the helper's part: done_sequence = the lane's sequence, status already 0 */
        std::vector<uint32_t> seq(64);
        CK(hipMemcpy(seq.data(), r.sequence, 64 * 4, hipMemcpyDeviceToHost));
        const uint32_t cls = cls_of(rows);
        for (uint32_t k = 0; k < r.helpers; ++k) { const uint32_t lane = lane_of(slot_of(k, 0u, 1u), cls, r.slot_count); r.h->lane[lane].done_sequence = seq[lane]; }
    };

    unsigned checked = 0, bad = 0;
    for (uint32_t rows : {1u, 2u, 4u, 8u, 16u})
        for (uint32_t seed = 0; seed < 16; ++seed) {
            if (over()) { std::fprintf(stderr, "wall limit in the identity pass\n"); r.close(); return 3; }
            combine = seed & 1u; shadow = (seed >> 1) & 1u; heat = ((seed >> 2) & 1u) != 0u;
            const auto run_form = [&](bool real) {
                r.reset(rows, seed);
                r.h->combine[0].enabled = combine; r.h->combine[0].min_rows = 0;
                publish(real, rows);
                return take(rows);
            };
            const Snap a = run_form(false);
            ++checked;
            if (!same(a, run_form(true))) { ++bad; std::printf("PUBLISH MISMATCH rows %u seed %u\n", rows, seed); }
            if (a.sequence == std::vector<uint32_t>(64, 0)) { std::printf("publish published nothing at rows %u seed %u (bench state wrong)\n", rows, seed); r.close(); return 4; }
            combine = 0; shadow = 0; heat = false;
            /* route_mark from the baseline's published state */
            r.reset(rows, seed); publish(false, rows); CK(hipStreamSynchronize(st)); set_done(rows);
            std::vector<uint32_t> ma(rows * kTopK_), mb(rows * kTopK_);
            CK(hipMemsetAsync(r.rmask, 0, ma.size() * 4, st)); rmark(false, rows); CK(hipStreamSynchronize(st));
            CK(hipMemcpy(ma.data(), r.rmask, ma.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemsetAsync(r.rmask, 0, mb.size() * 4, st)); rmark(true, rows); CK(hipStreamSynchronize(st));
            CK(hipMemcpy(mb.data(), r.rmask, mb.size() * 4, hipMemcpyDeviceToHost));
            ++checked; if (ma != mb) { ++bad; std::printf("ROUTE_MARK MISMATCH rows %u seed %u\n", rows, seed); }
            unsigned marked = 0; for (uint32_t x : ma) marked += x != 0; if (!marked) { std::printf("route_mark marked nothing (rows %u seed %u)\n", rows, seed); r.close(); return 4; }
        }
    std::printf("identity: %u cases, %u mismatches (publish and route_mark; rows 1/2/4/8/16 x 16 seeds; helpers %u)\n", checked, bad, r.helpers);
    if (bad) { r.close(); return 1; }

    /* timing: ABBA batches; the ids restore (publish masks them in place) and the rmask clear are in every batch, so they are
     * measured alone and subtracted. */
    const auto batch = [&](auto&& body) {
        for (int w = 0; w < 20; ++w) body();
        CK(hipStreamSynchronize(st)); CK(hipEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) body();
        CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1)); return 1000.0 * ms / iters;
    };
    std::printf("%-5s %-12s %10s %10s %8s\n", "rows", "kernel", "base_us", "variant_us", "saved_us");
    for (uint32_t rows : {1u, 4u, 8u}) {
        if (over()) { std::fprintf(stderr, "wall limit in the timing pass\n"); r.close(); return 3; }
        r.reset(rows, 77);
        const size_t nb = (size_t)rows * kTopK_ * 4;
        auto restore = [&] { CK(hipMemcpyAsync(r.ids, r.ids_ref, nb, hipMemcpyDeviceToDevice, st)); };
        const double ov = (batch(restore) + batch(restore)) / 2;
        auto pb = [&](bool real) { return batch([&] { restore(); publish(real, rows); }); };
        const double b1 = pb(false), v1 = pb(true), v2 = pb(true), b2 = pb(false);
        const double pbase = (b1 + b2) / 2 - ov, pvar = (v1 + v2) / 2 - ov;
        std::printf("%-5u %-12s %10.2f %10.2f %8.2f\n", rows, "publish", pbase, pvar, pbase - pvar);
        r.reset(rows, 77); publish(false, rows); CK(hipStreamSynchronize(st)); set_done(rows);
        auto clr = [&] { CK(hipMemsetAsync(r.rmask, 0, nb, st)); };
        const double ov2 = (batch(clr) + batch(clr)) / 2;
        auto rb = [&](bool v) { return batch([&] { clr(); rmark(v, rows); }); };
        const double c1 = rb(false), d1 = rb(true), d2 = rb(true), c2 = rb(false);
        const double rbase = (c1 + c2) / 2 - ov2, rvar = (d1 + d2) / 2 - ov2;
        std::printf("%-5u %-12s %10.2f %10.2f %8.2f\n", rows, "route_mark", rbase, rvar, rbase - rvar);
    }
    std::printf("wall %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.close();
    return 0;
}
