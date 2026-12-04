/* Component-owned engine snapshot. Plain bounded storage: the same functions
 * execute in host boundary tests and the one-block publication kernel. No
 * serving allocation, mutable source alias, Request wire change or reader gate. */
#pragma once
#include "moe_remote_hook.h"
#include <cstddef>
#include <cstdint>
#if defined(__HIPCC__)
#define R3_SNAPSHOT_HD __host__ __device__
#else
#define R3_SNAPSHOT_HD
#endif
namespace r3 { namespace route_snapshot {
struct Cell {
    int32_t global_expert = 0, expert = 0, helper = -1;
    uint32_t token = 0, slot = 0;
    uint16_t weight_bits = 0; // exact transport BF16, including signed zero
};
struct Publication {
    uint64_t sequence = 0, route_offset = 0, result_offset = 0;
    uint32_t lane = 0, ring_slot = 0, result_stride = 0, count = 0;
};
struct Pass {
    StepTicket ticket{};
    uint64_t invocation = 0;
    uint32_t rank = 0, layer = 0, consumer = 0, row_base = 0, rows = 0, top_k = 0;
    size_t cells = 0;
    bool captured = false, bound = false;
};
struct Parent {
    StepTicket ticket{};
    uint64_t invocation = 0;
    size_t used = 0;
    bool fault = false;
};
struct Storage {
    Parent* parents = nullptr;
    Pass* passes = nullptr;
    Cell* cells = nullptr;
    Publication* publications = nullptr;
    size_t parent_capacity = 0, pass_capacity = 0, cell_capacity = 0;
    uint32_t helpers = 0, parent_rows = 0, top_k = 0;
    uint32_t ranks = 0, layers = 0, lanes = 0, ring_slots = 0, hidden = 0;
    size_t* current = nullptr; // rank-private stream cursor, set only by successful publication
};
R3_SNAPSHOT_HD inline bool same(StepTicket a, StepTicket b) {
    return a.ticket_id && a.ticket_id == b.ticket_id && a.placement_epoch == b.placement_epoch &&
        a.generation_slot == b.generation_slot && a.placement_epoch && a.generation_slot < 2;
}
R3_SNAPSHOT_HD inline bool begin(Storage s, StepTicket id, uint64_t invocation) {
    if (!s.parents || !s.parent_capacity || !id.ticket_id || !id.placement_epoch ||
        id.generation_slot > 1 || !invocation) return false;
    Parent& p = s.parents[id.ticket_id % s.parent_capacity];
    if (p.fault) return false; // failed evidence survives until generation teardown
    if (!same(p.ticket,id)) {
        // Reuse is queued only for a newly bound F3-A ticket after Ledger retirement.
        if (id.ticket_id <= p.ticket.ticket_id) { p.fault = true; return false; }
        p = {}; p.ticket = id;
    }
    if (p.fault || invocation <= p.invocation) { p.fault = true; return false; }
    p.invocation = invocation; return true;
}
R3_SNAPSHOT_HD inline bool capture(Storage s, StepTicket id, uint32_t rank, uint32_t layer,
        uint32_t consumer, uint32_t row_base, uint32_t rows, uint32_t top_k,
        const int32_t* ids, const uint16_t* weights, int32_t expert_base, uint32_t experts, uint32_t declared_experts,
        const int32_t* map, const uint8_t* owner, size_t owner_stride, size_t& index) {
    if (!s.parents || !s.parent_capacity) return false;
    Parent& p = s.parents[id.ticket_id % s.parent_capacity];
    auto refuse = [&]() { p.fault = true; return false; };
    if (p.fault || !same(p.ticket,id) || !p.invocation || !s.passes || !s.cells || !s.publications ||
        rank >= s.ranks || consumer >= s.ranks || layer >= s.layers ||
        !declared_experts || declared_experts > experts || !ids || !weights || !map || !owner || !owner_stride || !s.helpers || !rows || !top_k ||
        top_k > s.top_k || uint64_t(row_base)+rows > s.parent_rows ||
        uint64_t(rows)*top_k > UINT32_MAX || top_k > UINT16_MAX ||
        uint64_t(rows)*top_k > s.cell_capacity || p.used >= s.pass_capacity) return refuse();
    const size_t base = (id.ticket_id % s.parent_capacity)*s.pass_capacity;
    for (size_t j=0; j<p.used; ++j) {
        const Pass& q = s.passes[base+j];
        if (q.invocation == p.invocation && q.layer == layer && q.row_base == row_base) return refuse();
    }
    index = base+p.used++;
    Pass& q = s.passes[index]; q = {};
    q.ticket=id; q.invocation=p.invocation; q.rank=rank; q.layer=layer; q.consumer=consumer;
    q.row_base=row_base; q.rows=rows; q.top_k=top_k; q.cells=size_t(rows)*top_k;
    for (size_t i=0; i<q.cells; ++i) {
        const int64_t e = int64_t(ids[i])-expert_base;
        if (e < 0 || uint64_t(e) >= declared_experts) return refuse();
        int32_t helper = -1;
        for (uint32_t h=0; h<s.helpers; ++h) {
            if (!r3_moe_owner_has(owner+h*owner_stride,layer,uint32_t(e),experts)) continue;
            if (helper >= 0 || map[e] < 0) return refuse();
            helper = int32_t(h);
        }
        s.cells[index*s.cell_capacity+i] = {ids[i],int32_t(e),helper,
            row_base+uint32_t(i/top_k),uint32_t(i%top_k),weights[i]};
    }
    for (uint32_t h=0; h<s.helpers; ++h) s.publications[index*s.helpers+h] = {};
    q.captured=true; return true;
}
R3_SNAPSHOT_HD inline uint32_t expected(Storage s, size_t index, uint32_t helper) {
    if (!s.passes || helper >= s.helpers || !s.pass_capacity ||
        index/s.pass_capacity >= s.parent_capacity) return 0;
    const Pass& q = s.passes[index];
    if (q.rank != q.consumer) return 0;
    uint32_t n=0;
    for (size_t i=0; i<q.cells; ++i) n += s.cells[index*s.cell_capacity+i].helper == int32_t(helper);
    return n;
}
R3_SNAPSHOT_HD inline bool bind(Storage s, size_t index, const Publication* plans) {
    if (!s.passes || !s.parents || !s.pass_capacity ||
        index/s.pass_capacity >= s.parent_capacity) return false;
    Pass& q = s.passes[index];
    Parent& p = s.parents[q.ticket.ticket_id%s.parent_capacity];
    if (p.fault || !same(p.ticket,q.ticket) || p.invocation != q.invocation || !q.captured || q.bound || !plans) { p.fault=true; return false; }
    for (uint32_t h=0; h<s.helpers; ++h) {
        const auto& b=plans[h]; const uint32_t n=expected(s,index,h);
        if (b.count != n || bool(b.sequence) != bool(n) || (n && (!s.ring_slots || b.sequence > UINT32_MAX || b.lane >= s.lanes ||
            b.ring_slot != (b.sequence-1)%s.ring_slots || !s.hidden ||
            uint64_t(b.result_stride) != uint64_t(s.hidden)*sizeof(uint16_t)))) {
            p.fault=true; return false;
        }
    }
    for (uint32_t h=0; h<s.helpers; ++h)
        for (uint32_t other=0; other<h; ++other)
            if (plans[h].sequence && plans[other].sequence && plans[h].lane==plans[other].lane) {
                p.fault=true; return false;
            }
    for (uint32_t h=0; h<s.helpers; ++h) s.publications[index*s.helpers+h]=plans[h];
    q.bound=true; return true;
}
// Checked setup arithmetic, shared with the allocating owner.
inline bool bytes(size_t parents, size_t passes, size_t cells, size_t helpers,
                  size_t& parent_bytes, size_t& pass_bytes, size_t& cell_bytes, size_t& publication_bytes) {
    auto mul=[](size_t a,size_t b,size_t& n) { if (b && a>SIZE_MAX/b) return false; n=a*b; return true; };
    size_t n, c, h;
    return parents && passes && cells && helpers && mul(parents,sizeof(Parent),parent_bytes) &&
        mul(parents,passes,n) && mul(n,sizeof(Pass),pass_bytes) && mul(n,cells,c) &&
        mul(c,sizeof(Cell),cell_bytes) && mul(n,helpers,h) && mul(h,sizeof(Publication),publication_bytes);
}
}} // namespace r3::route_snapshot
#undef R3_SNAPSHOT_HD
