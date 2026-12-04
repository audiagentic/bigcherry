/* Bounded claim adapter shared by the actual kernels and card-free tests.
 * A single stream-ordered begin records every helper envelope. Each addressable
 * route owns a deterministic attempt slot, written BEFORE any rejection/CAS.
 * Only the separate stream-ordered finalizer may authorize the whole sweep. */
#pragma once
#include "route_sidecar_device.h"
#include "mailbox_completion.h"
#include "route_sidecar_state.h"
#if defined(__HIPCC__)
#define R3_CLAIM_HD __host__ __device__
#else
#define R3_CLAIM_HD
#endif
namespace r3 { namespace mailbox_claim {
struct Envelope {
    moe_shm::Request request{};
    uint32_t published = 0, sequence = 0, lane = 0;
    size_t first = 0, addressable = 0, route_capacity = 0;
};
struct Attempt {
    moe_shm::Route route{};
    bool recorded = false, cas = false;
};
struct Sweep {
    StepTicket ticket{};
    uint64_t invocation = 0, total = 0, overflow = 0;
    size_t pass = 0, retained = 0;
    uint32_t rows = 0, top_k = 0;
    bool begun = false, sealed = false, authorized = false, fault = false, replay = false;
};
struct Storage {
    Sweep* sweeps = nullptr;
    Envelope* envelopes = nullptr;
    Attempt* attempts = nullptr;
    uint32_t* seen = nullptr;
    uint32_t* faults = nullptr; // generation-owned mapped host words; kernel releases on failure
    size_t attempt_capacity = 0;
};
R3_CLAIM_HD inline bool index_valid(route_snapshot::Storage s, size_t i) {
    return s.parent_capacity && s.pass_capacity && i/s.pass_capacity < s.parent_capacity;
}
R3_CLAIM_HD inline bool begin(Storage l, route_snapshot::Storage s, size_t i,
                              StepTicket ticket, uint32_t rows, uint32_t top_k) {
    if (!index_valid(s,i) || !l.sweeps || !l.envelopes || !l.attempts || !l.attempt_capacity) return false;
    auto& v=l.sweeps[i];
    if (v.begun && (ticket.ticket_id<=v.ticket.ticket_id || v.fault || !v.sealed)) { v.replay=v.fault=true; s.parents[i/s.pass_capacity].fault=true; return false; }
    v={}; v.begun=true; v.ticket=ticket; v.pass=i; v.rows=rows; v.top_k=top_k;
    const auto& q=s.passes[i]; const auto& p=s.parents[i/s.pass_capacity];
    v.invocation=q.invocation;
    v.fault=p.fault || !q.captured || !q.bound || !route_snapshot::same(ticket,q.ticket) ||
        !route_snapshot::same(p.ticket,q.ticket) || p.invocation!=q.invocation ||
        rows!=q.rows || top_k!=q.top_k;
    for (uint32_t h=0; h<s.helpers; ++h) l.envelopes[i*s.helpers+h]={};
    return !v.fault;
}
// Call once for EVERY helper, including independently empty/omitted helpers.
R3_CLAIM_HD inline void envelope(Storage l, route_snapshot::Storage s, size_t i,
                               uint32_t h, Envelope e) {
    auto& v=l.sweeps[i];
    const auto& b=s.publications[i*s.helpers+h];
    const auto& p=s.passes[i];
    e.first=v.retained;
    // Only the immutable published route allocation is addressable. Corrupt
    // offsets are retained in the envelope but must never be dereferenced.
    const uint64_t limit=e.route_capacity;
    e.addressable=e.published && e.request.route_offset==b.route_offset ?
        (e.request.route_count < limit ? e.request.route_count : size_t(limit)) : 0;
    v.total += e.request.route_count;
    if (e.request.route_count>limit) v.overflow+=e.request.route_count-limit;
    const size_t room=l.attempt_capacity-v.retained;
    const size_t kept=e.addressable < room ? e.addressable:room;
    v.retained+=kept; v.overflow+=e.addressable-kept;
    for (size_t j=0;j<kept;++j) l.attempts[i*l.attempt_capacity+e.first+j]={};
    const auto& q=e.request;
    if (bool(e.published)!=bool(b.sequence) || (b.sequence &&
        (!mailbox_completion::matches_request(v.ticket,e.sequence,q) ||
         e.sequence!=b.sequence || e.lane!=b.lane))) {
        v.fault=true;
    }
    if (b.sequence && (q.route_count!=b.count ||
        q.route_offset!=b.route_offset || q.result_offset!=b.result_offset ||
        q.result_stride!=b.result_stride || q.lane!=b.lane || q.lane_slot!=b.ring_slot ||
        q.helper!=h || q.world!=s.ranks || q.slot!=h*s.ranks+p.rank || q.layer!=p.layer || q.rows!=p.rows || q.hidden!=s.hidden ||
        q.row_base!=p.row_base || q.consumer!=p.consumer)) v.fault=true;
    if (v.overflow || e.addressable!=q.route_count) v.fault=true;
    l.envelopes[i*s.helpers+h]=e;
}
R3_CLAIM_HD inline Attempt* record(Storage l, route_snapshot::Storage s, size_t i,
                                   uint32_t h, size_t j, moe_shm::Route route) {
    const auto& e=l.envelopes[i*s.helpers+h];
    if (j>=e.addressable || e.first>=l.attempt_capacity || j>=l.attempt_capacity-e.first) return nullptr;
    auto* a=l.attempts+i*l.attempt_capacity+e.first+j;
    a->route=route; a->recorded=true; a->cas=false;
    return a;
}
R3_CLAIM_HD inline bool exact(const route_snapshot::Cell& c, const moe_shm::Route& r,
                              uint32_t helper, uint32_t row_base) {
    return r.token>=0 && uint64_t(row_base)+uint32_t(r.token)==c.token &&
        r.slot==c.slot && r.expert==c.expert && r.weight_bf16==c.weight_bits &&
        c.helper==int32_t(helper);
}
R3_CLAIM_HD inline bool finalize(Storage l, route_snapshot::Storage s, size_t i) {
    if (!index_valid(s,i)) return false;
    auto& v=l.sweeps[i]; const auto& p=s.passes[i]; auto& parent=s.parents[i/s.pass_capacity];
    if (!v.begun || v.sealed || parent.fault || !route_snapshot::same(v.ticket,p.ticket) ||
        !route_snapshot::same(parent.ticket,p.ticket) || v.invocation!=p.invocation ||
        parent.invocation!=p.invocation) v.fault=true;
    v.sealed=true;
    uint64_t expected_total=0;
    if (!l.seen) v.fault=true;
    if (l.seen) for (size_t c=0;c<p.cells;++c) l.seen[i*s.cell_capacity+c]=0;
    for (uint32_t h=0;h<s.helpers;++h) {
        const auto& e=l.envelopes[i*s.helpers+h];
        expected_total+=route_snapshot::expected(s,i,h);
        for (size_t j=0;j<e.addressable && e.first<l.attempt_capacity && j<l.attempt_capacity-e.first;++j) {
            const auto& a=l.attempts[i*l.attempt_capacity+e.first+j];
            const auto& r=a.route;
            const bool bounded=r.token>=0 && uint32_t(r.token)<p.rows && r.slot<p.top_k;
            const size_t c=bounded ? size_t(r.token)*p.top_k+r.slot : p.cells;
            if (!a.recorded || !a.cas || c>=p.cells || p.rank!=p.consumer ||
                !exact(s.cells[i*s.cell_capacity+c],r,h,p.row_base)) v.fault=true;
            else if (l.seen && ++l.seen[i*s.cell_capacity+c]!=1) v.fault=true;
        }
    }
    if (l.seen) for (size_t c=0;c<p.cells;++c) {
        const bool remote=p.rank==p.consumer && s.cells[i*s.cell_capacity+c].helper>=0;
        if (l.seen[i*s.cell_capacity+c] != (remote ? 1u:0u)) v.fault=true;
    }
    if (v.total!=expected_total || v.overflow) v.fault=true;
    if (v.fault) parent.fault=true;
    v.authorized=!v.fault;
    return v.authorized;
}
// Host polling uses the same bridge exercised by the boundary test. The
// device releases these mapped words before refusing a reader; faults survive
// for the generation and latch every live parent through the F3-A authority.
inline bool latch_failure(Storage l,size_t parents,route_sidecar::Arena& arena) {
    if (!l.faults) return false;
    for (size_t n=0;n<parents;++n) if (__atomic_load_n(l.faults+n,__ATOMIC_ACQUIRE)) {
        arena.fault(); return true;
    }
    return false;
}
inline bool bytes(size_t parents,size_t passes,size_t helpers,size_t attempts,
                  size_t& sweeps,size_t& envelopes,size_t& records) {
    auto mul=[](size_t a,size_t b,size_t& n) { if(b && a>SIZE_MAX/b) return false; n=a*b; return true; };
    size_t n,h,a;
    return parents && passes && helpers && attempts && mul(parents,passes,n) &&
        mul(n,sizeof(Sweep),sweeps) && mul(n,helpers,h) && mul(h,sizeof(Envelope),envelopes) &&
        mul(n,attempts,a) && mul(a,sizeof(Attempt),records);
}
}} // namespace r3::mailbox_claim
#undef R3_CLAIM_HD
