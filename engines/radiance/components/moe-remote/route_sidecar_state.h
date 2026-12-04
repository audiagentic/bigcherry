/* Component-owned HOST state. Serialized by the hook coordinator (or the
 * caller in host tests). No device/IPC visibility is implied. All storage is
 * allocated by configure, before capture. No serving operation grows it.
 * Ledger alone retires healthy parents; failed records live until hook teardown.
 * A new hook generation owns a new arena; there is intentionally no reset API. */
#pragma once
#include "route_sidecar.h"
#include "moe_remote_hook.h"
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>

namespace r3 { namespace route_sidecar {
struct Budget {
    size_t parents = 0, invocations = 0, passes = 0;
    size_t routes = 0, plans = 0, attempts = 0;
    uint32_t ranks = 0, layers = 0, helpers = 0, parent_rows = 0, top_k = 0;
};
struct PassKey {
    Identity parent{};
    uint64_t invocation = 0;
    Context context{};
    uint32_t row_base = 0, extent = 0;
};
inline bool operator==(const PassKey& a, const PassKey& b) {
    return same_identity(a.parent,b.parent) && a.invocation == b.invocation &&
        a.context == b.context && a.row_base == b.row_base && a.extent == b.extent;
}
inline Identity identity(StepTicket t) { return {t.ticket_id,t.placement_epoch,t.generation_slot}; }
enum class Failure { none, identity, bounds, overflow, evaluation, cancelled, replay };
struct Evidence {
    Failure first = Failure::none;
    uint64_t failures = 0, pass_total = 0, attempt_total = 0, overflow_total = 0;
};
struct Lease { PassKey pass{}; size_t plan = 0; uint64_t serial = 0; };
class Arena {
    struct Expected { Entry route{}; uint32_t helper = 0; };
    struct Attempt { Claim claim{}; size_t plan = 0; };
    struct Scope {
        Plan plan{};
        uint64_t declared = 0, attempted = 0, lease = 0;
        bool sealed = false, done = false, evaluated = false, read = false;
    };
    struct Pass {
        PassKey key{};
        bool used = false, frozen = false, final = false;
        size_t nr = 0, np = 0, na = 0;
        std::vector<Expected> routes;
        std::vector<Scope> plans;
        std::vector<Attempt> attempts;
    };
    struct ParentState {
        Identity id{};
        bool live = false, closed = false;
        uint64_t invocation = 0, lease_serial = 0;
        size_t used = 0, readers = 0, events = 0;
        Evidence evidence{};
        std::vector<Pass> passes;
        std::vector<uint64_t> rank_invocation;
        std::vector<uint8_t> rank_events;
    };
    Budget budget_{};
    std::vector<ParentState> parents_;
    bool configured_ = false;
    static void increment(uint64_t& n) { if (n != UINT64_MAX) ++n; }
    static bool product(size_t a, size_t b, size_t& out) {
        if (b && a > SIZE_MAX / b) return false;
        out = a*b; return true;
    }
    ParentState* parent(Identity id) {
        if (!configured_ || !id.ticket) return nullptr;
        auto& p = parents_[id.ticket % budget_.parents];
        if (!p.live || p.id.ticket != id.ticket) return nullptr;
        if (!same_identity(p.id,id)) { fail(p,Failure::identity); return nullptr; }
        return &p;
    }
    bool fail(ParentState& p, Failure why) {
        if (p.evidence.first == Failure::none) p.evidence.first = why;
        increment(p.evidence.failures);
        if (why == Failure::overflow) increment(p.evidence.overflow_total);
        return false;
    }
    Pass* pass(ParentState& p, const PassKey& key) {
        for (size_t i = 0; i < p.used; ++i) if (p.passes[i].key == key) return &p.passes[i];
        fail(p,Failure::identity); return nullptr;
    }
    bool healthy(const ParentState& p) const { return p.evidence.first == Failure::none; }
public:
    bool configured() const { return configured_; }
    const Budget& budget() const { return budget_; }
    bool configure(Budget b) {
        if (configured_ || !b.parents || !b.invocations || !b.passes || !b.routes || !b.plans || !b.attempts ||
            !b.ranks || !b.layers || !b.helpers || !b.parent_rows || !b.top_k) return false;
        // Check the total allocation arithmetic, including per-vector element bytes.
        size_t n, total = 0;
        auto add = [&](size_t count, size_t bytes) {
            size_t x; if (!product(count,bytes,x) || x > SIZE_MAX-total) return false;
            total += x; return true;
        };
        if (!product(b.parents,b.passes,n) || !add(b.parents,sizeof(ParentState)) ||
            !add(n,sizeof(Pass))) return false;
        for (auto spec : {std::pair<size_t,size_t>{b.routes,sizeof(Expected)},
                          {b.plans,sizeof(Scope)}, {b.attempts,sizeof(Attempt)}}) {
            size_t count; if (!product(n,spec.first,count) || !add(count,spec.second)) return false;
        }
        size_t ranks;
        if (!product(b.parents,b.ranks,ranks) || !add(ranks,sizeof(uint64_t)+sizeof(uint8_t))) return false;
        try {
            parents_.resize(b.parents);
            for (auto& p : parents_) {
                p.rank_invocation.resize(b.ranks);
                p.rank_events.resize(b.ranks);
                p.passes.resize(b.passes);
                for (auto& s : p.passes) {
                    s.routes.resize(b.routes); s.plans.resize(b.plans); s.attempts.resize(b.attempts);
                }
            }
        } catch (const std::bad_alloc&) { parents_.clear(); return false; }
          catch (const std::length_error&) { parents_.clear(); return false; }
        budget_ = b; configured_ = true; return true;
    }
    bool bind(Identity id) {
        if (!configured_ || !identity_valid(id)) return false;
        auto& p = parents_[id.ticket % budget_.parents];
        if (p.live) return fail(p,Failure::identity); // never overwrite live ring evidence
        if (id.ticket <= p.id.ticket) return false; // per-slot replay, permits out-of-order binding
        p.id = id; p.live = true; p.closed = false; p.invocation = 0; p.lease_serial = 0;
        p.used = p.readers = p.events = 0; p.evidence = {};
        std::fill(p.rank_invocation.begin(),p.rank_invocation.end(),0);
        std::fill(p.rank_events.begin(),p.rank_events.end(),0);
        return true;
    }
    // Every run_pass, including history/draft, receives a fresh ordinal. Layer
    // gates bind to the current rank ordinal; repeating layer/range cannot alias.
    uint64_t begin_invocation(Identity id, uint32_t rank) {
        auto* p = parent(id);
        if (!p || !healthy(*p)) return 0;
        if (p->closed || rank >= budget_.ranks) { fail(*p,Failure::bounds); return 0; }
        if (p->invocation >= budget_.invocations || p->invocation == UINT64_MAX) {
            fail(*p,Failure::overflow); return 0;
        }
        p->rank_invocation[rank] = ++p->invocation;
        return p->invocation;
    }
    uint64_t invocation(Identity id, uint32_t rank) {
        auto* p = parent(id);
        return p && rank < budget_.ranks ? p->rank_invocation[rank] : 0;
    }
    bool freeze(PassKey key, const Binding& b) {
        auto* p = parent(key.parent);
        if (!p || !healthy(*p)) return false;
        increment(p->evidence.pass_total);
        if (p->closed || key.context.rank >= budget_.ranks || key.context.consumer >= budget_.ranks ||
            key.context.layer >= budget_.layers || !key.invocation ||
            p->rank_invocation[key.context.rank] != key.invocation || !key.extent ||
            uint64_t(key.row_base)+key.extent > budget_.parent_rows || !b.valid() ||
            !same_identity(key.parent,b.sidecar().identity) || !(key.context == b.context()) ||
            key.row_base != b.sidecar().row_base || key.extent != b.sidecar().extent ||
            b.sidecar().top_k > budget_.top_k || b.sidecar().helpers.size() != budget_.helpers)
            return fail(*p,Failure::bounds);
        for (size_t i=0; i<p->used; ++i) if (p->passes[i].key == key) return fail(*p,Failure::replay);
        size_t nr = 0;
        for (const auto& h : b.sidecar().helpers) {
            if (h.routes.size() > budget_.routes-nr) return fail(*p,Failure::overflow);
            nr += h.routes.size();
        }
        if (p->used == budget_.passes || b.plans().size() > budget_.plans)
            return fail(*p,Failure::overflow);
        auto& s = p->passes[p->used++];
        s.key = key; s.used = s.frozen = true; s.final = false; s.nr = s.na = 0; s.np = b.plans().size();
        for (const auto& h : b.sidecar().helpers)
            for (const auto& r : h.routes) s.routes[s.nr++] = {r,h.helper};
        for (size_t i=0; i<s.np; ++i) { s.plans[i] = {}; s.plans[i].plan = b.plans()[i]; }
        return true;
    }
    bool append(PassKey key, size_t plan_index, Claim claim) {
        auto* p = parent(key.parent); if (!p) return false;
        increment(p->evidence.attempt_total);
        auto* s = pass(*p,key); if (!s) return false;
        if (plan_index >= s->np) return fail(*p,Failure::bounds);
        auto& scope = s->plans[plan_index]; increment(scope.attempted);
        if (scope.sealed || s->final) return fail(*p,Failure::replay);
        if (s->na == budget_.attempts) return fail(*p,Failure::overflow);
        // Keep bounded attempts even after an earlier failure, including failed CAS.
        s->attempts[s->na++] = {claim,plan_index}; return healthy(*p);
    }
    bool seal(PassKey key, size_t index, const Chunk& c) {
        auto* p = parent(key.parent); if (!p) return false;
        auto* s = pass(*p,key); if (!s) return false;
        if (index >= s->np) return fail(*p,Failure::bounds);
        auto& q = s->plans[index]; const auto& b = q.plan;
        if (q.sealed || s->final) return fail(*p,Failure::replay);
        q.sealed = true; q.done = c.done; q.declared = c.declared_count;
        if (!same_identity(c.identity,key.parent) || !(c.context == key.context) ||
            c.helper != b.helper || c.index != b.index || c.sequence != b.sequence || c.lane != b.lane ||
            c.ring_slot != b.ring_slot || c.row_base != b.row_base || c.extent != b.extent)
            return fail(*p,Failure::identity);
        if (!c.sealed || c.overflow || c.attempted != q.attempted)
            return fail(*p,c.overflow ? Failure::overflow : Failure::evaluation);
        return healthy(*p);
    }
    // A sealed attempt sweep may precede output completion. Polling acquired
    // completion is idempotent; it cannot replace the sealed log or identity.
    bool observe_done(PassKey key, size_t index, const Chunk& c) {
        auto* p = parent(key.parent); if (!p || !healthy(*p)) return false;
        auto* s = pass(*p,key); if (!s) return false;
        if (index >= s->np) return fail(*p,Failure::bounds);
        auto& q = s->plans[index]; const auto& b = q.plan;
        if (!q.sealed || !same_identity(c.identity,key.parent) || !(c.context == key.context) ||
            c.helper != b.helper || c.index != b.index || c.sequence != b.sequence || c.lane != b.lane ||
            c.ring_slot != b.ring_slot || c.row_base != b.row_base || c.extent != b.extent ||
            !c.sealed || c.overflow || c.declared_count != q.declared || c.attempted != q.attempted)
            return fail(*p,Failure::identity);
        if (!c.done) return false;
        q.done = true; return true;
    }
    size_t retained_attempts(PassKey key) {
        auto* p = parent(key.parent); if (!p) return 0;
        auto* s = pass(*p,key); return s ? s->na : 0;
    }
    bool attempt_at(PassKey key, size_t index, Claim& out) {
        auto* p = parent(key.parent); if (!p) return false;
        auto* s = pass(*p,key); if (!s || index >= s->na) return false;
        out = s->attempts[index].claim; return true;
    }
    bool evaluate(PassKey key, size_t index) {
        auto* p = parent(key.parent); if (!p || !healthy(*p)) return false;
        auto* s = pass(*p,key); if (!s) return false;
        if (index >= s->np) return fail(*p,Failure::bounds);
        auto& q = s->plans[index];
        if (!q.sealed || !q.done) return false; // pending never authorizes
        size_t expected = 0, actual = 0;
        const auto in_scope = [&](const Expected& x) {
            return x.helper == q.plan.helper && x.route.token >= q.plan.row_base &&
                uint64_t(x.route.token) < uint64_t(q.plan.row_base)+q.plan.extent;
        };
        for (size_t i=0; i<s->nr; ++i) if (in_scope(s->routes[i])) ++expected;
        for (size_t i=0; i<s->na; ++i) {
            const auto& a = s->attempts[i]; if (a.plan != index) continue;
            ++actual; bool found = false;
            for (size_t j=0; j<s->nr; ++j)
                if (in_scope(s->routes[j]) && a.claim.helper == s->routes[j].helper &&
                    a.claim.route == s->routes[j].route) found = true;
            if (!found || a.claim.outcome != Outcome::accepted) return fail(*p,Failure::evaluation);
            for (size_t j=0; j<i; ++j) if (s->attempts[j].plan == index &&
                route_sidecar::key(s->attempts[j].claim.route) == route_sidecar::key(a.claim.route))
                return fail(*p,Failure::evaluation);
        }
        if (expected != actual || q.declared != actual || q.attempted != actual)
            return fail(*p,Failure::evaluation);
        q.evaluated = true; return true; // polling is idempotent; no latch reset
    }
    bool acquire(PassKey key, size_t index, Lease& out) {
        out = {};
        auto* p = parent(key.parent); if (!p || !healthy(*p)) return false;
        auto* s = pass(*p,key); if (!s) return false;
        if (index >= s->np) return fail(*p,Failure::bounds);
        auto& q = s->plans[index];
        if (!q.evaluated || q.read || s->final || p->lease_serial == UINT64_MAX) return false;
        q.lease = ++p->lease_serial; q.read = true; ++p->readers;
        out = {key,index,q.lease}; return true;
    }
    // Re-check at the actual consumption boundary: a later failing chunk
    // revokes authorization even while the old lease still pins scratch.
    bool authorized(Lease lease) {
        auto* p = parent(lease.pass.parent);
        if (!p || !healthy(*p)) return false;
        auto* s = pass(*p,lease.pass);
        return s && lease.plan < s->np && lease.serial && s->plans[lease.plan].lease == lease.serial;
    }
    bool release(Lease lease) {
        auto* p = parent(lease.pass.parent); if (!p) return false;
        auto* s = pass(*p,lease.pass); if (!s) return false;
        if (lease.plan >= s->np) return fail(*p,Failure::bounds);
        auto& q = s->plans[lease.plan];
        if (!lease.serial || q.lease != lease.serial) return fail(*p,Failure::replay);
        q.lease = 0; --p->readers; return true; // drain allowed after failure
    }
    bool event(Identity id, uint32_t rank, bool acquire) {
        auto* p = parent(id); if (!p) return false;
        if (rank >= budget_.ranks) return fail(*p,Failure::bounds);
        auto& state = p->rank_events[rank];
        if (acquire) {
            if (!healthy(*p) || p->closed) return false;
            if (state) return fail(*p,Failure::replay);
            state = 1; ++p->events;
        } else {
            if (state != 1) return fail(*p,Failure::replay);
            state = 2; --p->events;
        }
        return true;
    }
    bool finalize(PassKey key) {
        auto* p = parent(key.parent); if (!p || !healthy(*p)) return false;
        auto* s = pass(*p,key); if (!s) return false;
        for (size_t i=0; i<s->np; ++i) if (!evaluate(key,i)) {
            if (healthy(*p)) return fail(*p,Failure::evaluation); // terminal union cannot remain pending
            return false;
        }
        s->final = true; return true;
    }
    bool close(Identity id) {
        auto* p = parent(id); if (!p || !healthy(*p)) return false;
        // A started invocation with no immutable handoff evidence cannot be
        // retired as successful merely because publication remained silent.
        for (uint64_t n=1; n<=p->invocation; ++n) {
            bool found = false;
            for (size_t i=0; i<p->used; ++i) if (p->passes[i].key.invocation == n) found = true;
            if (!found) return fail(*p,Failure::evaluation);
        }
        p->closed = true; return true;
    }
    bool retire(Identity id) {
        auto* p = parent(id); if (!p) return false;
        if (!healthy(*p) || !p->closed || p->readers || p->events) return false;
        for (size_t i=0; i<p->used; ++i) if (!p->passes[i].final) return false;
        p->live = false; return true;
    }
    void fault() {
        for (auto& p : parents_) if (p.live) fail(p,Failure::evaluation);
    }
    bool cancel(Identity id) { auto* p = parent(id); return p ? fail(*p,Failure::cancelled) : false; }
    bool failed(Identity id) { auto* p = parent(id); return !p || !healthy(*p); }
    bool live(Identity id) const {
        if (!configured_ || !identity_valid(id)) return false;
        const auto& p = parents_[id.ticket % budget_.parents];
        return p.live && same_identity(p.id,id);
    }
    Evidence evidence(Identity id) { auto* p = parent(id); return p ? p->evidence : Evidence{}; }
};
// The hook owns this through generation teardown. Host capture/gate callers
// must hold mutex; kernels must never dereference this host-only pointer.
struct HostState { std::mutex mutex; Arena arena; };
}} // namespace r3::route_sidecar
