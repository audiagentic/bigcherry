/* Card-free F3-A ownership checks. Real ledger retirement, fake event timing;
 * no native execution, HIP visibility or reader integration is claimed. */
#include "route_sidecar_state.h"
#include "admission_ledger.h"
#include <cstdio>
#include <cstdlib>
#include <new>

static bool forbid_alloc = false;
void* operator new(std::size_t n) {
    if (forbid_alloc) { std::fprintf(stderr,"FAIL serving allocation\n"); std::exit(1); }
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,#x); std::exit(1); } } while (0)
using namespace r3::route_sidecar;
using Ledger = r3::admission::Ledger;
static Budget budget() { return {2,8,8,8,4,8,2,3,1,8,2}; }
static Identity id(uint64_t t=1, uint32_t epoch=1, uint32_t slot=0) { return {t,epoch,slot}; }
static Binding binding(Identity i=id(), Context c={0,0,0}, uint32_t base=0) {
    return Binding(derive(i,base,2,2,{0,0,0,0},{0,0x8000,0x3f80,0x3f00},{0},1),c,
                   {{0,0,base,2,1,0,17}});
}
static PassKey freeze(Arena& a, const Binding& b, bool begin=true) {
    const auto i = b.sidecar().identity;
    const auto ordinal = begin ? a.begin_invocation(i,b.context().rank) : a.invocation(i,b.context().rank);
    PassKey key{i,ordinal,b.context(),b.sidecar().row_base,b.sidecar().extent};
    CHECK(a.freeze(key,b)); return key;
}
static Chunk chunk(const Binding& b, size_t count=4) {
    const auto& p = b.plans()[0]; Chunk c;
    c.helper=p.helper; c.index=p.index; c.identity=b.sidecar().identity; c.sequence=p.sequence;
    c.row_base=p.row_base; c.extent=p.extent; c.lane=p.lane; c.ring_slot=p.ring_slot; c.context=b.context();
    c.declared_count=c.attempted=count; c.done=c.sealed=true; return c;
}
static void fill(Arena& a, PassKey key, const Binding& b, size_t count=4) {
    for (size_t j=0; j<count; ++j) CHECK(a.append(key,0,{b.sidecar().helpers[0].routes[j],0}));
    CHECK(a.seal(key,0,chunk(b,count)));
}
static void healthy_lifetime() {
    Arena a; CHECK(a.configure(budget())); CHECK(!a.configure(budget())); CHECK(a.bind(id()));
    auto b=binding(); auto k=freeze(a,b); fill(a,k,b);
    CHECK(a.evaluate(k,0)); CHECK(a.evaluate(k,0));
    Lease l; CHECK(a.acquire(k,0,l)); Lease again; CHECK(!a.acquire(k,0,again));
    CHECK(a.authorized(l)); CHECK(a.event(id(),0,true)); CHECK(a.finalize(k)); CHECK(a.close(id()));
    CHECK(!a.retire(id())); CHECK(a.event(id(),0,false)); CHECK(!a.retire(id()));
    CHECK(a.release(l)); CHECK(a.retire(id())); CHECK(!a.live(id()));
    CHECK(!a.bind(id())); CHECK(a.bind(id(3))); CHECK(!a.release(l));
}
static void alias_and_poison() {
    Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id()));
    auto b=binding(); auto k=freeze(a,b); fill(a,k,b); CHECK(a.evaluate(k,0));
    Lease l; CHECK(a.acquire(k,0,l));
    // Identical layer/range under a later history/draft invocation is distinct.
    auto next=freeze(a,b); CHECK(next.invocation != k.invocation);
    fill(a,next,b,3); CHECK(!a.evaluate(next,0));
    CHECK(a.failed(id())); CHECK(!a.authorized(l)); CHECK(!a.evaluate(k,0)); CHECK(!a.finalize(k));
    Lease refused; CHECK(!a.acquire(k,0,refused)); CHECK(a.release(l)); CHECK(!a.close(id())); CHECK(!a.retire(id()));
    auto e=a.evidence(id()); CHECK(e.first==Failure::evaluation); CHECK(e.attempt_total==7);
    CHECK(!a.bind(id(3))); CHECK(a.live(id())); CHECK(a.evidence(id()).first==Failure::evaluation);
}
static void omissions_and_mutations() {
    for (size_t omitted=0; omitted<4; ++omitted) {
        Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id())); auto b=binding(); auto k=freeze(a,b);
        for (size_t j=0;j<4;++j) if (j!=omitted) CHECK(a.append(k,0,{b.sidecar().helpers[0].routes[j],0}));
        CHECK(a.seal(k,0,chunk(b,3))); CHECK(!a.evaluate(k,0)); CHECK(a.failed(id()));
    }
    for (unsigned mutation=0; mutation<7; ++mutation) {
        Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id())); auto b=binding(); auto k=freeze(a,b);
        for (size_t j=0;j<4;++j) {
            Claim c{b.sidecar().helpers[0].routes[j],0};
            if (j==3) switch(mutation) {
                case 0:c.route.weight_bits^=1;break; case 1:c.route.expert++;break;
                case 2:c.helper++;break; case 3:c.route=b.sidecar().helpers[0].routes[0];break;
                case 4:c.outcome=Outcome::duplicate_cas;break;
                case 5:c.route.token=UINT32_MAX;break; case 6:c.route.slot=99;break;
            }
            CHECK(a.append(k,0,c));
        }
        CHECK(a.seal(k,0,chunk(b))); CHECK(!a.evaluate(k,0)); CHECK(a.failed(id()));
    }
    for (unsigned mutation=0;mutation<9;++mutation) {
        Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id())); auto b=binding(); auto k=freeze(a,b);
        for (auto r:b.sidecar().helpers[0].routes) CHECK(a.append(k,0,{r,0}));
        auto c=chunk(b);
        switch(mutation) {
            case 0:c.identity.ticket++;break; case 1:c.identity.epoch++;break;
            case 2:c.identity.generation_slot++;break; case 3:c.context.layer++;break;
            case 4:c.context.rank++;break; case 5:c.context.consumer++;break;
            case 6:c.sequence++;break; case 7:c.ring_slot++;break; case 8:c.lane++;break;
        }
        CHECK(!a.seal(k,0,c)); CHECK(a.failed(id())); CHECK(!a.evaluate(k,0));
    }
}
static void bounds_replay_cancel() {
    for (unsigned which=0;which<4;++which) {
        Arena a; auto cap=budget();
        if (which==0) cap.passes=1;
        if (which==1) cap.invocations=1;
        if (which==2) cap.routes=3;
        if (which==3) cap.plans=1;
        CHECK(a.configure(cap)); CHECK(a.bind(id())); auto b=binding();
        if (which==2) { auto n=a.begin_invocation(id(),0); CHECK(!a.freeze({id(),n,{0,0,0},0,2},b)); }
        else {
            auto k=freeze(a,b);
            if (which==0) { auto n=a.begin_invocation(id(),0); CHECK(!a.freeze({id(),n,{0,0,0},0,2},b)); }
            if (which==1) CHECK(!a.begin_invocation(id(),0));
            if (which==3) CHECK(!a.freeze(k,b));
        }
        CHECK(a.failed(id()));
    }
    Arena a; auto cap=budget(); cap.attempts=3; CHECK(a.configure(cap)); CHECK(a.bind(id()));
    auto b=binding(); auto k=freeze(a,b);
    for (size_t j=0;j<3;++j) CHECK(a.append(k,0,{b.sidecar().helpers[0].routes[j],0}));
    CHECK(!a.append(k,0,{b.sidecar().helpers[0].routes[3],0}));
    CHECK(!a.append(k,0,{b.sidecar().helpers[0].routes[3],0,Outcome::duplicate_cas}));
    CHECK(a.evidence(id()).attempt_total==5); CHECK(a.evidence(id()).overflow_total==2);
    CHECK(!a.evaluate(k,0)); CHECK(!a.cancel(id())); CHECK(!a.retire(id()));
    CHECK(a.evidence(id()).first==Failure::overflow);
    Arena fresh; CHECK(fresh.configure(budget())); CHECK(fresh.bind(id(1,2,1)));
    CHECK(!fresh.live(id())); CHECK(!fresh.failed(id(1,2,1)));
    Arena cancelled; CHECK(cancelled.configure(budget())); CHECK(cancelled.bind(id()));
    CHECK(!cancelled.cancel(id())); CHECK(!cancelled.begin_invocation(id(),0)); CHECK(!cancelled.retire(id()));
    CHECK(cancelled.evidence(id()).first==Failure::cancelled);
    Arena absent; CHECK(absent.configure(budget())); CHECK(absent.bind(id()));
    CHECK(absent.begin_invocation(id(),0)); CHECK(!absent.close(id())); CHECK(!absent.retire(id()));
    Arena invalid; cap=budget(); cap.parents=SIZE_MAX; CHECK(!invalid.configure(cap));
    cap=budget(); cap.invocations=0; CHECK(!invalid.configure(cap));
}
static void immutable_and_no_allocation() {
    Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id())); auto b=binding();
    auto k=freeze(a,b); auto c=chunk(b); auto routes=b.sidecar().helpers[0].routes;
    // Destroy caller binding after copying. Stored expectations must survive.
    b=binding(id(2));
    forbid_alloc=true;
    for (auto r:routes) CHECK(a.append(k,0,{r,0}));
    CHECK(a.seal(k,0,c)); CHECK(a.evaluate(k,0));
    Lease l; CHECK(a.acquire(k,0,l)); CHECK(a.release(l)); CHECK(a.finalize(k));
    CHECK(a.close(id())); CHECK(a.retire(id()));
    forbid_alloc=false;
}
static void split_empty_and_final() {
    auto cap=budget(); cap.helpers=2;
    const auto b=Binding(derive(id(),2,2,2,{0,1,0,1},{0,0x8000,0x3f80,0x3f00},{0,1},2),
                         {1,0,1},{{0,0,2,2,0,0,10},{1,0,2,2,1,1,11}});
    CHECK(b.valid()); Arena a; CHECK(a.configure(cap)); CHECK(a.bind(id())); auto k=freeze(a,b);
    for (size_t i=0;i<2;++i) {
        for (auto r:b.sidecar().helpers[i].routes) CHECK(a.append(k,i,{r,uint32_t(i)}));
        auto c=chunk(b,2); const auto& p=b.plans()[i];
        c.helper=p.helper; c.sequence=p.sequence; c.lane=p.lane; c.ring_slot=p.ring_slot;
        CHECK(a.seal(k,i,c)); CHECK(a.evaluate(k,i));
    }
    CHECK(a.finalize(k)); CHECK(a.close(id())); CHECK(a.retire(id()));
    const auto empty=Binding(derive(id(),0,2,2,{0,0,0,0},{0,0,0,0},{-1},1),{0,0,0},{});
    Arena silent; CHECK(silent.configure(budget())); CHECK(silent.bind(id())); auto e=freeze(silent,empty);
    CHECK(silent.finalize(e)); CHECK(silent.close(id())); CHECK(silent.retire(id()));
    Arena missing; CHECK(missing.configure(budget())); CHECK(missing.bind(id())); auto full=binding();
    auto m=freeze(missing,full); CHECK(!missing.finalize(m)); CHECK(missing.failed(id()));
    for (auto r:full.sidecar().helpers[0].routes) CHECK(!missing.append(m,0,{r,0}));
    CHECK(missing.retained_attempts(m)==4); CHECK(!missing.seal(m,0,chunk(full)));
    CHECK(!missing.evaluate(m,0)); CHECK(!missing.finalize(m));
}
static void reordered_binding_and_events() {
    Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id(2))); CHECK(a.bind(id(1)));
    CHECK(a.event(id(),0,true)); CHECK(a.event(id(),0,false));
    CHECK(!a.event(id(),0,false)); CHECK(a.failed(id())); CHECK(!a.retire(id()));
}
static void global_fault() {
    Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id())); CHECK(a.bind(id(2)));
    auto b=binding(); auto k=freeze(a,b); fill(a,k,b); CHECK(a.evaluate(k,0));
    Lease l; CHECK(a.acquire(k,0,l)); a.fault();
    CHECK(a.failed(id())); CHECK(a.failed(id(2))); CHECK(!a.authorized(l));
    CHECK(a.release(l)); CHECK(!a.retire(id())); CHECK(a.live(id()));
}
static void exact_budget() {
    Arena a; auto cap=budget(); cap.routes=4; cap.attempts=4; cap.plans=1; cap.passes=1;
    CHECK(a.configure(cap)); CHECK(a.bind(id())); auto b=binding(); auto k=freeze(a,b);
    fill(a,k,b); CHECK(a.finalize(k)); CHECK(a.close(id())); CHECK(a.retire(id()));
}
static void delayed_and_identity() {
    Arena a; CHECK(a.configure(budget())); CHECK(a.bind(id())); auto b=binding(); auto k=freeze(a,b);
    for (auto r:b.sidecar().helpers[0].routes) CHECK(a.append(k,0,{r,0}));
    auto c=chunk(b); c.done=false; CHECK(a.seal(k,0,c)); CHECK(!a.evaluate(k,0));
    Lease l; CHECK(!a.acquire(k,0,l)); CHECK(!a.failed(id())); CHECK(!a.observe_done(k,0,c));
    c.done=true; CHECK(a.observe_done(k,0,c)); CHECK(a.observe_done(k,0,c));
    CHECK(a.evaluate(k,0)); CHECK(a.acquire(k,0,l));
    auto stale=k; stale.parent.epoch++; CHECK(!a.evaluate(stale,0)); CHECK(a.failed(id()));
    CHECK(a.release(l)); CHECK(!a.evaluate(k,0));
    Arena retained; CHECK(retained.configure(budget())); CHECK(retained.bind(id())); auto next=freeze(retained,b);
    CHECK(retained.append(next,0,{b.sidecar().helpers[0].routes[0],0,Outcome::duplicate_cas}));
    CHECK(retained.seal(next,0,chunk(b,1))); CHECK(!retained.evaluate(next,0));
    CHECK(retained.retained_attempts(next)==1);
    Claim out; CHECK(retained.attempt_at(next,0,out)); CHECK(out.outcome==Outcome::duplicate_cas);
}
static void authoritative_retirement() {
    Ledger ledger(2); Arena a;
    CHECK(ledger.initialize(1,0));
    CHECK(ledger.observe_retirement([&](const StepTicket& t){return a.retire(identity(t));},
                                    [&]{return a.configure(budget());}));
    StepTicket t; CHECK(ledger.try_admit(1,&t)==Ledger::Result::Ok);
    CHECK(ledger.reserved(t)); auto wrong=t; wrong.placement_epoch++; CHECK(!ledger.reserved(wrong));
    CHECK(ledger.bind(t.ticket_id,0)); CHECK(a.bind(identity(t)));
    auto b=binding(); auto k=freeze(a,b); fill(a,k,b); CHECK(a.evaluate(k,0));
    Lease l; CHECK(a.acquire(k,0,l)); CHECK(a.event(id(),0,true));
    CHECK(a.finalize(k)); CHECK(a.close(id())); CHECK(ledger.host_complete(t.ticket_id));
    CHECK(ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}));
    CHECK(ledger.outstanding()==1); CHECK(a.live(id()));
    CHECK(a.release(l)); CHECK(ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}));
    CHECK(ledger.outstanding()==1); CHECK(a.event(id(),0,false));
    CHECK(ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}));
    CHECK(ledger.outstanding()==0); CHECK(!a.live(id()));
    CHECK(!ledger.observe_retirement([](const StepTicket&){return true;},[]{return true;}));
    CHECK(ledger.try_admit(1,&t)==Ledger::Result::Ok); CHECK(ledger.bind(t.ticket_id,1));
    ledger.fault(); CHECK(!ledger.valid(t,0)); CHECK(ledger.host_complete(t.ticket_id));
    CHECK(ledger.outstanding()==1); CHECK(!ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}));
    Ledger faulted(1); bool allow_retire=false;
    CHECK(faulted.initialize(1,0));
    CHECK(faulted.observe_retirement([&](const StepTicket&){return allow_retire;},[]{return true;}));
    CHECK(faulted.try_admit(1,&t)==Ledger::Result::Ok); CHECK(faulted.bind(t.ticket_id,0));
    CHECK(faulted.host_complete(t.ticket_id));
    CHECK(faulted.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}));
    CHECK(faulted.outstanding()==1); faulted.fault(); allow_retire=true;
    CHECK(faulted.host_complete(t.ticket_id)); CHECK(faulted.outstanding()==1);

}
int main() {
    healthy_lifetime(); alias_and_poison(); omissions_and_mutations(); bounds_replay_cancel();
    immutable_and_no_allocation(); split_empty_and_final(); reordered_binding_and_events(); global_fault(); exact_budget(); delayed_and_identity(); authoritative_retirement();
    std::printf("route sidecar state: %u checks passed\n",checks);
}
