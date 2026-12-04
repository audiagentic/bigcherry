// Qwen4-specific host cells of existing RUM19 F3 sidecar. Not a wire test.
#include "route_sidecar_state.h"
#include "admission_ledger.h"
#include <cstdio>
#include <cstdlib>
#include <numeric>
using namespace r3::route_sidecar;
static unsigned checks=0;
static void check(bool ok,const char* label) {
    ++checks;
    if(!ok) { std::fprintf(stderr,"FAIL %s\n",label); std::exit(1); }
}
struct Fixture {
    Binding binding;
    std::vector<Chunk> chunks;
};
static Fixture make(Identity id,Context c,unsigned base,unsigned rows,bool empty) {
    constexpr unsigned experts=256,top=8;
    std::vector<int32_t> owner(experts), ids(rows*top);
    std::vector<uint16_t> weights(rows*top);
    for(unsigned e=0;e<experts;++e) owner[e]=(e%4==0)?-1:(empty?0:int(e%2));
    for(unsigned t=0;t<rows;++t) for(unsigned k=0;k<top;++k) {
        auto i=t*top+k;
        ids[i]=int((t*17+k*31+c.layer*7+base*3)%experts);
        weights[i]=i%11==0?0:uint16_t(0x3d00+i%127);
    }
    auto s=derive(id,base,rows,top,ids,weights,owner,2);
    check(s.valid&&s.helpers.size()==2,"valid native snapshot");
    std::vector<std::vector<Entry>> oracle(2);
    for(unsigned t=0;t<rows;++t) for(unsigned k=0;k<top;++k) {
        auto i=t*top+k; int h=owner[ids[i]];
        if(h>=0) oracle[h].push_back({base+t,k,ids[i],weights[i]});
    }
    std::vector<Plan> plans;
    for(unsigned h=0;h<2;++h) {
        check(s.helpers[h].routes==oracle[h],"independent owner oracle");
        if(oracle[h].empty()) continue;
        for(unsigned t=0,index=0;t<rows;++index) {
            unsigned n=std::min(rows-t,64u);
            plans.push_back({h,index,base+t,n,0,index%2,1000+100*h+index});
            t+=n;
        }
    }
    Binding b(s,c,plans);
    check(b.valid(),"bound pass");
    std::vector<Chunk> chunks;
    for(auto& plan:plans) {
        ClaimLog log(b,plan);
        uint64_t count=0;
        for(auto& entry:oracle[plan.helper])
            if(entry.token>=plan.row_base&&entry.token<plan.row_base+plan.extent) {
                check(log.append({entry,plan.helper,Outcome::accepted}),"claim fits");
                ++count;
            }
        log.seal(count,true); chunks.push_back(log.snapshot());
    }
    return {b,chunks};
}
static bool good(const Fixture& f,const std::vector<Chunk>& c) {
    auto e=evaluate(f.binding,c,Mode::final_union,{false,false,false},3);
    return e.report.authorized&&e.verdict.complete()&&!e.refused;
}
// Exercise the merged RUM19 owner, not a Qwen4-specific retirement path.
static Budget qwen4_budget() {
    // Bounded diagnostic cells only, not a serving reservation formula.
    return {2,8,8,129*8,6,129*8,2,41,2,129,8};
}
static PassKey freeze_cell(Arena& arena,const Fixture& f,uint64_t invocation) {
    auto& b=f.binding;
    PassKey k{b.sidecar().identity,invocation,b.context(),b.sidecar().row_base,b.sidecar().extent};
    check(arena.freeze(k,b),"native arena freezes expected routes");
    return k;
}
static void seal_cell(Arena& arena,PassKey k,const Fixture& f,bool delayed) {
    for(size_t i=0;i<f.chunks.size();++i) {
        auto c=f.chunks[i];
        for(auto& claim:c.claims) check(arena.append(k,i,claim),"native arena claim");
        if(delayed) c.done=false;
        check(arena.seal(k,i,c),"native arena seals chunk");
        if(delayed) {
            Lease premature;
            check(!arena.evaluate(k,i),"uncompleted scope pending");
            check(!arena.acquire(k,i,premature),"pending scope cannot be consumed");
            check(!arena.failed(k.parent),"pending is not fault");
            check(!arena.observe_done(k,i,c),"pending completion poll");
            c.done=true;
            check(arena.observe_done(k,i,c),"matching completion");
        }
        check(arena.evaluate(k,i),"native exact scope authorizes");
    }
}
static void shared_owner_cells() {
    using Ledger=r3::admission::Ledger;
    Arena arena;
    Ledger ledger(2);
    check(ledger.initialize(1,0),"ledger initialized");
    check(ledger.observe_retirement([&](const StepTicket& t){return arena.retire(identity(t));},
        [&]{return arena.configure(qwen4_budget());}),"ledger owns retirement");
    StepTicket t;
    check(ledger.try_admit(2,&t)==Ledger::Result::Ok,"two-rank parent admitted");
    check(ledger.bind(t.ticket_id,0)&&arena.bind(identity(t)),"parent bound");
    auto id=identity(t);
    Lease held;
    for(unsigned rank:{0u,1u}) {
        auto n=arena.begin_invocation(id,rank);
        check(n!=0,"trunk invocation");
        auto first=make(id,{0,rank,rank},0,128,false);
        auto tail=make(id,{0,rank,rank},128,1,true);
        auto k=freeze_cell(arena,first,n);
        seal_cell(arena,k,first,true);
        if(rank==0) {
            check(arena.acquire(k,0,held),"first scope reader");
            check(arena.authorized(held),"first scope authorized");
        }
        check(arena.finalize(k),"first pass final");
        k=freeze_cell(arena,tail,n);
        seal_cell(arena,k,tail,false);
        check(arena.finalize(k),"tail pass final");
        auto prior=n;
        for(unsigned draft:{0u,1u}) {
            n=arena.begin_invocation(id,rank);
            check(n!=0&&n!=prior,"draft invocation unique");
            prior=n;
            auto f=make(id,{40,rank,rank},0,4,draft==1);
            k=freeze_cell(arena,f,n);
            seal_cell(arena,k,f,false);
            check(arena.finalize(k),"MTP pass final");
        }
        check(arena.event(id,rank,true),"rank event pinned");
    }
    check(arena.close(id)&&ledger.host_complete(t.ticket_id),"parent terminal host complete");
    check(ledger.poll([](const StepTicket&,uint32_t rank){return rank==0?Ledger::Proof::Proven:Ledger::Proof::Pending;}),"one rank proof");
    check(ledger.outstanding()==1&&arena.live(id),"second rank blocks retirement");
    check(ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}),"both rank proofs");
    check(ledger.outstanding()==1&&arena.live(id),"readers and events block retirement");
    check(arena.release(held),"reader drained");
    check(arena.event(id,0,false),"rank0 event drained");
    check(ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}),"retirement poll");
    check(ledger.outstanding()==1,"rank1 event still pinned");
    check(arena.event(id,1,false),"rank1 event drained");
    check(ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}),"ledger retires");
    check(ledger.outstanding()==0&&!arena.live(id),"authoritative retirement");
    // A later speculative invocation with wrong evidence revokes an earlier
    // scoped reader, including the other TP rank. Never retire a failed parent.
    check(ledger.try_admit(2,&t)==Ledger::Result::Ok,"second parent");
    check(ledger.bind(t.ticket_id,1)&&arena.bind(identity(t)),"second parent bind");
    id=identity(t);
    auto f=make(id,{0,0,0},0,4,false);
    auto k=freeze_cell(arena,f,arena.begin_invocation(id,0));
    seal_cell(arena,k,f,false);
    Lease reader;
    check(arena.acquire(k,0,reader)&&arena.authorized(reader),"healthy rank0 lease");
    auto bad=make(id,{40,1,1},0,4,false);
    auto bk=freeze_cell(arena,bad,arena.begin_invocation(id,1));
    auto chunk=bad.chunks.front();
    check(!chunk.claims.empty(),"nonvacuous bad MTP cell");
    for(auto& claim:chunk.claims) check(arena.append(bk,0,claim),"retain rank1 evidence");
    chunk.context.layer=0;
    check(!arena.seal(bk,0,chunk),"wrong layer completion refused");
    check(arena.failed(id)&&!arena.authorized(reader),"parent fault revokes other rank reader");
    check(arena.release(reader),"revoked reader drain");
    check(!arena.finalize(k)&&!arena.close(id),"failed parent cannot complete");
    check(!arena.retire(id),"failed parent cannot retire");
    check(arena.evidence(id).first==Failure::identity,"first fault retained");
    check(!arena.begin_invocation(id,1),"later invocation cannot clear failure");
    ledger.fault();
    check(!ledger.poll([](const StepTicket&,uint32_t){return Ledger::Proof::Proven;}),"faulted ledger refuses late proof");
    check(ledger.outstanding()==1&&arena.live(id),"failed evidence retained");
}

int main() {
    for(unsigned layer:{0u,40u}) for(unsigned rank:{0u,1u})
        for(unsigned rows:{1u,2u,3u,4u,8u,16u,32u,64u,128u,129u})
            for(bool empty:{false,true}) {
                Identity id{9000+rows,3,1};
                auto f=make(id,{layer,rank,0},128,rows,empty);
                check(good(f,f.chunks),"exact union accepted");
                check(!f.chunks.empty()&&!f.chunks[0].claims.empty(),"nonvacuous mutations");
                auto bad=f.chunks; bad.pop_back();
                check(!good(f,bad),"missing chunk refused");
                bad=f.chunks; bad.push_back(bad[0]);
                check(!good(f,bad),"duplicate chunk refused");
                bad=f.chunks; bad[0].context.rank^=1;
                check(!good(f,bad),"other TP rank refused");
                bad=f.chunks; bad[0].context.layer=layer==0?40:0;
                check(!good(f,bad),"trunk/draft mix refused");
                bad=f.chunks; ++bad[0].identity.ticket;
                check(!good(f,bad),"previous speculative ticket refused");
                bad=f.chunks; bad[0].claims[0].route.weight_bits^=1;
                check(!good(f,bad),"weight mutation refused");
                bad=f.chunks; bad[0].claims[0].route.expert=(bad[0].claims[0].route.expert+1)%256;
                check(!good(f,bad),"expert mutation refused");
                bad=f.chunks; bad[0].claims[0].outcome=Outcome::duplicate_cas;
                check(!good(f,bad),"failed claim refused");
            }
    Identity id{135,4,0};
    auto first=make(id,{40,0,0},0,128,false);
    auto tail=make(id,{40,0,0},128,1,false);
    Parent p(id,{first.binding,tail.binding});
    check(p.gate(0,first.chunks,Mode::final_union,{false,false,false},3).report.authorized,"first pass");
    check(!p.deliverable(),"tail still outstanding");
    check(p.gate(1,tail.chunks,Mode::final_union,{false,false,false},3).report.authorized&&p.deliverable(),"129-row union");
    Parent failed(id,{first.binding,tail.binding});
    auto stale=tail.chunks; stale[0].context.rank=1;
    failed.gate(1,stale,Mode::final_union,{false,false,false},3);
    check(failed.failed()&&!failed.deliverable(),"fault latched");
    failed.gate(1,tail.chunks,Mode::final_union,{false,false,false},3);
    check(failed.failed()&&!failed.deliverable(),"no recovery from late success");
    shared_owner_cells();
    std::printf("PASS %u Qwen4 host route and owner checks; no device transport or TP arithmetic\n",checks);
}
