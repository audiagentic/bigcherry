#include "mailbox_claim_log.h"
#include "route_sidecar_state.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <filesystem>
#include <fstream>
#include <sstream>
using namespace r3;
static int checks=0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); std::exit(1); } } while(0)
struct Fixture {
    route_snapshot::Parent parent[1]{};
    route_snapshot::Pass passes[2]{};
    route_snapshot::Cell cells[12]{};
    route_snapshot::Publication pubs[4]{};
    route_snapshot::Storage snapshot{parent,passes,cells,pubs,1,2,6,2,10,2,2,1,4,2,8};
    mailbox_claim::Sweep sweeps[2]{};
    mailbox_claim::Envelope envelopes[4]{};
    mailbox_claim::Attempt attempts[16]{};
    uint32_t seen[12]{},faults[1]{};
    mailbox_claim::Storage log{sweeps,envelopes,attempts,seen,faults,8};
    StepTicket ticket{};
    size_t index=0;
    std::vector<moe_shm::Route> routes[2];
    mailbox_claim::Envelope inputs[2]{};
    Fixture(bool nonconsumer=false,bool empty=false) {
        ticket.ticket_id=1; ticket.placement_epoch=7;
        int32_t ids[6]{10,11,12,10,11,12},map[3]{0,1,2};
        uint16_t weights[6]{0,0x8000,0x3f80,0x3f00,0x4000,0x4040};
        uint8_t owners[2]{1,uint8_t(empty ? 0:2)};
        CHECK(route_snapshot::begin(snapshot,ticket,1));
        CHECK(route_snapshot::capture(snapshot,ticket,nonconsumer ? 1:0,0,0,4,3,2,
            ids,weights,10,3,3,map,owners,1,index));
        route_snapshot::Publication p[2]{};
        if (!nonconsumer) {
            p[0]={3,100,200,2,0,16,2};
            if (!empty) p[1]={4,300,400,3,1,16,2};
        }
        CHECK(route_snapshot::bind(snapshot,index,p));
        for (uint32_t h=0;h<2;++h) {
            auto& e=inputs[h]; e.published=p[h].sequence ? 2:0; e.route_capacity=6;
            e.sequence=p[h].sequence; e.lane=p[h].lane;
            auto& q=e.request;
            if (!e.published) continue;
            q.sequence=p[h].sequence; q.placement_epoch=7; q.generation_slot=0;
            q.layer=0; q.slot=h*2; q.world=2; q.rows=3; q.hidden=8;
            q.route_count=2; q.route_offset=p[h].route_offset; q.result_offset=p[h].result_offset;
            q.result_stride=16; q.helper=h; q.lane=p[h].lane; q.lane_slot=p[h].ring_slot;
            q.row_base=4; q.consumer=0;
            for (size_t c=0;c<6;++c) {
                const auto& cell=cells[c];
                if (cell.helper==int(h)) routes[h].push_back({int32_t(cell.token-4),cell.expert,cell.weight_bits,uint16_t(cell.slot)});
            }
        }
        // Source arrays were stack-local: no mutable source survives capture.
    }
    void begin() { CHECK(mailbox_claim::begin(log,snapshot,index,ticket,3,2)); }
    void envelopes_begin() {
        begin();
        for (uint32_t h=0;h<2;++h) mailbox_claim::envelope(log,snapshot,index,h,inputs[h]);
    }
    void record(int omit=-1,int fail_cas=-1) {
        int ordinal=0;
        for (uint32_t h=0;h<2;++h) for (size_t j=0;j<routes[h].size();++j,++ordinal) {
            if (ordinal==omit) continue;
            auto* a=mailbox_claim::record(log,snapshot,index,h,j,routes[h][j]);
            if (a) { CHECK(a->recorded); CHECK(!a->cas); a->cas=ordinal!=fail_cas; }
        }
    }
    bool finish() { return mailbox_claim::finalize(log,snapshot,index); }
};
int main() {
    size_t a,b,c;
    CHECK(mailbox_claim::bytes(1,2,2,8,a,b,c)); CHECK(c==16*sizeof(mailbox_claim::Attempt));
    CHECK(!mailbox_claim::bytes(SIZE_MAX,2,2,8,a,b,c));
    CHECK(!mailbox_claim::bytes(1,2,2,0,a,b,c));
    {
        Fixture f; f.envelopes_begin(); f.record(); CHECK(f.finish());
        CHECK(f.sweeps[0].sealed && f.sweeps[0].authorized); CHECK(!f.parent[0].fault);
        CHECK(f.attempts[0].route.weight_bf16==0); CHECK(f.attempts[2].route.weight_bf16==0x8000);
        CHECK(!f.finish()); CHECK(f.parent[0].fault); CHECK(!f.sweeps[0].authorized);
    }
    for (bool nonconsumer:{false,true}) {
        Fixture f(nonconsumer,true); f.envelopes_begin(); f.record(); CHECK(f.finish());
    }
    {
        const route_snapshot::Cell c{10,0,1,4,0,0x8000};
        moe_shm::Route r{0,0,0x8000,0};
        CHECK(mailbox_claim::exact(c,r,1,4));
        CHECK(!mailbox_claim::exact(c,r,0,4));
        CHECK(!mailbox_claim::exact(c,r,1,3));
        ++r.slot; CHECK(!mailbox_claim::exact(c,r,1,4));
    }
    // Every individual omission, and each failed CAS, must survive in evidence
    // and reject the complete union after all other blocks have finished.
    for (int n=0;n<4;++n) {
        Fixture f; f.envelopes_begin(); f.record(n); CHECK(!f.finish()); CHECK(f.parent[0].fault);
        Fixture g; g.envelopes_begin(); g.record(-1,n); CHECK(!g.finish());
        CHECK(g.attempts[n].recorded); CHECK(!g.attempts[n].cas);
    }
    for (int field=0;field<7;++field) {
        Fixture f;
        auto& r=f.routes[0][0];
        if(field==0) r.token=1;
        if(field==1) r.slot=1;
        if(field==2) r.expert=1;
        if(field==3) r.weight_bf16=0x8000;
        if(field==4) r.token=-1;
        if(field==5) r.slot=2;
        if(field==6) std::swap(f.routes[0],f.routes[1]);
        f.envelopes_begin(); f.record(); CHECK(!f.finish()); CHECK(f.parent[0].fault);
    }
    for (int field=0;field<21;++field) {
        Fixture f;
        auto& e=f.inputs[0]; auto& q=e.request;
        if(field==0) e.published=0;
        if(field==1) { ++e.sequence; ++q.sequence; }
        if(field==2) ++e.lane;
        if(field==3) ++q.sequence;
        if(field==4) ++q.placement_epoch;
        if(field==5) ++q.generation_slot;
        if(field==6) --q.route_count;
        if(field==7) ++q.route_count;
        if(field==8) ++q.route_offset;
        if(field==9) ++q.result_offset;
        if(field==10) ++q.result_stride;
        if(field==11) ++q.helper;
        if(field==12) ++q.lane;
        if(field==13) ++q.lane_slot;
        if(field==14) ++q.layer;
        if(field==15) ++q.rows;
        if(field==16) ++q.hidden;
        if(field==17) ++q.row_base;
        if(field==18) ++q.consumer;
        if(field==19) ++q.slot;
        if(field==20) ++q.world;
        f.envelopes_begin(); CHECK(f.sweeps[0].fault); f.record(); CHECK(!f.finish());
        CHECK(f.envelopes[0].request.route_count==q.route_count); CHECK(f.parent[0].fault);
    }
    {
        Fixture f; f.routes[0][1]=f.routes[0][0]; f.envelopes_begin(); f.record();
        CHECK(!f.finish()); // duplicate even if both CAS outcomes are forged true
    }
    {
        Fixture f; f.log.attempt_capacity=3; f.envelopes_begin(); f.record();
        CHECK(f.sweeps[0].total==4); CHECK(f.sweeps[0].retained==3); CHECK(f.sweeps[0].overflow==1);
        CHECK(!f.finish()); CHECK(f.parent[0].fault);
        CHECK(!route_snapshot::begin(f.snapshot,f.ticket,2));
    }
    {
        Fixture f; f.inputs[0].request.route_count=UINT32_MAX;
        f.envelopes_begin(); f.record(); CHECK(f.envelopes[0].addressable==6);
        CHECK(f.sweeps[0].total==uint64_t(UINT32_MAX)+2); CHECK(!f.finish());
    }
    {
        Fixture f; f.envelopes_begin(); f.record(); CHECK(f.finish());
        const auto retained=f.attempts[0].route;
        CHECK(!mailbox_claim::begin(f.log,f.snapshot,0,f.ticket,3,2));
        CHECK(!f.finish()); CHECK(f.attempts[0].route.weight_bf16==retained.weight_bf16);
    }
    for(int field=0;field<5;++field) {
        Fixture f;
        if(field==0) ++f.ticket.ticket_id;
        if(field==1) ++f.ticket.placement_epoch;
        if(field==2) ++f.ticket.generation_slot;
        if(field==3) ++f.parent[0].invocation;
        if(field==4) f.passes[0].bound=false;
        CHECK(!mailbox_claim::begin(f.log,f.snapshot,0,f.ticket,3,2));
        for(uint32_t h=0;h<2;++h) mailbox_claim::envelope(f.log,f.snapshot,0,h,f.inputs[h]);
        f.record(); CHECK(!f.finish()); CHECK(f.parent[0].fault);
    }
    {
        Fixture f; f.envelopes_begin(); f.record(); CHECK(f.finish());
        f.ticket.ticket_id=2;
        CHECK(route_snapshot::begin(f.snapshot,f.ticket,1));
        // Reusing a retired healthy physical slot requires a NEW identity.
        // The production publication overwrites that slot's snapshot first.
        f.passes[0].ticket=f.ticket; f.passes[0].invocation=1;
        f.parent[0].used=1;
        CHECK(mailbox_claim::begin(f.log,f.snapshot,0,f.ticket,3,2));
    }
    {
        Fixture f; f.envelopes_begin(); f.record();
        CHECK(!mailbox_claim::begin(f.log,f.snapshot,0,f.ticket,3,2));
        CHECK(f.sweeps[0].replay); CHECK(f.attempts[0].recorded);
        CHECK(!f.finish());
    }
    {
        moe_shm::Request source{}; source.sequence=9; source.placement_epoch=7;
        source.route_count=2; source.route_offset=100; source.helper=1;
        source.status=-1; source.completion_sequence=19; source.trace[0]=23;
        const auto copy=mailbox_completion::claim_envelope(source);
        source.route_count=0;
        CHECK(copy.sequence==9 && copy.placement_epoch==7 && copy.route_count==2);
        CHECK(copy.route_offset==100 && copy.helper==1);
        CHECK(copy.status==0 && copy.completion_sequence==0 && copy.trace[0]==0);
    }
    // Actual launch integration guards: removing/reordering a production gate
    // must fail even when the header boundary routines still pass.
    {
        const auto dir=std::filesystem::path(__FILE__).parent_path();
        auto read=[&](const char* file) {
            std::ifstream input(dir/file); CHECK(input.good());
            std::ostringstream text; text<<input.rdbuf(); return text.str();
        };
        const auto hip=read("moe_mailbox_ops.hip");
        for (const char* entry:{"int launch_maps(","int inject_launch("}) {
            size_t start=hip.find(entry); CHECK(start!=std::string::npos);
            const auto body=hip.substr(start,hip.find("\n}\n",start)-start);
            size_t pos=0;
            for(const char* kernel:{"hipLaunchKernelGGL(mailbox_claim_begin_kernel",
                    "hipLaunchKernelGGL(mailbox_route_mark_kernel",
                    "hipLaunchKernelGGL(mailbox_claim_finalize_kernel",
                    "hipLaunchKernelGGL(mailbox_add_wait_kernel"}) {
                const auto next=body.find(kernel,pos); CHECK(next!=std::string::npos); pos=next+1;
            }
        }
        auto mark=hip.substr(hip.find("__global__ void mailbox_route_mark_kernel("));
        mark=mark.substr(0,mark.find("__global__ void mailbox_claim_finalize_kernel("));
        CHECK(mark.find("r3::mailbox_claim::record(")<mark.find("atomicCAS("));
        CHECK(mark.find("attempt->cas=won")!=std::string::npos);
        CHECK(mark.find("if (!attempt || r.token<0")!=std::string::npos);
        CHECK(mark.find("r.weight_bf16 != ew[")==std::string::npos);
        CHECK(hip.find("__hip_atomic_store(log.faults+")!=std::string::npos);
        CHECK(hip.find("*snapshot.current=snapshot_index")!=std::string::npos);
        const auto hook=read("moe_remote_hook.cpp");
        CHECK(hook.find("budget.helpers,budget.attempts,cs,ce,ca")!=std::string::npos);
        CHECK(hook.find("r3::mailbox_claim::latch_failure(rank.claims,rank.snapshot.parent_capacity,g.route_state.arena)")!=std::string::npos);
        CHECK(hook.find("if (claim_fault || helper_faulted(g))")!=std::string::npos);
    }
    {
        Fixture f; f.envelopes_begin();
        // Simulate independent blocks completing in reverse/interleaved order.
        for (int h=1;h>=0;--h) for (int j=1;j>=0;--j) {
            auto* a=mailbox_claim::record(f.log,f.snapshot,0,h,j,f.routes[h][j]);
            CHECK(a && a->recorded); a->cas=true;
        }
        CHECK(f.finish());
        CHECK(route_snapshot::begin(f.snapshot,f.ticket,2));
        int32_t ids[6]{10,11,12,10,11,12},map[3]{0,1,2};
        uint16_t weights[6]{0,0x8000,0x3f80,0x3f00,0x4000,0x4040};
        uint8_t owners[2]{1,2};
        CHECK(route_snapshot::capture(f.snapshot,f.ticket,0,0,0,7,3,2,ids,weights,10,3,3,map,owners,1,f.index));
        CHECK(f.index==1); CHECK(route_snapshot::bind(f.snapshot,f.index,f.pubs));
        f.inputs[0].request.row_base=f.inputs[1].request.row_base=7;
        f.envelopes_begin(); f.record(-1,3); CHECK(!f.finish());
        CHECK(f.sweeps[0].sealed); CHECK(f.attempts[0].recorded); // earlier evidence retained
        CHECK(f.parent[0].fault); CHECK(!f.finish());
        CHECK(!route_snapshot::begin(f.snapshot,f.ticket,3));
    }
    {
        Fixture f; f.envelopes_begin();
        CHECK(!f.finish()); // finalization cannot run ahead of any block's stores
        f.record(); CHECK(!f.finish()); CHECK(f.parent[0].fault);
    }
    for (uint32_t rows:{1u,129u}) for (int fault=0;fault<3;++fault) {
        const route_sidecar::Budget budget{1,2,1,size_t(rows)*8,2,size_t(rows)*8,2,1,2,rows,8};
        std::vector<route_snapshot::Parent> parents(budget.parents);
        std::vector<route_snapshot::Pass> passes(budget.passes);
        std::vector<route_snapshot::Cell> cells(budget.routes);
        std::vector<route_snapshot::Publication> pubs(budget.helpers);
        route_snapshot::Storage snap{parents.data(),passes.data(),cells.data(),pubs.data(),
            budget.parents,budget.passes,budget.routes,budget.helpers,rows,8,2,1,2,2,8};
        StepTicket ticket{}; ticket.ticket_id=1; ticket.placement_epoch=7;
        std::vector<int32_t> ids(budget.routes); std::vector<uint16_t> weights(budget.routes);
        auto bits=[](size_t n) { return uint16_t(n%5==0 ? 0x8000 : n%3==0 ? 0:0x3f80); };
        for(size_t n=0;n<budget.routes;++n) { ids[n]=n%4; weights[n]=bits(n); }
        int32_t map[4]{0,1,2,3}; uint8_t owner[2]{5,10}; size_t index=0;
        CHECK(route_snapshot::begin(snap,ticket,1));
        CHECK(route_snapshot::capture(snap,ticket,0,0,0,0,rows,8,ids.data(),weights.data(),0,4,4,map,owner,1,index));
        route_snapshot::Publication plans[2]{{1,100,200,0,0,16,rows*4},{2,300,400,1,1,16,rows*4}};
        CHECK(route_snapshot::bind(snap,0,plans));
        for(size_t n=0;n<budget.routes;++n) { ids[n]=-1; weights[n]=0xffff; }
        owner[0]=owner[1]=0; map[0]=-1;
        std::vector<mailbox_claim::Sweep> sweeps(1);
        std::vector<mailbox_claim::Envelope> envelopes(2);
        std::vector<mailbox_claim::Attempt> attempts(budget.attempts);
        std::vector<uint32_t> seen(budget.routes); uint32_t failed=0;
        mailbox_claim::Storage log{sweeps.data(),envelopes.data(),attempts.data(),seen.data(),&failed,budget.attempts};
        CHECK(mailbox_claim::begin(log,snap,0,ticket,rows,8));
        for(uint32_t h=0;h<2;++h) {
            mailbox_claim::Envelope e{}; e.published=1; e.sequence=plans[h].sequence;
            e.lane=h; e.route_capacity=budget.routes;
            auto& q=e.request; q.sequence=e.sequence; q.placement_epoch=7;
            q.slot=h*2; q.world=2; q.rows=rows; q.hidden=8; q.route_count=rows*4;
            q.route_offset=plans[h].route_offset; q.result_offset=plans[h].result_offset;
            q.result_stride=16; q.helper=h; q.lane=h; q.lane_slot=h;
            mailbox_claim::envelope(log,snap,0,h,e);
        }
        const size_t threads=((budget.routes+255)/256)*256;
        // The actual multi-block kernel's partition, in reverse thread order.
        for(size_t thread=threads;thread-->0;) for(uint32_t h=0;h<2;++h)
            for(size_t j=thread;j<rows*4;j+=threads) {
                const size_t flat=j*2+h;
                moe_shm::Route r{int32_t(flat/8),int32_t(flat%4),bits(flat),uint16_t(flat%8)};
                if(fault==1 && flat==budget.routes-1) continue;
                auto* a=mailbox_claim::record(log,snap,0,h,j,r); CHECK(a && a->recorded);
                a->cas=!(fault==2 && flat==budget.routes-1);
            }
        CHECK(mailbox_claim::finalize(log,snap,0)==(fault==0));
        CHECK(parents[0].fault==(fault!=0));
    }
    // Existing F3-A failure latch revokes a healthy admitted parent and remains
    // failed across a later invocation, irrespective of snapshot/log polling.
    {
        route_sidecar::Arena arena;
        route_sidecar::Budget budget{1,2,2,6,2,8,2,1,2,10,2};
        CHECK(arena.configure(budget)); CHECK(arena.bind({1,7,0}));
        Fixture f;
        CHECK(!mailbox_claim::latch_failure(f.log,1,arena));
        __atomic_store_n(f.faults,1u,__ATOMIC_RELEASE);
        CHECK(mailbox_claim::latch_failure(f.log,1,arena));
        CHECK(arena.failed({1,7,0})); CHECK(!arena.begin_invocation({1,7,0},0));
        CHECK(mailbox_claim::latch_failure(f.log,1,arena));
    }
    std::printf("%d checks passed\n",checks);
}
