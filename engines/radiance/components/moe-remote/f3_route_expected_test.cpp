/* HOST-ONLY CHARACTERIZED decisions plus PROPOSED expected-set protocol. Retained kernels
 * do not call mailbox_route_expected.h; production still has NO completeness
 * check. Serial interleavings below prove decisions, not GPU CAS/order/IPC.
 * Copied-header mutation receipts must name the assertion they turn red. */
#include "mailbox_route_expected.h"
#include <cstdio>
#include <cstdlib>
#include <numeric>
using namespace r3::mailbox_route_expected;
static unsigned checks;
static void check(bool ok, const char* name) {
    ++checks;
    if (!ok) { std::fprintf(stderr,"FAIL: %s\n",name); std::exit(1); }
}
static const Identity ticket{17,3,1};
static Expected fixture() {
    return derive(ticket,0,2,2,{0,1,2,0},{0,0x3f80,0x3f00,0x3f81},{0,1,-1},
                  {{0,1,11,3,1,{}},{1,2,12,3,1,{}}});
}
static std::vector<Chunk> full(const Expected& e) {
    std::vector<Chunk> chunks;
    for (uint32_t i=0; i<e.chunks.size(); ++i) {
        const auto& p=e.chunks[i];
        Chunk c{i,p.sequence,e.identity,uint32_t(p.routes.size()),true,{}};
        for (const auto& r:p.routes) c.claims.push_back({r.key,e.helper,r.weight});
        chunks.push_back(c);
    }
    return chunks;
}
static bool keys(const std::vector<Key>& actual, std::vector<Key> want) { return actual==want; }
static void test_characterized_retained_participation() {
    // Source characterization only: no retained kernel is executed here.
    check(!characterized::publishes_helper(0), "CHARACTERIZED zero routes allocate no request");
    check(characterized::publishes_helper(1), "CHARACTERIZED nonzero routes participate");
    check(!characterized::waits_for_slot(0), "CHARACTERIZED unpublished helper slot is skipped");
    check(characterized::waits_for_slot(1), "CHARACTERIZED published helper slot is waited");
    check(!characterized::mark_count_valid(0,2,2), "CHARACTERIZED published zero-count request rejected");
    check(characterized::mark_count_valid(4,2,2) && !characterized::mark_count_valid(5,2,2),
          "CHARACTERIZED published count bounds");
}
static void test_characterized_retained_source_selection() {
    // CHARACTERIZED retained source decisions on every rank in TP1..TP4 and layers.
    for(uint32_t world=1;world<=4;++world) for(uint32_t layer=0;layer<2*world;++layer)
      for(uint32_t rank=0;rank<world;++rank) {
        auto s=select(layer,world,rank,{1,0});
        check(s.source==(rank==layer%world?Source::remote:Source::invalid) &&
              (rank!=layer%world || s.rank==rank),"CHARACTERIZED remote dominates local on consumer rank");
        s=select(layer,world,rank,{0,0});
        check(s.source==Source::local && s.rank==rank,"CHARACTERIZED local rank source");
        check(select(layer,world,rank,{0,-1}).source==Source::none,"CHARACTERIZED absent source");
        if(rank==layer%world) check(select(layer,world,rank,{1,-1}).shadow_missing,"CHARACTERIZED shadow missing reference");
      }
    check(select(0,0,0,{0,0}).source==Source::invalid,"CHARACTERIZED invalid TP geometry");
}
static void test_proposed_expected_set_protocol() {
    const auto e=fixture();
    const auto all=full(e);
    check(e.valid && e.routes.size()==2 && e.routes[0].key==Key{0,0} &&
          e.routes[1].key==Key{1,1},"PROPOSED independent router ownership set");
    check(e.routes[0].weight==0 && e.routes[1].weight==0x3f81,"PROPOSED exact router weights including zero");
    check(e.chunks[0].routes.size()==1 && e.chunks[1].routes.size()==1,"PROPOSED independent chunk counts");
    check(evaluate(e,all,false).complete(),"PROPOSED complete union");
    auto c=all; c[1].claims.clear(); c[1].count=0;
    auto v=evaluate(e,c,false);
    check(!v.complete() && keys(v.missing,{{1,1}}),"PROPOSED missing route refused");
    c=all; c[0].claims.push_back(c[0].claims[0]); ++c[0].count;
    v=evaluate(e,c,false);
    check(!v.complete() && keys(v.duplicate,{{0,0}}),"PROPOSED duplicate route refused");
    c=all; c[0].claims[0].helper=1;
    v=evaluate(e,c,false);
    check(!v.complete() && keys(v.wrong_helper,{{0,0}}),"PROPOSED wrong helper refused");
    c=all; ++c[0].identity.epoch;
    check(evaluate(e,c,false).stale && !evaluate(e,c,false).complete(),"PROPOSED stale epoch refused");
    c=all; c[0].identity.generation_slot=0;
    check(evaluate(e,c,false).stale,"PROPOSED stale generation refused");
    c=all; ++c[0].identity.ticket;
    check(evaluate(e,c,false).stale,"PROPOSED stale ticket refused");
    c=all; ++c[0].sequence;
    check(evaluate(e,c,false).stale,"PROPOSED stale sequence refused");
    check(!evaluate(e,all,true).complete(),"PROPOSED cancel never complete");
    c={all[0]}; v=evaluate(e,c,false);
    check(!v.complete() && v.pending && keys(v.missing,{{1,1}}),"PROPOSED split requires every chunk");
    const auto empty=derive(ticket,0,0,2,{}, {}, {0},{});
    check(empty.valid && evaluate(empty,{},false).complete(),"PROPOSED empty set complete");
    check(!evaluate(empty,{},true).complete(),"PROPOSED cancel empty refused");
    const auto no_owned=derive(ticket,0,1,2,{0,0},{0,0},{1},{{0,1,9,3,1,{}}});
    check(evaluate(no_owned,full(no_owned),false).complete(),"PROPOSED empty planned helper ACK complete");
    check(!evaluate(no_owned,{},false).complete(),"PROPOSED empty planned chunk requires proposed ACK");
    c=all; c[0].claims[0].key={0,1};
    v=evaluate(e,c,false);
    check(!v.complete() && keys(v.unexpected,{{0,1}}) && keys(v.missing,{{0,0}}),"PROPOSED unexpected route refused");
    c=all; ++c[0].claims[0].weight;
    v=evaluate(e,c,false);
    check(!v.complete() && keys(v.wrong_weight,{{0,0}}),"PROPOSED wrong weight refused");
    c=all; ++c[0].count;
    check(evaluate(e,c,false).invalid,"PROPOSED chunk count refused");
    c=all; c[0].done=false;
    check(!evaluate(e,c,false).complete(),"PROPOSED unfinished helper refused");
    c=all; c.push_back(c[0]);
    check(evaluate(e,c,false).invalid,"PROPOSED chunk replay refused");
    c=all; c[0].index=99;
    check(evaluate(e,c,false).invalid,"PROPOSED unknown chunk refused");
    c=all; std::swap(c[0].claims,c[1].claims);
    check(!evaluate(e,c,false).complete() && evaluate(e,c,false).unexpected.size()==2,"PROPOSED cross chunk routes refused");
    c=all; c[1].claims[0]=c[0].claims[0];
    check(keys(evaluate(e,c,false).duplicate,{{0,0}}),"PROPOSED cross chunk duplicate refused");
    auto bad=e; bad.valid=false;
    check(!evaluate(bad,all,false).complete(),"PROPOSED invalid expectation refused");
    for (uint32_t field=0;field<5;++field) {
        auto plan=e.chunks;
        if(field==0) plan[1].begin=0;
        if(field==1) plan[0].end=0;
        if(field==2) plan[0].sequence=0;
        if(field==3) ++plan[0].epoch;
        if(field==4) plan[0].generation_slot=0;
        check(!derive(ticket,0,2,2,{0,1,2,0},{0,0,0,0},{0,1,-1},plan).valid,"PROPOSED invalid independent chunk plan");
    }
    check(!derive(ticket,0,1,1,{-1},{0},{0},{{0,1,1,3,1,{}}}).valid,"PROPOSED masked router snapshot refused");
    check(!derive(ticket,0,1,1,{1},{0},{0},{{0,1,1,3,1,{}}}).valid,"PROPOSED invalid expert refused");
    check(!derive(ticket,0,1,1,{0},{},{0},{{0,1,1,3,1,{}}}).valid,"PROPOSED invalid router geometry refused");
    // Serial model: enumerate ALL permutations of two marks and their two
    // done events. Done-before-own-mark is an invalid schedule; each prefix
    // remains incomplete until both claims and both done events are present.
    std::vector<int> order{0,1,2,3};
    unsigned schedules=0;
    do {
        auto state=all;
        for(auto& chunk:state) { chunk.claims.clear(); chunk.done=false; }
        bool marked[2]={},done[2]={},valid=true;
        for(int event:order) {
            unsigned i=unsigned(event)%2;
            if(event<2) { marked[i]=true; state[i].claims=all[i].claims; }
            else { if(!marked[i]) {valid=false;break;} done[i]=true; state[i].done=true; }
            const auto prefix=evaluate(e,state,false);
            check(prefix.complete()==(marked[0]&&marked[1]&&done[0]&&done[1]),"PROPOSED serial prefix completeness");
            check(!evaluate(e,state,true).complete(),"PROPOSED serial supplied latched cancellation refused");
        }
        if(valid) ++schedules;
    } while(std::next_permutation(order.begin(),order.end()));
    check(schedules==6,"PROPOSED all causal serial interleavings");
    // Dense independent oracle: helper membership from original expert IDs;
    // every single omission, for multiple shapes/owners, must be diagnosed.
    for(uint32_t rows=1;rows<=4;++rows) for(uint32_t k=1;k<=4;++k) for(uint32_t helper=0;helper<2;++helper) {
        std::vector<int32_t> ids(rows*k);
        std::vector<uint16_t> weights(rows*k);
        for(uint32_t i=0;i<ids.size();++i) { ids[i]=i%3; weights[i]=uint16_t(i); }
        auto model=derive(ticket,helper,rows,k,ids,weights,{0,1,-1},{{0,rows,1,3,1,{}}});
        auto marks=full(model);
        check(evaluate(model,marks,false).complete(),"PROPOSED dense oracle complete");
        for(uint32_t i=0;i<ids.size();++i) {
            const bool owned=ids[i]==int32_t(helper);
            auto it=std::find_if(model.routes.begin(),model.routes.end(),[&](const Route& r){return r.key==Key{i/k,i%k};});
            check((it!=model.routes.end())==owned,"PROPOSED dense independent membership");
        }
        for(unsigned i=0;i<marks[0].claims.size();++i) {
            auto shortened=marks; const Key omitted=shortened[0].claims[i].key;
            shortened[0].claims.erase(shortened[0].claims.begin()+i); --shortened[0].count;
            const auto result=evaluate(model,shortened,false);
            check(!result.complete() && keys(result.missing,{omitted}),"PROPOSED dense every omission refused");
        }
    }
}
int main() {
    test_characterized_retained_participation();
    test_characterized_retained_source_selection();
    test_proposed_expected_set_protocol();
    std::printf("f3 expected-route CHARACTERIZED/PROPOSED MODEL: %u checks passed; production has no completeness check\n",checks);
}
