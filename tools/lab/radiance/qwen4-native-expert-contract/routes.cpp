// Qwen4-specific host cells of existing RUM19 F3 sidecar. Not a wire test.
#include "route_sidecar.h"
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
    std::printf("PASS %u Qwen4 host route checks; no device transport or TP arithmetic\n",checks);
}
