#include "route_sidecar_device.h"
#include "moe_remote_shm.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace r3::route_snapshot;
static int checks=0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); std::exit(1); } } while(0)
static StepTicket id(uint64_t t,uint32_t e,uint8_t s) { StepTicket v{}; v.ticket_id=t; v.placement_epoch=e; v.generation_slot=s; return v; }
struct Fixture {
    std::vector<Parent> parents = std::vector<Parent>(2);
    std::vector<Pass> passes = std::vector<Pass>(8);
    std::vector<Cell> cells = std::vector<Cell>(48);
    std::vector<Publication> publications = std::vector<Publication>(16);
    Storage storage{parents.data(),passes.data(),cells.data(),publications.data(),2,4,6,2,10,2,2,1,4,2,8};
    StepTicket ticket=id(1,7,0);
    int32_t ids[6]{10,11,12,10,11,12}, map[3]{0,1,2};
    uint16_t weights[6]{0,0x8000,0x3f80,0x3f00,0x4000,0x4040};
    uint8_t owner[2]{1,2};
    size_t index=0;
    bool take(uint32_t rank=0,uint32_t rows=3) {
        return capture(storage,ticket,rank,0,0,4,rows,2,ids,weights,10,3,3,map,owner,1,index);
    }
    bool freeze() {
        Publication b[2]{{3,100,200,2,0,16,2},{4,300,400,3,1,16,2}};
        return bind(storage,index,b);
    }
};
int main() {
    size_t a,b,c,d;
    CHECK(bytes(2,4,6,2,a,b,c,d)); CHECK(c==48*sizeof(Cell));
    CHECK(!bytes(SIZE_MAX,4,6,2,a,b,c,d)); CHECK(!bytes(2,0,6,2,a,b,c,d));
    {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take());
        const auto index=f.index;
        CHECK(f.cells[index*6].global_expert==10); CHECK(f.cells[index*6].expert==0);
        CHECK(f.cells[index*6].token==4); CHECK(f.cells[index*6+5].token==6);
        for (size_t i=0;i<6;++i) {
            const auto& cell=f.cells[index*6+i];
            CHECK(cell.global_expert==f.ids[i]); CHECK(cell.expert==int32_t(i%3));
            CHECK(cell.token==4+i/2); CHECK(cell.slot==i%2);
            CHECK(cell.helper==(i%3==2 ? -1:int32_t(i%3)));
            CHECK(cell.weight_bits==f.weights[i]);
        }
        CHECK(f.cells[index*6].weight_bits==0); CHECK(f.cells[index*6+1].weight_bits==0x8000);
        CHECK(expected(f.storage,index,0)==2); CHECK(expected(f.storage,index,1)==2);
        // Actual source buffers all become unusable after capture.
        for (int i=0;i<6;++i) { f.ids[i]=-1; f.weights[i]=0xffff; }
        f.map[0]=-1; f.owner[0]=0; f.owner[1]=0;
        CHECK(expected(f.storage,index,0)==2); CHECK(f.cells[index*6+1].weight_bits==0x8000);
        CHECK(f.freeze()); CHECK(f.passes[index].bound);
        CHECK(f.publications[index*2+1].sequence==4);
        CHECK(!f.freeze()); CHECK(f.parents[1].fault);
        CHECK(!begin(f.storage,f.ticket,2)); // sticky failure
    }
    {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take());
        Publication source[2]{{3,100,200,2,0,16,2},{4,300,400,3,1,16,2}};
        CHECK(bind(f.storage,f.index,source)); source[0]={};
        CHECK(f.publications[f.index*2].route_offset==100);
        CHECK(f.publications[f.index*2].result_offset==200);
        CHECK(f.publications[f.index*2].lane==2);
        CHECK(f.publications[f.index*2+1].ring_slot==1);
        CHECK(f.passes[f.index].ticket.ticket_id==f.ticket.ticket_id);
        CHECK(f.passes[f.index].rank==0 && f.passes[f.index].consumer==0);
    }
    for (uint32_t rank: {0u,1u}) {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take(rank,1));
        CHECK(expected(f.storage,f.index,0)==(rank==0 ? 1u:0u));
        Publication p[2]{};
        if (!rank) { p[0]={9,10,20,1,0,16,1}; p[1]={10,30,40,2,1,16,1}; }
        CHECK(bind(f.storage,f.index,p)); // tail and nonconsumer silence
        CHECK(f.cells[f.index*6].helper==0); // semantic ownership survives nonconsumer
    }
    for (int mutation=0;mutation<8;++mutation) {
        Fixture f; CHECK(begin(f.storage,f.ticket,1));
        if (mutation==0) f.owner[1]=1; // overlap
        if (mutation==1) f.map[0]=-1; // owned but missing
        if (mutation==2) f.ids[0]=9; // not in declared expert range
        if (mutation==3) f.storage.cell_capacity=5;
        if (mutation==4) f.storage.parent_rows=6;
        if (mutation==5) f.storage.pass_capacity=0;
        if (mutation==6) f.storage.top_k=1;
        if (mutation==7) f.ticket.placement_epoch=8;
        CHECK(!f.take()); CHECK(f.parents[1].fault);
    }
    for (int mutation=0;mutation<8;++mutation) {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take());
        Publication p[2]{{3,100,200,2,0,16,2},{4,300,400,3,1,16,2}};
        if (mutation==0) p[1]={}; // whole-helper omission
        if (mutation==1) p[0].count=1;
        if (mutation==2) p[0].result_stride=0;
        if (mutation==3) p[0].lane=4;
        if (mutation==4) p[0].ring_slot=1;
        if (mutation==5) p[1].lane=p[0].lane;
        if (mutation==6) p[0].sequence=uint64_t(UINT32_MAX)+1;
        if (mutation==7) p[0].sequence=0;
        CHECK(!bind(f.storage,f.index,p)); CHECK(!f.passes[f.index].bound);
        CHECK(f.publications[f.index*2].sequence==0); // no partially frozen binding
    }
    {
        Fixture f; f.owner[1]=0;
        CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take());
        Publication ghost[2]{{3,100,200,2,0,16,2},{4,300,400,3,1,16,0}};
        CHECK(!bind(f.storage,f.index,ghost)); // expected-empty helper cannot publish
    }
    {
        Fixture f; f.owner[1]=0;
        CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take());
        Publication p[2]{{3,100,200,2,0,16,2},{}};
        CHECK(bind(f.storage,f.index,p)); // independently empty helper
        CHECK(begin(f.storage,f.ticket,2)); CHECK(f.take()); CHECK(f.index==5);
        CHECK(f.passes[4].bound); CHECK(f.passes[4].invocation==1);
        CHECK(!f.take()); // repeated layer/range in same invocation
    }
    {
        Fixture f; CHECK(begin(f.storage,f.ticket,1));
        for (unsigned n=1;n<=4;++n) {
            if(n>1) CHECK(begin(f.storage,f.ticket,n));
            CHECK(f.take()); CHECK(f.freeze());
        }
        CHECK(begin(f.storage,f.ticket,5)); CHECK(!f.take());
        // New ticket reuse is solely initiated by the hook's F3-A binding seam.
        f.ticket=id(3,8,1); CHECK(!begin(f.storage,f.ticket,1));
    }
    {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take()); CHECK(f.freeze());
        f.ticket=id(3,8,1); CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take());
        CHECK(!begin(f.storage,id(1,7,0),1));
    }
    {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take());
        CHECK(begin(f.storage,f.ticket,2)); CHECK(!f.freeze()); // late old invocation
    }
    for (int field=0;field<3;++field) {
        Fixture f; CHECK(begin(f.storage,f.ticket,1));
        if(field==0) f.ticket.ticket_id=2;
        if(field==1) f.ticket.placement_epoch=8;
        if(field==2) f.ticket.generation_slot=1;
        CHECK(!f.take());
    }
    for (bool shadow : {false,true}) for (bool consumer : {false,true}) {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(f.take(consumer ? 0:1));
        const auto role=r3::moe_shm::route_role(consumer,true,true,shadow);
        CHECK(role.mask_local == !shadow); CHECK(role.publish == consumer);
        for (int i=0;i<6;++i) {
            if (role.mask_local) f.ids[i]=-1;
            f.weights[i]=0x3f80; // injected gather may replace weights later
        }
        CHECK(f.cells[f.index*6].weight_bits==0);
        CHECK(f.cells[f.index*6+1].weight_bits==0x8000);
        CHECK(expected(f.storage,f.index,0)==(consumer ? 2u:0u));
    }
    {
        Fixture f; CHECK(begin(f.storage,f.ticket,1)); CHECK(!f.take(2));
        CHECK(!bind(f.storage,SIZE_MAX,nullptr));
    }
    std::printf("%d checks passed\n",checks);
}
