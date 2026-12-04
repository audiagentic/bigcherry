// RUM19/RSC35: real native Builder/MoeQ declaration at Qwen4 helper geometry.
// Synthetic RAD selected host loads; no model payload, GPU allocation, or launch. Full-width helper (not TP shard).
#include "build/rad_build.h"
#include "plugin/registry.h"
#include "rad_internal.h"
#include "selected_load.h"
#include "format/radfile.h"
#include <algorithm>
#include <arch/rad_block_moe_q.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace rad;
using namespace rad::arch;
namespace {
constexpr int E=256, K=8, D=2048, F=512, M=129, PASS=128;
int layer=0;
bool wrong_group=false;
int checks=0;
void require(bool ok,const char* what) {
    ++checks;
    if(!ok) { std::fprintf(stderr,"FAIL layer=%d %s\n",layer,what); std::exit(1); }
}

int sources(const std::string& name,const Program&,WeightSource* out) {
    int l=-1,e=-1,at=0;
    const bool gu=std::sscanf(name.c_str(),"blk.%d.ffn_gate_up_exps.%d.weight%n",&l,&e,&at)==2
                  && at==(int)name.size();
    at=0;
    const bool dn=!gu && std::sscanf(name.c_str(),"blk.%d.ffn_down_exps.%d.weight%n",&l,&e,&at)==2
                  && at==(int)name.size();
    if ((!gu&&!dn)||l!=layer||e<0||e>=E) return RAD_E_NOTFOUND;
    out->rank=2;
    out->shape[0]=gu?2*F:D;
    out->shape[1]=gu?D:F;
    out->enc=rad_enc_affine(RAD_I8,RAD_BF16,1,wrong_group?256:128);
    rad_enc_copy_str(out->enc.transform,"fwht128");
    return RAD_OK;
}

void param(const Geometry& g,const char* name,long long want) {
    long long v=0;
    require(g.get_i(name,&v)&&v==want,name);
}

// Real synthetic RAD file through the production selected loader, bound to
// native Builder views. No fake layout callback and no weight pointer publish.
void selected_load(Program& p,const MoeQ& block,const std::string& path) {
    struct Plane { size_t h; std::vector<uint8_t> expected,dst; };
    std::vector<Plane> planes;
    RadWriter writer;
    require(writer.begin(path.c_str())==RAD_OK,"open synthetic RAD");
    writer.set_arch("qwen4exp");
    // Write selected, nonadjacent logical experts as ordinary named weights
    // (not a full contiguous movement group). Exact source names are native.
    for(int e:{0,127,255}) for(int dn=0;dn<2;++dn) {
        size_t h=dn?block.w_dn[e]:block.w_gu[e];
        size_t sh=dn?block.w_dns[e]:block.w_gus[e];
        const auto& c=p.weights[h]; const auto& sc=p.weights[sh];
        const int nr=dn?D:2*F,nc=dn?F:D;
        std::vector<uint8_t> codes(size_t(nr)*nc),scales(size_t(nr)*(nc/128)*2);
        for(size_t i=0;i<codes.size();++i) codes[i]=uint8_t((i*13+i/127+e*7+dn*31+layer*17)%251);
        for(size_t i=0;i<scales.size()/2;++i) {
            uint16_t bits=uint16_t(0x3900+((i*11+e*7+dn*37+layer*17)%256));
            std::memcpy(scales.data()+2*i,&bits,2);
        }
        require(c.stored_bytes==(int64_t)codes.size()&&sc.stored_bytes==(int64_t)scales.size(),"native stored bytes");
        RadWriter::Weight src;
        src.name=c.source; src.enc=c.enc; src.rank=2; src.shape[0]=nr; src.shape[1]=nc;
        const void* data[]={codes.data(),scales.data()};
        require(writer.add_weight(src,data)>=0,"write native INT8 planes");
        planes.push_back({h,std::move(codes),{}});
        planes.push_back({sh,std::move(scales),{}});
    }
    require(writer.finish()==RAD_OK,"finish synthetic RAD");
    RadFile file;
    require(file.open(path.c_str())==RAD_OK,"open written RAD");
    std::vector<SelectedContainerWeight> batch;
    for(auto& plane:planes) {
        plane.dst.assign(plane.expected.size()+32,0xa5);
        const auto& w=p.weights[plane.h];
        const auto* ent=file.find(w.source);
        require(ent!=nullptr,"actual RAD named entry");
        auto fp=file.plane(*ent,w.sel[0]);
        require(fp.bytes==plane.expected.size()&&std::memcmp(file.data(fp),plane.expected.data(),plane.expected.size())==0,"actual source plane bytes");
        batch.push_back({&p,plane.h,1,0,plane.dst.data()+16,(int64_t)plane.expected.size()});
    }
    constexpr int64_t budget=32*1024*1024;
    auto clean=[&] {
        for(auto& v:planes) {
            require(std::all_of(v.dst.begin(),v.dst.end(),[](uint8_t x){return x==0xa5;}),"failed batch never publishes bytes");
            require(p.weights[v.h].ptr==nullptr,"no native pointer publish");
        }
    };
    auto bad=batch;
    bad.back().capacity--;
    require(materialize_selected_container(file,bad,budget)<0,"short destination rejected"); clean();
    bad=batch; bad.back().destination=bad.front().destination;
    require(materialize_selected_container(file,bad,budget)<0,"alias rejected"); clean();
    require(materialize_selected_container(file,batch,1024)<0,"small staging budget rejected"); clean();
    require(materialize_selected_container(file,batch,budget,[]{return true;})<0,"cancel refused"); clean();
    auto& last=p.weights[planes.back().h];
    auto old=last.source; last.source="missing.expert";
    require(materialize_selected_container(file,batch,budget)==RAD_E_NOTFOUND,"missing final plane rejected"); clean();
    last.source=old;
    auto enc=last.enc; last.enc=rad_enc_affine(RAD_I8,RAD_BF16,1,256);
    rad_enc_copy_str(last.enc.transform,"fwht128");
    require(materialize_selected_container(file,batch,budget)<0,"stale encoding refused"); clean();
    last.enc=enc;
    require(materialize_selected_container(file,batch,budget)==RAD_OK,"materialise actual selected planes");
    for(auto& v:planes) {
        require(std::memcmp(v.dst.data()+16,v.expected.data(),v.expected.size())==0,"selected bytes match independent oracle");
        require(std::all_of(v.dst.begin(),v.dst.begin()+16,[](uint8_t x){return x==0xa5;})&&
                std::all_of(v.dst.end()-16,v.dst.end(),[](uint8_t x){return x==0xa5;}),"destination guards intact");
        require(p.weights[v.h].ptr==nullptr,"loader never publishes pointer");
    }
    std::printf("layer=%d selected %zu real RAD planes verified; six batch refusals\n",layer,planes.size());
}

void run(const char* plugin,const std::string& root,int l,int band_m,bool bad) {
    layer=l; wrong_group=bad;
    Registry registry;
    require(registry.load_plugin(plugin,0)==RAD_OK,"load matched native plugin");
    RadModelMeta meta{};
    meta.arch_id="qwen4exp"; meta.name="qwen4 native expert declaration";
    meta.n_layers=40; meta.n_embd=D; meta.n_expert=E; meta.n_expert_used=K; meta.n_ff=F;
    RadBuildCtx bc{};
    bc.rank=0; bc.world_size=1; bc.max_tok=M; bc.max_seqs=1; bc.max_ctx=4096; bc.scope="";
    Builder b(registry,meta,bc);
    b.set_sources(sources);
    Names nm;
    Geom g{};
    g.n_layer=40; g.n_embd=D; g.n_ff=g.n_ff_all=F; g.max_tok=M;
    g.max_seqs=1; g.max_ctx=4096; g.dtype="bf16"; g.act_dtype=RAD_BF16;
    g.rank=0; g.world=1;
    MoeQ::Src ms{};
    auto& mc=ms.cfg;
    mc.n_expert=mc.n_expert_all=E; mc.top_k=K; mc.n_ff_exp=F;
    mc.rows=band_m; mc.ext_router=1;
    ms.experts_gate_up="synthetic.stacked_gate_up";
    ms.experts_down="synthetic.stacked_down";
    const int pr=MoeQ::probe(&b,nm,l,ms,&mc);
    if(bad) {
        require(pr==RAD_E_DTYPE,"wrong group refused by actual format probe");
        return;
    }
    require(pr==RAD_OK&&mc.expert_i8&&mc.expert_rot&&!mc.expert_iqr,"native probe detects rotated INT8");
    auto buf=[&](const char* n,uint32_t dt,std::initializer_list<int64_t> shape) {
        return decl_b(&b,nm.f("test.%s",n),dt,shape,RAD_BUF_PERSIST);
    };
    MoeQ::Wire w{};
    w.h.x=buf("x",RAD_BF16,{M,D});
    w.ids=buf("ids",RAD_I32,{M,K}); w.ew=buf("ew",RAD_BF16,{M,K});
    w.eoff=buf("off",RAD_I32,{E+1}); w.ecnt=buf("cnt",RAD_I32,{E});
    w.sorted=buf("sorted",RAD_I32,{band_m*K});
    w.egu=buf("gu",RAD_BF16,{band_m*K,2*F}); w.eff.x=buf("eff",RAD_BF16,{band_m*K,F});
    w.edn=buf("down",RAD_BF16,{band_m*K,D});
    w.h.q=buf("q",RAD_F8E4M3,{M,D}); w.h.s=buf("s",RAD_F32,{M,D/128});
    w.hr.q8=buf("hr.q",RAD_I8,{M,D}); w.hr.s8=buf("hr.s",RAD_F32,{M,D/128});
    w.hr.q8_fed=w.hr.q8_rot=true;
    w.eff.q8=buf("eff.q",RAD_I8,{band_m*K,F}); w.eff.s8=buf("eff.s",RAD_F32,{band_m*K,F/128});
    w.eff.q8_fed=w.eff.q8_rot=true;
    MoeQ block;
    const int dr=block.declare(&b,nm,g,l,w,ms,false,false,kArNone,false);
    if(dr!=RAD_OK) for(const auto& e:b.errors()) std::fprintf(stderr,"declare: %s\n",e.c_str());
    require(dr==RAD_OK,"native MoeQ declare");
    const int fr=b.finish();
    if(fr!=RAD_OK) for(const auto& e:b.errors()) std::fprintf(stderr,"finish: %s\n",e.c_str());
    require(fr==RAD_OK,"native Builder finish");
    auto& p=b.program();
    require(block.w_gu.size()==E&&block.w_dn.size()==E,"full expert table coverage");
    for(int e=0;e<E;++e) for(int dn=0;dn<2;++dn) {
        const auto h=dn?block.w_dn[e]:block.w_gu[e];
        const auto sh=dn?block.w_dns[e]:block.w_gus[e];
        require(h>0&&sh>0&&h<p.weights.size()&&sh<p.weights.size(),"valid native weight handles");
        const auto& c=p.weights[h]; const auto& sc=p.weights[sh];
        const int nr=dn?D:2*F,nc=dn?F:D;
        require(c.enc_known&&sc.enc_known&&c.n_sel==1&&sc.n_sel==1&&c.sel[0]==0&&sc.sel[0]==1,"codes and scale plane order");
        require(c.decl.dtype==RAD_I8&&sc.decl.dtype==RAD_BF16,"plane dtype");
        require(c.sel_rows[0]==nr&&c.sel_cols[0]==nc&&sc.sel_rows[0]==nr&&sc.sel_cols[0]==nc/128,"full-width plane geometry");
        require(c.source==sc.source&&c.source=="blk."+std::to_string(l)+".ffn_"+(dn?"down":"gate_up")+"_exps."+std::to_string(e)+".weight","source layer and expert identity");
        require(c.identity&&sc.identity,"no relayout of native INT8 plane");
    }
    selected_load(p,block,root+"/synthetic-layer-"+std::to_string(l)+".rad");
    int gu=0,dn=0,gated=0,silu=0,had=0;
    for(size_t j=1;j<p.ops.size();++j) {
        const auto& op=p.ops[j];
        if(op.op=="gated_had_quant_i8g") { require(gu==1&&dn==0,"fused activation between GU and down"); ++gated; }
        if(op.op=="silu_mul") { require(gu==1&&dn==0,"SiLU between GU and down"); ++silu; }
        if(op.op=="had_quant_act_i8g") { require(dn==0,"activation before down"); ++had; }
        if(op.op=="moe_gemm_q") {
            const char* order=op.base.get_s("a_order");
            require(order&&op.base.get_s("dtype")&&std::strcmp(op.base.get_s("dtype"),"i8a8h")==0,"native rotated INT8 dtype");
            bool token=std::strcmp(order,"token")==0;
            require(token||std::strcmp(order,"sorted")==0,"native activation order");
            if(token) ++gu; else ++dn;
            param(op.base,"N",token?2*F:D);
            param(op.base,"K",token?D:F);
            param(op.base,"group",128); param(op.base,"a_group",128);
            param(op.base,"n_expert",E); param(op.base,"top_k",K);
        }
        require(!op.bands.empty(),"resolved bands");
        for(const auto& band:op.bands) {
            const auto& host=band.dom[RAD_DOMAIN_HOST];
            if(!host.row||!host.row->info)
                std::fprintf(stderr,"BLOCKED op=%s band=%lld: %s\n",op.op.c_str(),(long long)band.hi,band.miss[RAD_DOMAIN_HOST].c_str());
            require(host.row&&host.row->info,"host provider resolution");
            std::printf("layer=%d M<=%lld op=%s provider=%s row=%s\n",l,(long long)band.hi,op.op.c_str(),host.row->plugin.c_str(),host.row->info->name);
        }
    }
    require(gu==1&&dn==1&&((gated==1&&silu==0&&had==1)||(gated==0&&silu==1&&had==2)),"native GU/gated/down chain");
}
}
int main(int argc,char** argv) {
    if(argc!=3) { std::fprintf(stderr,"usage: qwen4-native-expert-contract <matched-host-plugin.so> <scratch-dir>\n"); return 2; }
    run(argv[1],argv[2],0,PASS,false);
    run(argv[1],argv[2],40,4,false); // MTP verification-sized pass, same full-width expert declaration.
    run(argv[1],argv[2],0,PASS,true);
    std::printf("PASS %d declaration/selected-loader checks; no device execution or real model payload\n",checks);
}
