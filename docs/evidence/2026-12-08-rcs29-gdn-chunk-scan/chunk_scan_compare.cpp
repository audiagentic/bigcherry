#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
typedef int (*Fn)(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,void*,const void*,int,int,int,int,int,int,float,int,void*);
static uint16_t bf(float f){uint32_t u;memcpy(&u,&f,4);return (uint16_t)((u+0x7fff+((u>>16)&1))>>16);}
static float bf2f(uint16_t h){uint32_t u=(uint32_t)h<<16;float f;memcpy(&f,&u,4);return f;}
template<class T> static T* up(const std::vector<T>& v){T* d;hipMalloc(&d,v.size()*sizeof(T)+16);hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice);return d;}
int main(int argc,char**argv){
  Fn f[2]; const char* sym="r4d_gdn_chunk_scan_k128_v128_c64_bf16";
  for(int i=0;i<2;i++){void*h=dlopen(argv[1+i],RTLD_NOW|RTLD_LOCAL);if(!h){printf("dlopen %s\n",dlerror());return 2;}f[i]=(Fn)dlsym(h,sym);if(!f[i]){puts("nosym");return 2;}}
  struct C{int N,Hg,H,T;int fp16;int h0;};
  std::vector<std::vector<int>> lens={{2048},{64},{100},{1},{1000,1048},{17,2031},{513,511,1024}};
  int bad=0,total=0; double maxdev=0; std::mt19937 rng(7);
  const int HP[][2]={{8,16},{16,16},{16,32},{16,48},{8,24}}; for(int hh=0;hh<5;hh++) for(int fp16=0;fp16<2;fp16++) for(int use_h0=0;use_h0<2;use_h0++) for(auto&L:lens){
    int Hg=HP[hh][0],H=HP[hh][1],K=128,V=128,N=L.size(),T=0; std::vector<int> cu{0}; for(int l:L){T+=l;cu.push_back(T);}
    auto rb=[&](size_t n,float s){std::vector<uint16_t> v(n);std::normal_distribution<float> d(0,s);for(auto&x:v)x=bf(d(rng));return v;};
    auto q=rb((size_t)T*Hg*K,1.0f),k=rb((size_t)T*Hg*K,1.0f),v=rb((size_t)T*H*V,1.0f),A=rb((size_t)T*H*64,0.1f);
    std::vector<float> g((size_t)T*H),be((size_t)T*H); std::uniform_real_distribution<float> u(0,1);
    for(auto&x:g)x=-0.3f*u(rng); for(auto&x:be)x=u(rng);
    size_t ns=(size_t)N*H*V*K; std::vector<float> h0f(ns); std::normal_distribution<float> d(0,0.3f); for(auto&x:h0f)x=d(rng);
    std::vector<_Float16> h0h(ns); for(size_t i=0;i<ns;i++)h0h[i]=(_Float16)h0f[i];
    void*dq=up(q),*dk=up(k),*dv=up(v),*dA=up(A),*dg=up(g),*db=up(be),*dc=up(cu);
    void* dh0=use_h0?(fp16?(void*)up(h0h):(void*)up(h0f)):nullptr;
    size_t sb=ns*(fp16?2:4), ob=(size_t)T*H*V*2;
    std::vector<uint8_t> res[2][2];
    for(int a=0;a<2;a++){ void*o;void*ht;hipMalloc(&o,ob);hipMalloc(&ht,sb);hipMemset(o,0xCD,ob);hipMemset(ht,0xCD,sb);
      int rc=f[a](dq,dk,dv,dA,dg,db,dh0,o,ht,dc,N,H,Hg,K,V,64,0.0883883f,fp16,nullptr); hipDeviceSynchronize();
      if(rc){printf("rc %d\n",rc);return 3;}
      res[a][0].resize(ob);res[a][1].resize(sb);hipMemcpy(res[a][0].data(),o,ob,hipMemcpyDeviceToHost);hipMemcpy(res[a][1].data(),ht,sb,hipMemcpyDeviceToHost);hipFree(o);hipFree(ht);}
    size_t cd=0,nz=0;for(auto b:res[0][0]){cd+=b==0xCD;nz+=b!=0;} if(cd>ob/20||nz<ob/2){printf("VACUOUS cd=%zu nz=%zu\n",cd,nz);return 4;}
    bool same=res[0][0]==res[1][0]&&res[0][1]==res[1][1]; total++;
    double md=0; if(!same){bad++; const uint16_t*a=(uint16_t*)res[0][0].data(),*b=(uint16_t*)res[1][0].data(); for(size_t i=0;i<ob/2;i++)md=std::max(md,(double)std::fabs(bf2f(a[i])-bf2f(b[i])));}
    maxdev=std::max(maxdev,md);
    printf("Hg=%d H=%d state=%s h0=%d seqs=%d T=%d: %s (out %s, state %s)%s\n",Hg,H,fp16?"f16":"f32",use_h0,N,T,same?"BIT-EXACT":"DIFFER",res[0][0]==res[1][0]?"same":"diff",res[0][1]==res[1][1]?"same":"diff",same?"":" max|out dev| computed");
    hipFree(dq);hipFree(dk);hipFree(dv);hipFree(dA);hipFree(dg);hipFree(db);hipFree(dc);if(dh0)hipFree(dh0);
  }
  printf("%d of %d cases bit-exact, max out dev %.3g\n",total-bad,total,maxdev); return bad?1:0;}
