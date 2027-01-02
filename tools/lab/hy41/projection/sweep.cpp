// Cold FP8 projection replay. Rotate through at least 128 MiB of weights.
// Each grouping must reproduce the normal four-wave output exactly.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <vector>
extern "C" {
extern int r4d_gemm_fp8a8_nt_m16(long,long,long,long,long,int,int,int,int,int,int,int,long,long,long);
extern void r4d_gemm_fp8a8_pin_mw(int);
}
const void** r4d_dispatch_log;
int r4d_dispatch_n, r4d_dispatch_cap;
#define OK(x) do { if ((x) != 0) { std::fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count, T value) {
        OK(hipMalloc(&data,count*sizeof(T)));
        std::vector<T> h(count,value);
        if constexpr (sizeof(T)==1) {
            unsigned seed = 231;
            for (auto& b : h) {
                seed = seed*1664525u + 1013904223u;
                b = (seed >> 24) & 0xbf;
            }
        }
        OK(hipMemcpy(data,h.data(),count*sizeof(T),hipMemcpyHostToDevice));
    }
    ~Buffer(){OK(hipFree(data));}
};
void sweep(int n, int k) {
    int stride=n*k, copies=1+(128<<20)/stride;
    Buffer<uint8_t> w(copies*stride,0), x(16*k,0);
    Buffer<float> scale(16*k/128,0.5f);
    Buffer<uint16_t> ws((n/128)*(k/128),0x3d80), out(16*n,0);
    hipEvent_t a,b;
    OK(hipEventCreate(&a));
    OK(hipEventCreate(&b));
    for (int m : {1,3,4,8}) {
        auto launch=[&](int i) {
            OK(r4d_gemm_fp8a8_nt_m16((long)x.data,(long)scale.data,(long)(w.data+(i%copies)*stride),
                (long)ws.data,(long)out.data,m,k,n,k,k/128,k,k/128,0,0,0));
        };
        std::vector<uint16_t> ref(n*m), test(n*m);
        r4d_gemm_fp8a8_pin_mw(0);
        launch(0);
        OK(hipMemcpy(ref.data(),out.data,2*n*m,hipMemcpyDeviceToHost));
        if (std::all_of(ref.begin(),ref.end(),[](auto v){return !v || (v&0x7f80)==0x7f80;})) std::abort();
        std::array<int,5> choices{4,8,2,16,1};
        for (int repeat=0; repeat<5; ++repeat) {
            for (int mw : choices) {
                r4d_gemm_fp8a8_pin_mw(mw);
                OK(hipMemset(out.data,0,2*m*n));
                launch(0);
                OK(hipMemcpy(test.data(),out.data,2*n*m,hipMemcpyDeviceToHost));
                if (test!=ref) std::abort();
                for (int i=0;i<8;++i) launch(i);
                OK(hipEventRecord(a));
                for (int i=8;i<88;++i) launch(i);
                OK(hipEventRecord(b));
                OK(hipEventSynchronize(b));
                float ms=0;
                OK(hipEventElapsedTime(&ms,a,b));
                printf("%d\t%d\t%d\t%d\t%d\t%.3f\n",n,k,m,mw,repeat,1000*ms/80);
                fflush(stdout);
            }
            std::rotate(choices.begin(),choices.begin()+1,choices.end());
        }
    }
    OK(hipEventDestroy(a));
    OK(hipEventDestroy(b));
}
int main(int argc, char** argv) {
    if (argc!=2) return 2;
    int dev=std::stoi(argv[1]);
    int count=0;
    OK(hipGetDeviceCount(&count));
    if (count!=1 || dev!=0) { std::fputs("Expose only the target device and select ordinal zero\n",stderr); return 2; }
    hipDeviceProp_t p{};
    OK(hipGetDeviceProperties(&p,dev));
    if (std::strncmp(p.gcnArchName,"gfx1201",7)) return 2;
    OK(hipSetDevice(dev));
    puts("n\tk\tm\twaves\trepeat\tus");
    sweep(16384,3072);
    sweep(3072,16384);
    sweep(8192,3072);
    sweep(3072,8192);
    sweep(16384,1024);
}
