// Compare the single-token lane with a scalar product of canonical integer
// codes and finite E4M3 values. Include odd and even experts and unused rows.
#define HY_CHECK
#include "helper_w4.hip"
#include <vector>
#include <random>
#include <cmath>
#include <cstdlib>
#include <cstdio>

void check(hipError_t code) {
    if (code != hipSuccess) {
        fprintf(stderr, "%s\n", hipGetErrorString(code));
        std::exit(2);
    }
}
template<typename T> T* copy(const std::vector<T>& h) {
    T* d{};
    check(hipMalloc(&d, sizeof(T) * h.size()));
    check(hipMemcpy(d, h.data(), sizeof(T) * h.size(), hipMemcpyHostToDevice));
    return d;
}
float fp(unsigned v) {
    unsigned e = (v >> 3) & 15;
    return (v & 128 ? -1 : 1) * std::ldexp(float((v & 7) + (e ? 8 : 0)), e ? int(e)-10 : -9);
}
#ifdef HY41_XTX_PROMPT
// Compare against the independent direct dot on the same card. All
// experts use the same allocations but different pointer offsets and
// scales. Include skew, empty experts, partial tiles and dead rows.
void check_prompt(std::mt19937& rng, unsigned m, unsigned live, bool down) {
    unsigned n = down ? 1536 : 3072, routes = 16*m;
    std::vector<unsigned char> a((down ? routes : m)*1536);
    for (auto& v : a) v = rng() % 127 + 128*(rng()%2);
    std::vector<float> scale(a.size()/128);
    for (auto& v : scale) v = float(1+(rng()%17))/1024;
    std::vector<int> off(local_experts+1), sorted(routes);
    for (unsigned i=0; i<routes; ++i) sorted[i]=(17*i+3)%routes;
    for (unsigned i=0; i<live; ++i) ++off[1+(i%5 ? rng()%local_experts : 171)];
    for (int i=0; i<local_experts; ++i) off[i+1] += off[i];
    std::vector<unsigned> w((n+local_experts*16)*192);
    for (auto& v : w) v=rng();
    std::vector<unsigned short> ws((n+local_experts)*12);
    for (auto& v : ws) v=(127-rng()%7)<<7;
    auto codes=copy(w);
    auto scales=copy(ws);
    Planes table[2];
    for (int i=0; i<2; ++i) {
        std::vector<const uint4*> cp;
        std::vector<const unsigned short*> sp;
        for (int e=i; e<local_experts; e+=2) {
            cp.push_back(reinterpret_cast<const uint4*>(codes)+768*e);
            sp.push_back(scales+12*e);
        }
        table[i]={copy(cp),copy(sp)};
    }
    auto x=(const unsigned*)copy(a);
    auto s=copy(scale);
    auto o=copy(off);
    auto ids=copy(sorted);
    std::vector<unsigned short> candidate(routes*n,65535), reference(routes*n,65535);
    auto y=copy(candidate);
    auto ref=copy(reference);
    direct<<<dim3(n/16,routes),32>>>(x,s,table[0],table[1],o,ref,n,down,ids);
    check(hipGetLastError());
    xtx_prompt<<<dim3(n/xtx_columns,m+local_experts),32>>>(x,s,table[0],table[1],o,y,n,down,ids,routes);
    check(hipGetLastError());
    check(hipMemcpy(candidate.data(),y,candidate.size()*2,hipMemcpyDeviceToHost));
    check(hipMemcpy(reference.data(),ref,reference.size()*2,hipMemcpyDeviceToHost));
    double norm=0, error=0;
    for (size_t i=0; i<candidate.size(); ++i) {
        float actual=__builtin_bit_cast(float,unsigned(candidate[i])<<16);
        float expected=__builtin_bit_cast(float,unsigned(reference[i])<<16);
        if (!std::isfinite(actual) || (i>=live*n && actual!=0)) std::exit(5);
        norm+=expected*expected;
        error+=(expected-actual)*(expected-actual);
    }
    double relative=std::sqrt(error/(norm+1e-30));
    printf("prompt rows=%u live=%u N=%u relative L2 %.8g\n",m,live,n,relative);
    if (!(relative<0.003)) std::exit(6);
    check(hipDeviceReset());
}
#endif

int main() {
    constexpr int k = 1536;
    std::mt19937 rng(123);
    for (unsigned m : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) for (unsigned n : {3072u,1536u}) {
        const bool down = n == 1536;
        std::vector<unsigned char> a(m*16*k);
        for (auto& v : a) v = rng() % 127 + 128*(rng()%2);
        std::vector<float> scale(m*16*12);
        for (auto& v : scale) v = float(1+(rng()%8))/128;
        std::vector<int> off(local_experts + 1), sorted(m*16);
        for (unsigned i=0; i<sorted.size(); ++i) sorted[i]=(17*i+3)%(m*16);
        std::vector<unsigned short> y(m*16*n,65535);
        std::vector<const uint4*> ptrs[2];
        std::vector<const unsigned short*> scales[2];
        for (int c = 0; c < 2; ++c) { ptrs[c].resize(local_experts / 2); scales[c].resize(local_experts / 2); }
        std::vector<double> ref(m*16*n);
        for (int id : {0,3,14,local_experts == 512 ? 401 : 99,local_experts - 1}) {
            unsigned row = off[id]++;
            for (int j=id+1;j<=local_experts;++j) off[j]++;
            off[id]--;
            std::vector<unsigned char> packed(n*k/2);
            std::vector<unsigned short> ws(n*12);
            for (unsigned col=0;col<n;++col) {
                for (int g=0;g<12;++g) {
                    unsigned power = rng()%6;
                    ws[col*12+g]=(127-power)<<7;
                    double dot=0;
                    for (int j=g*128;j<(g+1)*128;++j) {
                        int w=int(rng()%16)-8;
                        unsigned idx = (col/16*24+j/64)*512 + (col%16+j%16/8*16)*16 + j%64/16*4+j%4;
                        packed[idx] |= (w&15) << (j%8/4*4);
                        dot += w * fp(a[(down?row:sorted[row]/16)*k+j]);
                    }
                    ref[row*n+col] += std::ldexp(dot,-int(power))*scale[(down?row:sorted[row]/16)*12+g];
                }
            }
            ptrs[id%2][id/2]=(const uint4*)copy(packed);
            scales[id%2][id/2]=copy(ws);
        }
        auto out=copy(y);
        Planes even{copy(ptrs[0]),copy(scales[0])},odd{copy(ptrs[1]),copy(scales[1])};
        auto x=(const unsigned*)copy(a);
        auto s=copy(scale);
        auto o=copy(off);
        direct<<<dim3(n/16,m*16),32>>>(x,s,even,odd,o,out,n,down,copy(sorted));
        check(hipGetLastError());
        check(hipMemcpy(y.data(),out,y.size()*2,hipMemcpyDeviceToHost));
        double err=0, norm=0;
        for (size_t i=0;i<y.size();++i) {
            float actual=__builtin_bit_cast(float,unsigned(y[i])<<16);
            if (!std::isfinite(actual) || (i>=5*n && actual!=0)) return 3;
            err+=std::pow(actual-ref[i],2);
            norm+=ref[i]*ref[i];
        }
        printf("rows=%u N=%u relative L2 %.7g\n",m,n,std::sqrt(err/norm));
        if (!(std::sqrt(err/norm)<0.003)) return 4;
    }
#ifdef HY41_XTX_PROMPT
    check(hipDeviceReset());
    for (bool down : {false,true}) {
        check_prompt(rng,9,0,down);
        check_prompt(rng,17,272,down);
        check_prompt(rng,256,1355,down);
        check_prompt(rng,1024,5327,down);
    }
#endif
}
