#include "rad_abi.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <dlfcn.h>
#define CK(expr)                                                                                       \
    do {                                                                                               \
        auto e = (expr);                                                                               \
        if (e != hipSuccess) {                                                                         \
            fprintf(stderr, "HIP error %s at %d\n", hipGetErrorString(e), __LINE__);                   \
            exit(3);                                                                                   \
        }                                                                                              \
    } while (0)
void tensor(RadTensor &t, int dtype, int m, int n) {
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = m;
    t.shape[1] = n;
    t.stride[0] = n;
    t.stride[1] = 1;
    int size = m * n * (dtype == RAD_F32 ? 4 : dtype == RAD_BF16 ? 2 : 1);
    std::vector<unsigned char> h(size);
    unsigned int s = 5381u + m + n;
    for (int i = 0; i < m * n; i++) {
        s = s * 1664525u + 1013904223u;
        if (dtype == RAD_F32) {
            float f = 0.001f * (1 + (s >> 25));
            memcpy(&h[4 * i], &f, 4);
        }
        if (dtype == RAD_BF16) {
            unsigned short b = 0x3b00 + ((s >> 16) & 0x83ff);
            memcpy(&h[2 * i], &b, 2);
        }
        if (dtype == RAD_F8E4M3)
            h[i] = ((s >> 24) & 127) == 127 ? 0 : (s >> 24);
    }
    CK(hipMalloc(&t.data, size));
    CK(hipMemcpy(t.data, h.data(), size, hipMemcpyHostToDevice));
}
void test(int idx, RadLaunchFn ref, RadLaunchFn trial, int m, int n) {
    RadTensor t[5] = {};
    RadArgs a = {};
    a.t = t;
    a.n_t = 5;
    if (idx) {
        tensor(t[0], RAD_F8E4M3, m, 3072);
        tensor(t[1], RAD_F32, m, 24);
        tensor(t[2], RAD_F8E4M3, n, 3072);
        tensor(t[3], RAD_BF16, n / 128, 24);
        a.scratch_bytes = 16LL * m * n * 4;
        CK(hipMalloc(&a.scratch, a.scratch_bytes));
    } else {
        tensor(t[0], RAD_BF16, m, 1536);
        tensor(t[1], RAD_BF16, n, 1536);
        tensor(t[2], RAD_F32, 1, n);
    }
    tensor(t[4], RAD_BF16, m, n);
    std::vector<unsigned short> expected(m * n);
    for (auto launch : {ref, trial}) {
        hipEvent_t start, end;
        CK(hipEventCreate(&start));
        CK(hipEventCreate(&end));
        CK(hipMemset(t[4].data, launch == ref ? 0 : 255, 2 * m * n));
        for (int i = -5; i < 40; i++) {
            if (i == 0)
                CK(hipEventRecord(start));
            int rc = launch(&a, nullptr);
            if (rc) {
                fprintf(stderr, "launch rc %d\n", rc);
                exit(2);
            }
        }
        CK(hipEventRecord(end));
        CK(hipEventSynchronize(end));
        float ms;
        CK(hipEventElapsedTime(&ms, start, end));
        CK(hipEventDestroy(start));
        CK(hipEventDestroy(end));
        std::vector<unsigned short> out(m * n);
        CK(hipMemcpy(out.data(), t[4].data, 2 * m * n, hipMemcpyDeviceToHost));
        if (launch == ref) {
            expected = out;
            printf("m=%d n=%d stock %.2f", m, n, 25 * ms);
        } else {
            int bad = 0;
            for (int i = 0; i < m * n; i++)
                bad += (out[i] != expected[i] || (out[i] & 0x7f80) == 0x7f80);
            printf(" trial %.2f us bad %d\n", 25 * ms, bad);
            if (bad)
                exit(4);
        }
    }
    for (auto &x : t)
        if (x.data)
            CK(hipFree(x.data));
    if (a.scratch)
        CK(hipFree(a.scratch));
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    setbuf(stdout, nullptr);
    auto stock = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!stock) {
        puts(dlerror());
        return 2;
    }
    auto generic = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!generic) {
        puts(dlerror());
        return 2;
    }
    auto custom = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
    if (!custom) {
        puts(dlerror());
        return 2;
    }
    auto at = (const RadKernelInfo *(*)(int))dlsym(custom, "rad_kernel_at");
    if (!at || !at(0) || !at(1) || strcmp(at(0)->name, "hy41_small_bias") ||
        strcmp(at(1)->name, "hy41_head_pair"))
        return 2;
    int count, used = 0;
    CK(hipGetDeviceCount(&count));
    for (int dev = 0; dev < count; dev++) {
        hipDeviceProp_t p;
        CK(hipGetDeviceProperties(&p, dev));
        std::string arch = p.gcnArchName;
        if (arch.substr(0, arch.find(':')) != "gfx1100")
            continue;
        CK(hipSetDevice(dev));
        printf("device %d %s\n", dev, p.gcnArchName);
        used++;
        auto bias = (RadLaunchFn)dlsym(generic, "gen_rad_gemm_bf16_nt_bias");
        auto head = (RadLaunchFn)dlsym(stock, "r3d_rad_gemm_nt_q_fp8");
        if (!head || !bias)
            return 2;
        for (int m : {1, 2, 3, 4, 5, 8, 9, 16})
            for (int n : {3072, 12288})
                test(0, bias, at(0)->launch, m, n);
        test(1, head, at(1)->launch, 2, 60416);
    }
    return used > 0 ? 0 : 1;
}
