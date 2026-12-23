// Compare the actual installed row entry points on synthetic, expert-sorted inputs.
// One leased gfx1100 device. No reads from model storage or model-specific headers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <random>
#include <vector>

static RadLaunchFn lookup(const char *path) {
    void *obj = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!obj) {
        fprintf(stderr, "%s\n", dlerror());
        exit(2);
    }
    auto count = reinterpret_cast<decltype(&rad_kernel_count)>(dlsym(obj, "rad_kernel_count"));
    auto at = reinterpret_cast<decltype(&rad_kernel_at)>(dlsym(obj, "rad_kernel_at"));
    if (!count || !at)
        exit(2);
    for (int i = 0; i < count(); i++) {
        auto row = at(i);
        if (row && row->name && !strcmp(row->name, "moe_mxfp4_relu2_fp8_bc") && row->launch)
            return row->launch;
    }
    fprintf(stderr, "Missing fused grouped row in %s\n", path);
    exit(2);
}
#define CK(x)                                                                                                \
    do {                                                                                                     \
        auto e_ = (x);                                                                                       \
        if (e_ != hipSuccess) {                                                                              \
            fprintf(stderr, "%d %s\n", __LINE__, hipGetErrorString(e_));                                     \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
template <class T> T *allocate(int n) {
    T *p;
    CK(hipMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T> void upload(T *p, const std::vector<T> &v) {
    CK(hipMemcpy(p, v.data(), sizeof(T) * v.size(), hipMemcpyHostToDevice));
}
int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[3], "pointer") && strcmp(argv[3], "strided")))
        return 2;
    RadLaunchFn launch[] = {lookup(argv[1]), lookup(argv[2])};
    bool use_ptr = !strcmp(argv[3], "pointer");
    int errors = 0;
    constexpr int K = 768, N = 4096, E = 164, R = 2048;
    std::mt19937 gen(22);
    auto w = allocate<uint8_t>(E * N * K / 2), s = allocate<uint8_t>(E * N * K / 32),
         a = allocate<uint8_t>(R * K), q = allocate<uint8_t>(R * 10 * N);
    auto as = allocate<float>(R * K / 32), qs = allocate<float>(R * 10 * N / 32);
    auto off = allocate<int>(E + 1), sort = allocate<int>(R * 10);
    std::vector<uint8_t> bytes(E * N * K / 2);
    for (auto &x : bytes)
        x = gen();
    upload(w, bytes);
    bytes.resize(E * N * K / 32);
    for (auto &x : bytes)
        x = use_ptr ? 115 + gen() % 12 : 118 + gen() % 8;
    upload(s, bytes);
    bytes.resize(R * K);
    for (auto &x : bytes)
        x = (gen() % 91) | (gen() & 128);
    upload(a, bytes);
    std::vector<float> scales(R * K / 32);
    for (auto &x : scales)
        x = ldexpf(1.f, -3 - gen() % 6);
    upload(as, scales);
    hipEvent_t begin, end;
    CK(hipEventCreate(&begin));
    CK(hipEventCreate(&end));
    for (int tokens : {65, 66, 128, 256, 512, 1024, 2048, 131, 132, 393, 394, 1049, 1050}) {
        const int routes = tokens * 10;
        std::vector<std::vector<int>> rows(E);
        for (int i = 0; i < routes; i++) {
            int j = gen() % 512;
            if (j < E)
                rows[j].push_back(i);
        }
        std::vector<int> offsets, ids;
        for (auto &v : rows) {
            offsets.push_back(ids.size());
            ids.insert(ids.end(), v.begin(), v.end());
        }
        int count = ids.size();
        offsets.push_back(count);
        ids.resize(routes, -1);
        upload(off, offsets);
        upload(sort, ids);
        auto matrix = [](void *p, unsigned dt, long h, long width) {
            return RadTensor{p, dt, 2, {h, width}, {width, 1}};
        };
        RadTensor xx[10]{};
        xx[0] = matrix(a, RAD_F8E4M3, tokens, K);
        xx[1] = matrix(as, RAD_F32, tokens, K / 32);
        xx[4] = {sort, RAD_I32, 1, {routes}, {1}};
        xx[5] = {off, RAD_I32, 1, {E + 1}, {1}};
        xx[8] = matrix(q, RAD_F8E4M3, routes, N);
        xx[9] = matrix(qs, RAD_F32, routes, N / 32);
        uint8_t *wp[2] = {w, w + (E / 2) * N * K / 2}, *sp[2] = {s, s + (E / 2) * N * K / 32};
        for (int i = 0; i < 2; ++i) {
            if (use_ptr) {
                std::vector<uint8_t *> ww, ss;
                for (int j = 0; j < E / 2; j++) {
                    ww.push_back(wp[i] + j * N * K / 2);
                    ss.push_back(sp[i] + j * N * K / 32);
                }
                wp[i] = (uint8_t *)allocate<uint8_t *>(E / 2);
                sp[i] = (uint8_t *)allocate<uint8_t *>(E / 2);
                upload((uint8_t **)wp[i], ww);
                upload((uint8_t **)sp[i], ss);
            }
            xx[2 + 4 * i] = {wp[i], RAD_FP4E2M1, 3, {E / 2, N, K}, {use_ptr ? 0 : N * K, K, 1}};
            xx[3 + 4 * i] = {sp[i], RAD_E8M0, 3, {E / 2, N, K / 32}, {use_ptr ? 0 : N * K / 32, K / 32, 1}};
        }
        RadParam params[] = {{"N", RAD_P_INT, N},
                             {"K", RAD_P_INT, K},
                             {"n_expert", RAD_P_INT, E},
                             {"top_k", RAD_P_INT, 10},
                             {"a_order", RAD_P_STR, 0, 0, "token"},
                             {"limit", RAD_P_INT, 16},
                             {"group", RAD_P_INT, 128},
                             {"a_group", RAD_P_INT, 32},
                             {"no_zero_tail", RAD_P_INT, 1}};
        RadArgs args{};
        args.t = xx;
        args.n_t = 10;
        args.p = params;
        args.n_p = sizeof(params) / sizeof(params[0]);
        std::vector<unsigned char> ref(count * N + count * N / 32 * 4), cur(ref.size());
        for (int arm : {0, 1}) {
            CK(hipMemset(q, arm ? 0x5a : 0xa5, routes * N));
            CK(hipMemset(qs, arm ? 0x5a : 0xa5, routes * N / 32 * 4));
            std::vector<float> ms;
            for (int rep = 0; rep < 13; rep++) {
                CK(hipEventRecord(begin));
                if (launch[arm](&args, nullptr) != RAD_OK)
                    return 6;
                CK(hipGetLastError());
                CK(hipEventRecord(end));
                CK(hipEventSynchronize(end));
                float elapsed;
                CK(hipEventElapsedTime(&elapsed, begin, end));
                if (rep > 1)
                    ms.push_back(elapsed);
            }
            std::sort(ms.begin(), ms.end());
            CK(hipMemcpy(cur.data(), q, count * N, hipMemcpyDeviceToHost));
            CK(hipMemcpy(cur.data() + count * N, qs, count * N / 32 * 4, hipMemcpyDeviceToHost));
            if (!arm)
                ref = cur;
            size_t diffs = 0, nz = 0;
            for (size_t j = 0; j < cur.size(); j++) {
                diffs += ref[j] != cur[j];
                nz += cur[j] != 0;
            }
            printf("tokens %d rows %d arm %d median_ms %.5f unequal %zu nonzero %zu\n", tokens, count, arm,
                   ms[5], diffs, nz);
            fflush(stdout);
            errors += diffs != 0;
            if (!nz)
                return 3;
        }
        if (use_ptr) {
            for (int parity : {0, 1}) {
                CK(hipFree(wp[parity]));
                CK(hipFree(sp[parity]));
            }
        }
    }
    CK(hipEventDestroy(begin));
    CK(hipEventDestroy(end));
    for (void *data : std::vector<void *>{w, s, a, q, as, qs, off, sort})
        CK(hipFree(data));
    return errors;
}
