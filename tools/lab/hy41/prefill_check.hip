// ENG39. Exercise the registered gfx1100 implementation from each private
// runtime. The checked tile replay is standalone only. Compare all BF16 outputs
// including dropped routes, with distinct canaries for unwritten rows.
#include "r4d_args.h"
#include "rad_abi.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#define HY_CHECK
#define HY41_LOCAL_EXPERTS 172
#include "helper_w4.hip"
namespace {
#include "checked_tiles.h"
using namespace std;
void require(bool b, const char *s) {
    if (!b) {
        fprintf(stderr, "FAIL %s\n", s);
        exit(1);
    }
}
void check(hipError_t e) { require(e == hipSuccess, hipGetErrorString(e)); }
struct Arena {
    Arena() = default;
    Arena(const Arena &) = delete;
    Arena &operator=(const Arena &) = delete;
    vector<void *> mem;
    template <class T> T *alloc(size_t n) {
        T *d = nullptr;
        check(hipMalloc(&d, n * sizeof(T)));
        mem.push_back(d);
        return d;
    }
    template <class T> T *copy(const vector<T> &h) {
        auto *d = alloc<T>(h.size());
        check(hipMemcpy(d, h.data(), sizeof(T) * h.size(), hipMemcpyHostToDevice));
        return d;
    }
    ~Arena() {
        for (auto p : mem)
            check(hipFree(p));
    }
};
const RadKernelInfo *lookup(const char *lib) {
    void *handle = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "%s\n", dlerror());
        exit(1);
    }
    auto count = reinterpret_cast<decltype(&rad_kernel_count)>(dlsym(handle, "rad_kernel_count"));
    auto get = reinterpret_cast<decltype(&rad_kernel_at)>(dlsym(handle, "rad_kernel_at"));
    require(count && get, "exports");
    for (int i = 0; i < count(); i++) {
        const auto *k = get(i);
        if (k && !strcmp(k->name, "moe_gemm_w4a8_bc")) {
            require(k->launch && k->scratch && !k->init, "unexpected plugin hooks");
            return k;
        }
    }
    fprintf(stderr, "missing row\n");
    exit(1);
}
bool trial(const RadKernelInfo *kernels[], bool replay, int batch, int n, bool partial) {
    const bool down = n == 1536;
    const int k = 1536, top = 16, ne = 172, routes = batch * top, rows = down ? routes : batch;
    mt19937 rng(1342 + batch + n + partial);
    Arena d;
    vector<unsigned char> x(rows * k);
    for (auto &q : x) {
        q = rng() & 255;
        if ((q & 127) == 127)
            q--;
    }
    vector<float> as(rows * 12);
    for (auto &q : as)
        q = (1 + rng() % 250) * .000013f;
    vector<int> index(routes), off(ne + 1);
    iota(index.begin(), index.end(), 0);
    shuffle(index.begin(), index.end(), rng);
    int live = partial ? routes / 3 : routes;
    for (int i = 0; i < live; i++)
        off[1 + (partial && i % 5 == 0 ? 0 : rng() % ne)]++;
    partial_sum(off.begin(), off.end(), off.begin());
    vector<unsigned short> answer(n * routes), actual(n * routes);
    auto *out = d.alloc<unsigned short>(n * routes);
    RadTensor t[9] = {};
    t[0] = {d.copy(x), RAD_F8E4M3, 2, {rows, k}, {k, 1}};
    t[1] = {d.copy(as), RAD_F32, 2, {rows, 12}, {12, 1}};
    t[4] = {d.copy(index), RAD_I32, 1, {routes}, {1}};
    t[5] = {d.copy(off), RAD_I32, 1, {ne + 1}, {1}};
    t[8] = {out, RAD_BF16, 2, {routes, n}, {n, 1}};
    Guard guard{};
    for (int q : {2, 6}) {
        // Reuse 8 physical experts per class, shuffled pointer tables.
        vector<unsigned> w(8 * n * k / 8);
        for (auto &v : w)
            v = rng();
        vector<unsigned short> ws(8 * n * 12);
        for (auto &v : ws)
            v = 0x3b00 + (rng() % 256);
        auto *base = d.copy(w);
        auto *scale = d.copy(ws);
        vector<void *> wt(ne / 2), st(ne / 2);
        for (int j = 0; j < ne / 2; ++j) {
            int slot = rng() % 8;
            wt[j] = base + slot * n * k / 8;
            st[j] = scale + slot * n * 12;
        }
        memcpy(guard.weight[q / 2 - 1], wt.data(), sizeof(guard.weight[0]));
        memcpy(guard.weight[q / 2], st.data(), sizeof(guard.weight[0]));
        t[q] = {d.copy(wt), R4D_DT_MOEW4, 3, {ne / 2, n, k}, {0, k, 1}};
        t[q + 1] = {d.copy(st), RAD_BF16, 3, {ne / 2, n, 12}, {0, 12, 1}};
    }
    RadParam p[] = {RAD_INT("N", n),
                    RAD_INT("K", k),
                    RAD_INT("N_odd", n),
                    RAD_INT("K_odd", k),
                    RAD_INT("top_k", top),
                    RAD_INT("n_expert", ne),
                    RAD_INT("group", 128),
                    RAD_INT("a_group", 128),
                    RAD_STR("dtype", "w4a8"),
                    RAD_STR("a_order", down ? "sorted" : "token"),
                    RAD_INT("parts", down ? 1 : 2),
                    RAD_INT("M", batch)};
    RadArgs a{};
    a.p = p;
    a.n_p = sizeof(p) / sizeof(p[0]);
    a.t = t;
    a.n_t = 9;
    a.world_size = 3;
    a.rank = 1;
    auto scratch = max(kernels[0]->scratch(&a), kernels[1]->scratch(&a));
    require(scratch >= 0 && scratch < (1ll << 30), "scratch");
    a.scratch_bytes = scratch;
    if (scratch)
        a.scratch = d.alloc<char>(scratch);
    for (int i = 0; i < 9; i++)
        guard.args[i] = t[i].data;
    guard.width = n;
    guard.routes = routes;
    auto *g = replay ? d.copy(vector<Guard>{guard}) : nullptr;
    auto reset = [&]() { check(hipMemcpy(g, &guard, sizeof(guard), hipMemcpyHostToDevice)); };
    auto status = [&]() {
        unsigned r;
        check(hipMemcpy(&r, &g->error, sizeof(r), hipMemcpyDeviceToHost));
        return r;
    };
    auto checked = [&]() {
        auto table = [&](int i) {
            return Planes{(const uint4 *const *)t[i].data, (const unsigned short *const *)t[i + 1].data};
        };
        checked_tiles<<<dim3(n / 32, routes / 16 + 172), dim3(32)>>>(
            (unsigned *)t[0].data, (float *)t[1].data, table(2), table(6), (int *)t[5].data, out, n, down,
            (int *)t[4].data, routes, g, ~(unsigned long long)g);
        check(hipGetLastError());
    };
    if (replay && partial) {
        std::swap(guard.args[2], guard.args[3]);
        reset();
        checked();
        require(status() == 1, "launch guard");
        std::swap(guard.args[2], guard.args[3]);
        // Group zero always selects expert zero. Invalidate its range
        // without giving the test an invalid device address.
        int invalid = routes + 1;
        reset();
        check(hipMemcpy(t[5].data, &invalid, sizeof(invalid), hipMemcpyHostToDevice));
        checked();
        require(status() == 2, "offset guard");
        check(hipMemcpy(t[5].data, off.data(), sizeof(invalid), hipMemcpyHostToDevice));
        auto bak = guard.weight[0][0];
        guard.weight[0][0] = nullptr;
        reset();
        checked();
        require(status() == 256, "table guard");
        guard.weight[0][0] = bak;
        reset();
        if (!down) {
            int outside = routes;
            check(hipMemcpy(t[4].data, &outside, 4, hipMemcpyHostToDevice));
            checked();
            require(status() == 3, "route guard");
            check(hipMemcpy(t[4].data, index.data(), 4, hipMemcpyHostToDevice));
            reset();
        }
    }
    double us[2]{};
    for (int impl = 0; impl < 2; ++impl) {
        require(kernels[impl]->scratch(&a) >= 0, "scratch size");
        check(hipMemset(out, impl ? 0x11 : 0x22, n * routes * 2));
        auto run = [&]() {
            if (replay && impl) {
                checked();
                return;
            }
            int rc = kernels[impl]->launch(&a, nullptr);
            if (rc) {
                fprintf(stderr, "rc %d\n", rc);
                exit(1);
            }
        };
        run();
        check(hipDeviceSynchronize());
        auto &got = impl ? actual : answer;
        check(hipMemcpy(got.data(), out, n * routes * 2, hipMemcpyDeviceToHost));
        int iterations = batch >= 512 ? 8 : 24;
        // Reuse the exact operands for a short stress test. Check the last
        // result too, outside the time measurement.
        check(hipMemset(out, impl ? 0x33 : 0x44, n * routes * 2));
        check(hipDeviceSynchronize());
        auto start = chrono::steady_clock::now();
        for (int i = 0; i < iterations; i++)
            run();
        check(hipDeviceSynchronize());
        us[impl] = chrono::duration<double, micro>(chrono::steady_clock::now() - start).count() / iterations;
        vector<unsigned short> repeated(n * routes);
        check(hipMemcpy(repeated.data(), out, n * routes * 2, hipMemcpyDeviceToHost));
        if (replay)
            require(status() == 0, "guard flagged");
        require(repeated == got, "unstable repeat");
    }
    size_t bad = 0, nz = 0;
    double den = 0, err = 0, peak = 0;
    auto value = [](unsigned short v) { return double(__builtin_bit_cast(float, unsigned(v) << 16)); };
    for (size_t i = 0; i < answer.size(); i++) {
        bad += answer[i] != actual[i];
        nz += answer[i] != 0;
        const double ref = value(answer[i]), diff = value(actual[i]) - ref;
        den += ref * ref;
        err += diff * diff;
        peak = max(peak, abs(diff));
        require((answer[i] & 0x7f80) != 0x7f80, "finite reference");
        require((actual[i] & 0x7f80) != 0x7f80, "finite");
    }
    printf("%d %d %d %zu %zu %.2f %.2f %.9g %.9g\n", batch, n, live, answer.size(), bad, us[0], us[1], peak,
           err / den);
    fflush(stdout);
    require(nz > 0 && den > 0, "nonzero");
    return bad == 0;
}
} // namespace

int main(int argc, char **argv) {
    require(argc == 3, "control candidate|--checked-tiles");
    check(hipSetDevice(0));
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, 0));
    require(string(props.gcnArchName).substr(0, 7) == "gfx1100", "expected gfx1100");
    const bool replay = string(argv[2]) == "--checked-tiles";
    const RadKernelInfo *ref = lookup(argv[1]);
    const RadKernelInfo *k[] = {ref, replay ? ref : lookup(argv[2])};
    require(replay || k[0]->launch != k[1]->launch, "expected two distinct implementations");
    puts("batch width live outputs mismatches control_us candidate_us max_abs nmse");
    bool exact = true;
    for (int m : {9, 17, 32, 128, 255, 512, 1024})
        for (int n : {3072, 1536})
            for (bool p : {true, false})
                exact &= trial(k, replay, m, n, p);
    require(exact, "output");
    puts("COMPARE_PASS");
}
