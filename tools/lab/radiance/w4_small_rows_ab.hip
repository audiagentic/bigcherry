// RUM26 S3a: the owned W4 Gemv kernel against libr2d-bc's owned W4 OutputLane row kernel (and a library's own row, --stock-lib), on identical operands.
// Since S3c the helper's private kernel (lane_moe_gemv_w4h2) is gone: arms A and A2 are the Gemv kernel itself (moe_w4_gemv_rows.h), the former private kernel moved unchanged,
// so A2/A is the timing spread, the "gemv" arm repeats A, and "equal" against A is a check of the plugin's row (--stock-lib) against the kernel. Tables recorded before S3c
// (moe-remote/w4_gemv_bands/*.table) carry the bit-equality of the moved kernel with the private one.
//
// One card, no container: the operands are synthetic (random W4NL64 codes, E4M3 scales and activations), the routing is M tokens
// over E experts at top_k. Both kernels take the same argument list and read the same stored weights, so each M is launched
// through both and the outputs compared on the host (bit equality; the two orders of summation are not claimed equal, so the
// relative L2 and the largest absolute difference are reported as well). Timing is device time over event-bracketed batches; the
// private kernel is run twice as arms A and A2, and the A/A2 ratio is the spread any other ratio must clear.
//
//   w4_small_rows_ab --arch gfxNNNN [--stock-lib PATH/libr4d.so] [--experts E] [--top-k T] [--n N] [--k K] [--batches B] [--reps R] [--ms 1,2,4,8,9]
// Both forms are run per M: GU (token rows, two stacked parts, N = gate+up) and DN (routed rows, one part).
// --arch picks the card whose gcnArchName starts with it (a whole-machine lease shows every card, and a binary built for one
// arch has no code object on another, which crashes at the first launch), and the run stops if no card matches.
// --stock-lib adds a third arm: libr4d's own moe_gemm_w4a8 row (the one selection picks on gfx1100/gfx1201) launched through the
// plugin ABI on the same operands; its columns are stock us, stock/A, and its bit equality and rel_l2 against A.
// The fourth arm is the owned row's Gemv form (lane_moe_rows_w4_gemv, the private kernel moved into libr2d-bc): its columns are us,
// gemv/A and whether its output is bit for bit A's, which is the gate for the move.
// Output: one line per (form, M): us/call for A, A2 and the row, row/A, A2/A, bit-equal, rel_l2, max_abs.
#include "moe_remote_shm.h"
#include "moe_lane_common.h"
#include "../../../engines/radiance/components/libr2d-bc/r2_w4_rows.hip"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define HIP(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(2); } } while (0)

struct Cfg { std::string arch, stock_lib, stock_row = "moe_gemm_w4a8"; int experts = 128, top_k = 8, n = 1024, k = 2048, batches = 12, reps = 50; std::vector<int> ms{1, 2, 4, 8, 9, 12, 16, 24, 28, 30, 32, 48, 64}; };

static uint8_t e4m3_small(std::mt19937& g) {   // finite, magnitude within about 2^-2..2^2
    const uint32_t e = 5 + g() % 4, m = g() % 8, s = g() & 1u;
    return uint8_t((s << 7) | (e << 3) | m);
}

struct Bufs {
    uint8_t* aq; float* as; int32_t *sorted, *off; void **c0, **s0, **c1, **s1; uint16_t* out; std::vector<void*> owned;
};

static int g_wgp = 0;
// libr4d's plugin-private dtype of the four-bit expert code plane (R4D_DT_MOEW4 = RAD_DT_PLUGIN_BASE + 7, libr4d/r4d_args.h): the stock row refuses RAD_U4
constexpr uint32_t kDtMoeW4 = RAD_DT_PLUGIN_BASE + 7;
struct Stock { const RadKernelInfo* info = nullptr; RadArgs args{}; void* scratch = nullptr; };

template <bool TOKEN>
static float time_one(const char* which, const Cfg& c, int M, const Bufs& b, uint32_t out_rows, int row, const Stock* stock, int a_stride, uint32_t out_stride,
                      uint32_t part_pitch, uint32_t routed, std::vector<uint16_t>* result) {
    const uint32_t n = c.n, k = c.k, E = c.experts;
    const uint32_t nmax = n;
    int stock_rc = RAD_OK;
    auto launch = [&]() {
        if (row == 2) {
            const int rc = stock->info->launch(&stock->args, (RadStream) nullptr);
            if (rc != RAD_OK) { stock_rc = rc; return; }
        } else if (row == 3) {
            hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_gemv<TOKEN>), dim3(routed, (n + 63) / 64), dim3(256), k * 2u + (k / 128u) * 4u, nullptr,
                b.aq, b.as, b.sorted, b.off, (uint32_t)c.top_k, b.c0, b.s0, b.c1, b.s1, n, n, k, k, (uint32_t)a_stride, out_stride, b.out, part_pitch, E);
        } else if (row == 1) {
            hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_outputlane<TOKEN, r3_moe_gpu::kOutputLaneRB>), dim3(E, nmax / r3_moe_gpu::kOutputLaneN),
                dim3(r3_moe_gpu::kOutputLaneN), 0, nullptr, b.aq, b.as, b.sorted, b.off, (uint32_t)c.top_k, b.c0, b.s0, b.c1, b.s1, n, n, k, k,
                (uint32_t)a_stride, out_stride, b.out, part_pitch);
        } else {   // arms A and A2: the Gemv kernel, as the gemv arm
            hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_gemv<TOKEN>), dim3(routed, (n + 63) / 64), dim3(256), k * 2u + (k / 128u) * 4u, nullptr,
                b.aq, b.as, b.sorted, b.off, (uint32_t)c.top_k, b.c0, b.s0, b.c1, b.s1, n, n, k, k, (uint32_t)a_stride, out_stride, b.out, part_pitch, E);
        }
    };
    (void)out_rows;
    std::printf("  arm %s M=%d: first launch\n", which, M);
    HIP(hipMemset(b.out, 0, size_t(out_rows) * out_stride * 2));
    launch(); HIP(hipGetLastError()); HIP(hipDeviceSynchronize());
    if (stock_rc != RAD_OK) {
        std::printf("  arm %s M=%d: row %s refused the launch: %d (%s); RAD_R4D_TRACE names the check where the library has one\n", which, M, stock->info->name, stock_rc, rad_strerror(stock_rc));
        return -1.f;
    }
    std::printf("  arm %s M=%d: first launch done, timing\n", which, M);
    if (result) { result->resize(size_t(out_rows) * out_stride); HIP(hipMemcpy(result->data(), b.out, result->size() * 2, hipMemcpyDeviceToHost)); }
    for (int i = 0; i < 300; ++i) launch();   // clocks ramp on the first launches: the batches below start warm
    HIP(hipDeviceSynchronize());
    hipEvent_t t0, t1; HIP(hipEventCreate(&t0)); HIP(hipEventCreate(&t1));
    std::vector<float> us;
    for (int bt = 0; bt < c.batches; ++bt) {
        HIP(hipEventRecord(t0, nullptr));
        for (int r = 0; r < c.reps; ++r) launch();
        HIP(hipGetLastError());
        HIP(hipEventRecord(t1, nullptr)); HIP(hipEventSynchronize(t1));
        float ms = 0; HIP(hipEventElapsedTime(&ms, t0, t1)); us.push_back(ms * 1000.f / c.reps);
    }
    HIP(hipEventDestroy(t0)); HIP(hipEventDestroy(t1));
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

static float bf16(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }

template <bool TOKEN>
static void run_form(const Cfg& c, const char* name, std::mt19937& g, const RadKernelInfo* stock_lib) {
    const int E = c.experts, n = c.n, k = c.k;
    // Weights: one table of E experts (class = e & 1 -> code0/code1 at e >> 1; both classes share the geometry).
    std::vector<void*> code[2], scale[2], owned;
    for (int cl = 0; cl < 2; ++cl) { code[cl].assign((E + 1) / 2, nullptr); scale[cl].assign((E + 1) / 2, nullptr); }
    const size_t cb = size_t(n) * k / 2, sb = size_t(n) * k / 64;
    std::vector<uint8_t> hc(cb), hs(sb);
    for (int e = 0; e < E; ++e) {
        for (auto& v : hc) v = uint8_t(g()); for (auto& v : hs) v = e4m3_small(g);
        void *dc, *ds; HIP(hipMalloc(&dc, cb)); HIP(hipMalloc(&ds, sb));
        HIP(hipMemcpy(dc, hc.data(), cb, hipMemcpyHostToDevice)); HIP(hipMemcpy(ds, hs.data(), sb, hipMemcpyHostToDevice));
        code[e & 1][e >> 1] = dc; scale[e & 1][e >> 1] = ds; owned.push_back(dc); owned.push_back(ds);
    }
    auto table = [&](std::vector<void*>& v) { void* d; HIP(hipMalloc(&d, v.size() * sizeof(void*))); HIP(hipMemcpy(d, v.data(), v.size() * sizeof(void*), hipMemcpyHostToDevice)); owned.push_back(d); return (void**)d; };
    Bufs b{}; b.c0 = table(code[0]); b.c1 = table(code[1]); b.s0 = table(scale[0]); b.s1 = table(scale[1]);
    const uint32_t part_pitch = TOKEN ? n / 2 : 0, out_stride = n;
    std::printf("%s experts=%d top_k=%d N=%d K=%d (us per call, median of %d batches x %d)\n", name, E, c.top_k, n, k, c.batches, c.reps);
    std::printf("%-3s %7s %9s %9s %9s %8s %8s %5s %10s %10s\n", "M", "routed", "A us", "A2 us", "row us", "row/A", "A2/A", "equal", "rel_l2", "max_abs");
    for (int M : c.ms) {
        const uint32_t routed = uint32_t(M) * c.top_k;
        // Routing: each token picks top_k distinct experts; rows are grouped by expert (sorted holds token*top_k+slot, off the prefix).
        std::vector<std::vector<int32_t>> per(E);
        for (int t = 0; t < M; ++t) {
            std::vector<int> pool(E); for (int i = 0; i < E; ++i) pool[i] = i; std::shuffle(pool.begin(), pool.end(), g);
            for (int s = 0; s < c.top_k; ++s) per[pool[s]].push_back(t * c.top_k + s);
        }
        std::vector<int32_t> sorted, off(E + 1, 0);
        for (int e = 0; e < E; ++e) { for (auto r : per[e]) sorted.push_back(r); off[e + 1] = int32_t(sorted.size()); }
        const int arows = TOKEN ? M : int(routed), a_stride = k;
        std::vector<uint8_t> aq(size_t(arows) * a_stride); std::vector<float> as(size_t(arows) * (k / 128));
        for (auto& v : aq) v = e4m3_small(g); for (auto& v : as) v = 0.25f + float(g() % 100) / 100.f;
        HIP(hipMalloc(&b.aq, aq.size())); HIP(hipMalloc(&b.as, as.size() * 4)); HIP(hipMalloc(&b.sorted, sorted.size() * 4)); HIP(hipMalloc(&b.off, off.size() * 4));
        HIP(hipMemcpy(b.aq, aq.data(), aq.size(), hipMemcpyHostToDevice)); HIP(hipMemcpy(b.as, as.data(), as.size() * 4, hipMemcpyHostToDevice));
        HIP(hipMemcpy(b.sorted, sorted.data(), sorted.size() * 4, hipMemcpyHostToDevice)); HIP(hipMemcpy(b.off, off.data(), off.size() * 4, hipMemcpyHostToDevice));
        HIP(hipMalloc(&b.out, size_t(routed) * out_stride * 2));
        std::vector<uint16_t> ya, ya2, yr;
        Stock st;
        if (stock_lib) {
            st.info = stock_lib;
            static RadParam plist[16];
            int np = 0;
            plist[np++] = RAD_INT("M", M); plist[np++] = RAD_INT("N", n); plist[np++] = RAD_INT("K", k);
            plist[np++] = RAD_INT("n_expert", E); plist[np++] = RAD_INT("top_k", c.top_k); plist[np++] = RAD_INT("group", 128);
            plist[np++] = RAD_STR("a_order", TOKEN ? "token" : "sorted"); plist[np++] = RAD_STR("dtype", "w4nl64a8h");
            plist[np++] = RAD_INT("N_odd", n); plist[np++] = RAD_INT("K_odd", k); plist[np++] = RAD_INT("parts", TOKEN ? 2 : 1);
            static RadTensor t[10];
            std::memset(t, 0, sizeof t);
            auto mat = [&](RadTensor& d, void* data, uint32_t dt, int rank, int64_t s0, int64_t s1, int64_t s2, int64_t st0, int64_t st1, int64_t st2) {
                d.data = data; d.dtype = dt; d.rank = rank; d.shape[0] = s0; d.shape[1] = s1; d.shape[2] = s2; d.stride[0] = st0; d.stride[1] = st1; d.stride[2] = st2;
            };
            const int64_t even = (E + 1) / 2, odd = E / 2;
            mat(t[0], b.aq, RAD_F8E4M3, 2, arows, k, 0, a_stride, 1, 0);
            mat(t[1], b.as, RAD_F32, 2, arows, k / 128, 0, k / 128, 1, 0);
            mat(t[2], b.c0, kDtMoeW4, 3, even, n, k, 0, k, 1);
            mat(t[3], b.s0, RAD_F8E4M3, 3, even, n, k / 64, 0, k / 64, 1);
            mat(t[4], b.sorted, RAD_I32, 1, (int64_t)routed, 0, 0, 1, 0, 0);
            mat(t[5], b.off, RAD_I32, 1, E + 1, 0, 0, 1, 0, 0);
            mat(t[6], b.c1, kDtMoeW4, 3, odd, n, k, 0, k, 1);
            mat(t[7], b.s1, RAD_F8E4M3, 3, odd, n, k / 64, 0, k / 64, 1);
            mat(t[8], b.out, RAD_BF16, 2, (int64_t)routed, n, 0, n, 1, 0);
            st.args = RadArgs{t, 10, plist, np, nullptr, 0, nullptr, 0, 1, -1, g_wgp};
            const int64_t sb = st.info->scratch ? st.info->scratch(&st.args) : 0;
            if (sb > 0) { HIP(hipMalloc(&st.scratch, (size_t)sb)); st.args.scratch = st.scratch; st.args.scratch_bytes = sb; }
        }
        const float ta = time_one<TOKEN>("A", c, M, b, routed, 0, nullptr, a_stride, out_stride, part_pitch, routed, &ya);
        const float tr = time_one<TOKEN>("row", c, M, b, routed, 1, nullptr, a_stride, out_stride, part_pitch, routed, &yr);
        const float ta2 = time_one<TOKEN>("A2", c, M, b, routed, 0, nullptr, a_stride, out_stride, part_pitch, routed, &ya2);
        std::vector<uint16_t> yg;
        const float tg = time_one<TOKEN>("gemv", c, M, b, routed, 3, nullptr, a_stride, out_stride, part_pitch, routed, &yg);
        const bool gemv_equal = yg.size() == ya.size() && std::memcmp(ya.data(), yg.data(), ya.size() * 2) == 0;
        float ts = 0; std::vector<uint16_t> ys;
        if (stock_lib) ts = time_one<TOKEN>("stock", c, M, b, routed, 2, &st, a_stride, out_stride, part_pitch, routed, &ys);
        if (st.scratch) HIP(hipFree(st.scratch));
        const bool equal = ya.size() == yr.size() && std::memcmp(ya.data(), yr.data(), ya.size() * 2) == 0 && std::memcmp(ya.data(), ya2.data(), ya.size() * 2) == 0;
        double d2 = 0, r2 = 0, mx = 0;
        for (size_t i = 0; i < ya.size(); ++i) { const double x = bf16(ya[i]), y = bf16(yr[i]); d2 += (x - y) * (x - y); r2 += x * x; mx = std::max(mx, std::fabs(x - y)); }
        std::printf("%-3d %7u %9.2f %9.2f %9.2f %8.3f %8.3f %5s %10.3e %10.3e", M, routed, ta, ta2, tr, tr / ta, ta2 / ta, equal ? "yes" : "no",
                    r2 > 0 ? std::sqrt(d2 / r2) : 0.0, mx);
        std::printf("   gemv %9.2f %8.3f %5s", tg, tg / ta, gemv_equal ? "yes" : "NO");
        if (stock_lib && ts < 0) {
            std::printf("   stock refused");
        } else if (stock_lib) {
            double e2 = 0; for (size_t i = 0; i < ya.size(); ++i) { const double x = bf16(ya[i]), y = bf16(ys[i]); e2 += (x - y) * (x - y); }
            std::printf("   stock %9.2f %8.3f %5s %10.3e", ts, ts / ta, std::memcmp(ya.data(), ys.data(), ya.size() * 2) == 0 ? "yes" : "no", r2 > 0 ? std::sqrt(e2 / r2) : 0.0);
        }
        std::printf("\n");
        for (void* p : {(void*)b.aq, (void*)b.as, (void*)b.sorted, (void*)b.off, (void*)b.out}) HIP(hipFree(p));
    }
    for (void* p : owned) HIP(hipFree(p));
}

int main(int argc, char** argv) {
    Cfg c;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--arch") c.arch = argv[i + 1];
        else if (a == "--stock-lib") c.stock_lib = argv[i + 1];
        else if (a == "--stock-row") c.stock_row = argv[i + 1];
        else if (a == "--experts") c.experts = std::atoi(argv[i + 1]);
        else if (a == "--top-k") c.top_k = std::atoi(argv[i + 1]);
        else if (a == "--n") c.n = std::atoi(argv[i + 1]);
        else if (a == "--k") c.k = std::atoi(argv[i + 1]);
        else if (a == "--batches") c.batches = std::atoi(argv[i + 1]);
        else if (a == "--reps") c.reps = std::atoi(argv[i + 1]);
        else if (a == "--ms") { c.ms.clear(); std::string s = argv[i + 1]; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); c.ms.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; } }
        else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    if (c.n % 256 || c.k % 128 || c.experts % 2 || c.top_k > c.experts) { std::fprintf(stderr, "N %% 256, K %% 128, even experts, top_k <= experts\n"); return 2; }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (c.arch.empty()) { std::fprintf(stderr, "--arch gfxNNNN is required\n"); return 2; }
    int count = 0; HIP(hipGetDeviceCount(&count));
    int dev = -1; hipDeviceProp_t prop{};
    for (int d = 0; d < count && dev < 0; ++d) {
        hipDeviceProp_t q{}; HIP(hipGetDeviceProperties(&q, d));
        if (std::string(q.gcnArchName).rfind(c.arch, 0) == 0) { dev = d; prop = q; }
    }
    if (dev < 0) { std::fprintf(stderr, "no visible card is %s (%d visible): nothing to run\n", c.arch.c_str(), count); return 2; }
    // A plugin library carries code objects for its own cards only (libr4d.so: gfx1201; libr3d.so: gfx1100), and HIP loads a library's
    // code for every visible card at its first launch, so with the stock arm the process re-executes seeing only the card under test.
    if (!c.stock_lib.empty() && count > 1 && !std::getenv("W4AB_ONE_CARD")) {
        setenv("HIP_VISIBLE_DEVICES", std::to_string(dev).c_str(), 1);
        setenv("W4AB_ONE_CARD", "1", 1);
        std::printf("stock arm: %d cards visible, restarting with only device %d (%s)\n", count, dev, prop.gcnArchName);
        execv("/proc/self/exe", argv);
        std::fprintf(stderr, "cannot restart with one card visible\n");
        return 2;
    }
    HIP(hipSetDevice(dev));
    g_wgp = prop.multiProcessorCount;
    if (!c.stock_lib.empty()) setenv("RAD_R4D_TRACE", "1", 0);
    std::printf("device %d %s\n", dev, prop.gcnArchName);
    const RadKernelInfo* stock = nullptr;
    if (!c.stock_lib.empty()) {
        void* h = dlopen(c.stock_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) { std::fprintf(stderr, "dlopen %s: %s\n", c.stock_lib.c_str(), dlerror()); return 2; }
        auto count_fn = (int (*)())dlsym(h, "rad_kernel_count"); auto at_fn = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        if (!count_fn || !at_fn) { std::fprintf(stderr, "%s exports no kernel rows\n", c.stock_lib.c_str()); return 2; }
        if (auto open_fn = (int (*)())dlsym(h, "rad_plugin_open")) open_fn();
        for (int i = 0; i < count_fn() && !stock; ++i) if (std::string(at_fn(i)->name) == c.stock_row) stock = at_fn(i);
        if (!stock) { std::fprintf(stderr, "no %s row in %s\n", c.stock_row.c_str(), c.stock_lib.c_str()); return 2; }
    }
    std::mt19937 g(12345);
    run_form<true>(c, "GU", g, stock);
    run_form<false>(c, "DN", g, stock);
    return 0;
}
