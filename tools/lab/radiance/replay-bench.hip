/* One-card, no-engine replay of the helper pass's stages, to find which stage makes the native pass's bytes differ from the private lane's.
 *
 * Fixtures are generated here (seeded), not captured: W4 expert tables of the real size with finite random scale bytes, an E4M3 activation pair,
 * and routes of `rows` tokens x top_k distinct experts, each in a second variant whose route weights carry full f32 mantissas. For each live row
 * count R the same operands go through three arms, stage by stage, and every stage's output is FNV-hashed:
 *   P    private lane: the registry GEMV rows with M = R, lane_gated_quant<true>, lane_reduce_tokens_v
 *   NR   native pass declared at the live rows: the registry rows with M = R, the plugin quantiser and moe_gather
 *   N4K  native pass declared at the large-lane capacity: the same rows with the M parameter = 4096 (--declared-m), operands live-sized, and
 *        again with operands sized to the capacity (only the first R tokens live)
 * Stage 1 gate/up, 2 quantiser (codes, scales), 3 down, 4 combine (bf16 rows). Every arm takes the PRIVATE arm's previous stage as input
 * (isolating the stage) and, separately, its own (the whole chain). A stage line says equal / DIFFER against P for the same input.
 *
 * Usage: replay-bench --lib /path/libr3d-bc.so|libr2d-bc.so [--rows 1,4,5,12] [--top-k 10] [--hidden 2560] [--mid 640] [--experts 256] [--declared-m 4096]
 */
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define R3MOE_NATIVE_PREQUEUE 1
#include "rad_abi.h"
#include "moe_remote_shm.h"
#include "moe_lane_common.h"
#include "moe_lane_host.h"
#include "moe_row_params.h"
#include "moe_lane_quant.h"
#include "moe_lane_reduce.h"

using namespace r3_moe_gpu;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

namespace {

struct Row { const RadKernelInfo* info = nullptr; };

const RadKernelInfo* find_row(void* lib, const char* op, const char* name_part) {
    auto count = (int (*)(void))dlsym(lib, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(lib, "rad_kernel_at");
    if (!count || !at) { std::fprintf(stderr, "no rad_kernel_count/at in the library\n"); std::exit(2); }
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* r = at(i);
        if (r && !std::strcmp(r->op, op) && std::strstr(r->name, name_part)) return r;
    }
    std::fprintf(stderr, "row %s/%s not found\n", op, name_part);
    std::exit(2);
}

size_t dtype_bytes(uint32_t dt, int64_t n) { return (size_t)rad_dtype_bytes(dt, n); }

inline RadParam ps_str(const char* key, const char* v) { return ps(key, v); }

/* The operands of a row at these params, drawn as its opd_shape hooks describe. */
struct Operands {
    std::vector<RadTensor> t;
    std::vector<void*> mem;
    ~Operands() { for (void* p : mem) (void)hipFree(p); }
};

void build(const RadKernelInfo* r, const std::vector<RadParam>& ps, Operands& o, std::mt19937& rng) {
    if (!r->opd_shape) { std::fprintf(stderr, "%s has no opd_shape\n", r->name); std::exit(2); }
    int64_t prev_lead = 0;
    for (int i = 0; i < 16; ++i) {
        RadOpdDesc d{};
        const int rc = r->opd_shape(ps.data(), (int)ps.size(), i, &d);
        if (rc != RAD_OK) break;
        RadTensor t{};
        t.dtype = d.dtype; t.rank = d.rank;
        int64_t numel = 1;
        for (uint32_t k = 0; k < d.rank; ++k) { t.shape[k] = d.shape[k]; numel *= d.shape[k]; }
        int64_t stride = 1;
        for (int k = (int)d.rank - 1; k >= 0; --k) { t.stride[k] = stride; stride *= t.shape[k]; }
        if (!(d.flags & RAD_OPD_F_ABSENT) && numel > 0) {
            const size_t bytes = std::max<size_t>(dtype_bytes(d.dtype, numel), 16);
            void* dev = nullptr; CK(hipMalloc(&dev, bytes + 64)); CK(hipMemset(dev, 0, bytes + 64));
            std::vector<uint8_t> host(bytes);
            if (d.fill == RAD_FILL_INDEX) {
                const int64_t lim = d.idx_max > 0 ? d.idx_max : std::max<int64_t>(prev_lead, 1);
                int32_t* p = (int32_t*)host.data();
                const int64_t cnt = (int64_t)bytes / 4;
                if (d.idx_const >= 0) for (int64_t k = 0; k < cnt; ++k) p[k] = (int32_t)d.idx_const;
                else if (d.flags & RAD_OPD_F_IDX_UNIQUE) { std::vector<int32_t> perm(lim); for (int64_t k = 0; k < lim; ++k) perm[k] = (int32_t)k; std::shuffle(perm.begin(), perm.end(), rng); for (int64_t k = 0; k < cnt; ++k) p[k] = perm[k % lim]; }
                else for (int64_t k = 0; k < cnt; ++k) p[k] = (int32_t)(rng() % lim);
            } else {
                for (size_t k = 0; k < bytes; ++k) host[k] = (uint8_t)rng();
                if (d.dtype == RAD_F32) { float* p = (float*)host.data(); std::uniform_real_distribution<float> u(0.01f, 1.0f); for (size_t k = 0; k < bytes / 4; ++k) p[k] = u(rng); }
                if (d.dtype == RAD_BF16) { uint16_t* p = (uint16_t*)host.data(); std::uniform_real_distribution<float> u(-1.0f, 1.0f); for (size_t k = 0; k < bytes / 2; ++k) { float f = u(rng); uint32_t b; std::memcpy(&b, &f, 4); p[k] = (uint16_t)(b >> 16); } }
            }
            CK(hipMemcpy(dev, host.data(), bytes, hipMemcpyHostToDevice));
            t.data = dev; o.mem.push_back(dev);
        }
        prev_lead = d.rank ? d.shape[0] : 1;
        o.t.push_back(t);
    }
}

}  // namespace



namespace {

uint64_t fnv(const std::vector<uint8_t>& v, size_t n = SIZE_MAX) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < std::min(n, v.size()); ++i) { h ^= v[i]; h *= 1099511628211ull; }
    return h;
}
std::vector<uint8_t> pull(const void* dev, size_t bytes) { std::vector<uint8_t> h(bytes); CK(hipMemcpy(h.data(), dev, bytes, hipMemcpyDeviceToHost)); return h; }
void* push(const void* host, size_t bytes, size_t pad = 256) { void* d; CK(hipMalloc(&d, bytes + pad)); CK(hipMemset(d, 0, bytes + pad)); if (host && bytes) CK(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice)); return d; }

struct Cfg { int top_k, hidden, mid, experts, declared_m; };
struct Cls { int64_t N, K; const char* order; int parts; void *w[2], *ws[2]; };
struct Tables { Cls gu, dn; };
struct Fixture { int rows; std::vector<uint8_t> aq; std::vector<float> as; std::vector<int32_t> sorted, off; std::vector<float> ew[2]; };
struct Stage { std::vector<uint8_t> gu, qcodes, qscales, down; std::vector<uint8_t> out[2]; std::string gu_row, dn_row; };
enum Arm { P, NR, D1, D2 };
const char* arm_name[] = {"P   private lane", "NR  native, declared at live rows", "D1  native, M=declared, live operands", "D2  native, M=declared, capacity operands"};

std::vector<void*> g_keep;
void* g_lib; hipStream_t g_s; std::mt19937 g_rng(5);

void table(int cnt, int64_t bytes, bool scales, void** dev) {
    std::vector<uint8_t> host(bytes);
    for (auto& b : host) { b = (uint8_t)g_rng(); if (scales) b &= 0x77; }   /* finite, positive E4M3 scale bytes */
    std::vector<void*> ptrs(cnt);
    for (int i = 0; i < cnt; ++i) { void* p; CK(hipMalloc(&p, bytes + 256)); CK(hipMemcpy(p, host.data(), bytes, hipMemcpyHostToDevice)); ptrs[i] = p; g_keep.push_back(p); }
    CK(hipMalloc(dev, cnt * sizeof(void*))); g_keep.push_back(*dev); CK(hipMemcpy(*dev, ptrs.data(), cnt * sizeof(void*), hipMemcpyHostToDevice));
}
RadTensor table_t(void* tab, uint32_t dt, int cnt, int64_t nn, int64_t kk) { RadTensor t = tensor(tab, dt, {cnt, nn, kk}); t.stride[0] = 0; return t; }

/* The moe_gemm_q row as both lanes launch it: M = the declared rows, operands as given. Returns the row name used. */
std::string gemm(Cls& c, bool is_gu, const Cfg& cf, int declared_m, int64_t a_rows, int64_t y_routes, const void* aq, const void* as, const void* so, const void* of, void* y) {
    auto count = (int (*)(void))dlsym(g_lib, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(g_lib, "rad_kernel_at");
    const int even = (cf.experts + 1) / 2, odd = cf.experts / 2;
    const int64_t a_cols = is_gu ? cf.hidden : cf.mid;
    std::vector<RadTensor> ts = { tensor((void*)aq, RAD_F8E4M3, {a_rows, a_cols}), tensor((void*)as, RAD_F32, {a_rows, a_cols / 128}),
        table_t(c.w[0], RAD_I4, even, c.N, c.K), table_t(c.ws[0], RAD_F8E4M3, even, c.N, c.K / 64),
        tensor((void*)so, RAD_I32, {y_routes}), tensor((void*)of, RAD_I32, {cf.experts + 1}),
        table_t(c.w[1], RAD_I4, std::max(odd, 1), c.N, c.K), table_t(c.ws[1], RAD_F8E4M3, std::max(odd, 1), c.N, c.K / 64),
        tensor(y, RAD_BF16, {y_routes, c.N}) };
    std::vector<RadParam> ps = { pi("M", declared_m), pi("N", c.N), pi("K", c.K), pi("N_odd", c.N), pi("K_odd", c.K), pi("parts", c.parts), pi("n_expert", cf.experts),
                                 pi("top_k", cf.top_k), pi("group", 128), ps_str("a_order", c.order), ps_str("dtype", "w4nl64a8h") };
    Buffer scratch; std::string why;
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* r = at(i);
        if (!r || std::strcmp(r->op, "moe_gemm_q") || !r->launch) continue;
        RadArgs a{}; a.t = ts.data(); a.n_t = (int)ts.size(); a.p = ps.data(); a.n_p = (int)ps.size(); a.world_size = 1;
        if (r->scratch) { const int64_t need = r->scratch(&a); if (need < 0) { why += std::string(r->name) + ": scratch " + std::to_string(need) + "; "; continue; } if (need > 0 && !scratch.ensure((size_t)need)) { why += std::string(r->name) + ": scratch alloc " + std::to_string(need) + " failed; "; continue; } a.scratch = scratch.p; a.scratch_bytes = (int64_t)scratch.bytes; }
        const int rc = r->launch(&a, (RadStream)g_s);
        if (rc == RAD_OK) { const hipError_t he = hipStreamSynchronize(g_s); if (he == hipSuccess) return r->name; why += std::string(r->name) + ": sync " + hipGetErrorString(he) + "; "; }
        else why += std::string(r->name) + ": launch rc=" + std::to_string(rc) + "; ";
        (void)hipGetLastError();
    }
    std::fprintf(stderr, "  [moe_gemm_q M=%d a_rows=%lld y_rows=%lld] %s\n", declared_m, (long long)a_rows, (long long)y_routes, why.c_str());
    return "(no row took this geometry)";
}

const RadKernelInfo* find_row2(const char* op) {
    auto count = (int (*)(void))dlsym(g_lib, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(g_lib, "rad_kernel_at");
    for (int i = 0; i < count(); ++i) { const RadKernelInfo* r = at(i); if (r && !std::strcmp(r->op, op)) return r; }
    std::fprintf(stderr, "row %s not found\n", op); std::exit(2);
}
void launch_row(const RadKernelInfo* r, Operands& o, std::vector<RadParam>& p) {
    Buffer scratch;
    RadArgs a{}; a.t = o.t.data(); a.n_t = (int)o.t.size(); a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1;
    if (r->scratch) { const int64_t need = r->scratch(&a); if (need > 0 && !scratch.ensure((size_t)need)) std::exit(3); a.scratch = scratch.p; a.scratch_bytes = (int64_t)scratch.bytes; }
    const int rc = r->launch(&a, (RadStream)g_s);
    if (rc != RAD_OK) { std::fprintf(stderr, "%s launch rc=%d\n", r->name, rc); std::exit(4); }
    CK(hipStreamSynchronize(g_s));
}

Stage run_arm(Arm arm, const Cfg& cf, Tables& tb, const Fixture& fx, const Stage* feed) {
    Stage st;
    const int R = fx.rows, routes = R * cf.top_k, nkb = (cf.mid + 127) / 128;
    const int declared = arm >= D1 ? cf.declared_m : R;
    const bool cap = arm == D2;
    const int a_rows_cap = cap ? declared : R, y_rows = cap ? declared * cf.top_k : routes;
    /* ---- stage 1: gate/up */
    {
        std::vector<uint8_t> aq((size_t)a_rows_cap * cf.hidden, 0x38); std::memcpy(aq.data(), fx.aq.data(), fx.aq.size());
        std::vector<float> as((size_t)a_rows_cap * (cf.hidden / 128), 0.01f); std::memcpy(as.data(), fx.as.data(), fx.as.size() * 4);
        std::vector<int32_t> so(y_rows, -1); std::memcpy(so.data(), fx.sorted.data(), fx.sorted.size() * 4);
        void *daq = push(aq.data(), aq.size()), *das = push(as.data(), as.size() * 4), *dso = push(so.data(), so.size() * 4), *dof = push(fx.off.data(), fx.off.size() * 4);
        void* y = push(nullptr, (size_t)y_rows * tb.gu.N * 2); CK(hipMemset(y, 0xff, (size_t)y_rows * tb.gu.N * 2));
        st.gu_row = gemm(tb.gu, true, cf, declared, a_rows_cap, y_rows, daq, das, dso, dof, y);
        st.gu = pull(y, (size_t)routes * tb.gu.N * 2);
        for (void* p : {daq, das, dso, dof, y}) (void)hipFree(p);
    }
    const std::vector<uint8_t>& gu_in = feed ? feed->gu : st.gu;
    /* ---- stage 2: the gated quantiser */
    if (arm == P) {
        LaneShape shape{(uint32_t)cf.hidden, (uint32_t)cf.top_k, 128, 256, 1, 1};
        void* hq = nullptr; CK(hipHostMalloc(&hq, sizeof(r3::moe_shm::Request) + 256, hipHostMallocMapped | hipHostMallocCoherent)); std::memset(hq, 0, sizeof(r3::moe_shm::Request) + 256);
        auto* q = (r3::moe_shm::Request*)hq; void* dq = nullptr; CK(hipHostGetDevicePointer(&dq, hq, 0));
        q->sequence = 1; q->slot = 0; q->world = 1; q->layer = 0; q->rows = R; q->hidden = cf.hidden; q->route_count = (uint32_t)routes;
        q->activation_stride = cf.hidden * 2; q->activation_q_stride = cf.hidden; q->activation_s_stride = cf.hidden / 128 * 4; q->lane = 0; q->generation_slot = 0; q->placement_epoch = 1;
        void* gu = push(gu_in.data(), gu_in.size()); void *mq = push(nullptr, (size_t)routes * cf.mid), *msc = push(nullptr, (size_t)routes * nkb * 4);
        const dim3 qb(std::min<uint32_t>((uint32_t)nkb, 32u) * 32u);
        hipLaunchKernelGGL((lane_gated_quant<true>), dim3(routes), qb, 0, g_s, (const r3::moe_shm::Request*)dq, 0u, 1u, 4096u, 1u, shape, (const uint16_t*)gu, (uint8_t*)mq, (float*)msc, (uint32_t)cf.mid, (uint32_t)nkb, (uint32_t)(2 * cf.mid), (uint32_t)cf.mid, (uint32_t)nkb);
        CK(hipStreamSynchronize(g_s));
        st.qcodes = pull(mq, (size_t)routes * cf.mid); st.qscales = pull(msc, (size_t)routes * nkb * 4);
        for (void* p : {gu, mq, msc}) (void)hipFree(p);
        (void)hipHostFree(hq);
    } else {
        static const RadKernelInfo* qrow = find_row2("gated_had_quant_fp8");
        const int64_t M = (int64_t)(arm == D1 || arm == D2 ? declared : R) * cf.top_k;
        std::vector<RadParam> qp = {pi("M", M), pi("n", cf.mid), pi("group", 128), ps("dtype", "bf16"), ps("act", "silu")};
        Operands qo; std::mt19937 rr(1); build(qrow, qp, qo, rr);
        if (qo.t.size() < 3 || !qo.t[0].data || !qo.t[1].data || !qo.t[2].data) { std::fprintf(stderr, "quant row operands not as assumed (need input, codes, scales first)\n"); std::exit(5); }
        CK(hipMemset(qo.t[0].data, 0, (size_t)M * 2 * cf.mid * 2)); CK(hipMemcpy(qo.t[0].data, gu_in.data(), gu_in.size(), hipMemcpyHostToDevice));
        launch_row(qrow, qo, qp);
        st.qcodes = pull(qo.t[1].data, (size_t)routes * cf.mid); st.qscales = pull(qo.t[2].data, (size_t)routes * nkb * 4);
    }
    const std::vector<uint8_t>& qc_in = feed ? feed->qcodes : st.qcodes;
    const std::vector<uint8_t>& qs_in = feed ? feed->qscales : st.qscales;
    /* ---- stage 3: down */
    {
        std::vector<uint8_t> aq((size_t)y_rows * cf.mid, 0x38); std::memcpy(aq.data(), qc_in.data(), qc_in.size());
        std::vector<float> as((size_t)y_rows * nkb, 0.01f); std::memcpy(as.data(), qs_in.data(), qs_in.size());
        std::vector<int32_t> so(y_rows, -1); std::memcpy(so.data(), fx.sorted.data(), fx.sorted.size() * 4);
        void *daq = push(aq.data(), aq.size()), *das = push(as.data(), as.size() * 4), *dso = push(so.data(), so.size() * 4), *dof = push(fx.off.data(), fx.off.size() * 4);
        void* y = push(nullptr, (size_t)y_rows * tb.dn.N * 2); CK(hipMemset(y, 0xff, (size_t)y_rows * tb.dn.N * 2));
        st.dn_row = gemm(tb.dn, false, cf, declared, y_rows, y_rows, daq, das, dso, dof, y);
        st.down = pull(y, (size_t)routes * tb.dn.N * 2);
        for (void* p : {daq, das, dso, dof, y}) (void)hipFree(p);
    }
    const std::vector<uint8_t>& dn_in = feed ? feed->down : st.down;
    /* ---- stage 4: the combine, for the two weight variants */
    for (int v = 0; v < 2; ++v) {
        std::vector<uint8_t> out((size_t)R * cf.hidden * 2);
        if (arm == P) {
            LaneShape shape{(uint32_t)cf.hidden, (uint32_t)cf.top_k, 128, 256, 1, 1};
            std::vector<int32_t> inv(routes, -1); for (int pos = 0; pos < routes; ++pos) inv[fx.sorted[pos]] = pos;
            void *dd = push(dn_in.data(), dn_in.size()), *di = push(inv.data(), inv.size() * 4), *dw = push(fx.ew[v].data(), fx.ew[v].size() * 4), *dy = push(nullptr, out.size());
            const LaneChunks chunks{nullptr, nullptr, 0u};
            hipLaunchKernelGGL(lane_reduce_tokens_v, dim3(R), dim3(256), 0, g_s, (const uint16_t*)dd, (const int32_t*)di, (const float*)dw, (uint16_t*)dy, (uint32_t)R, (uint32_t)cf.hidden, 0u, shape, chunks);
            CK(hipStreamSynchronize(g_s)); out = pull(dy, out.size());
            for (void* p : {dd, di, dw, dy}) (void)hipFree(p);
        } else {
            static const RadKernelInfo* grow = find_row2("moe_gather");
            const int64_t M = arm == D1 || arm == D2 ? declared : R;
            std::vector<RadParam> gp = {pi("M", M), pi("n", cf.hidden), pi("top_k", cf.top_k), ps("dtype", "bf16")};
            Operands go; std::mt19937 rr(2); build(grow, gp, go, rr);
            if (go.t.size() < 6 || !go.t[0].data || !go.t[1].data || !go.t[2].data || !go.t[5].data) { std::fprintf(stderr, "gather row operands not as assumed (ye, ew, sorted, -, -, y)\n"); std::exit(5); }
            const int64_t T = M * cf.top_k;
            std::vector<int32_t> so(T, -1); std::memcpy(so.data(), fx.sorted.data(), fx.sorted.size() * 4);
            CK(hipMemset(go.t[0].data, 0, (size_t)T * cf.hidden * 2)); CK(hipMemcpy(go.t[0].data, dn_in.data(), dn_in.size(), hipMemcpyHostToDevice));
            if (go.t[1].dtype == RAD_F32) {
                CK(hipMemset(go.t[1].data, 0, (size_t)M * cf.top_k * 4)); CK(hipMemcpy(go.t[1].data, fx.ew[v].data(), fx.ew[v].size() * 4, hipMemcpyHostToDevice));
            } else if (go.t[1].dtype == RAD_BF16) {
                if (v == 1) { st.out[v].clear(); continue; }   /* the row takes bf16 weights: only the bf16-exact weights can be compared */
                std::vector<uint16_t> w(fx.ew[v].size()); for (size_t i = 0; i < w.size(); ++i) { uint32_t b; std::memcpy(&b, &fx.ew[v][i], 4); w[i] = (uint16_t)(b >> 16); }
                CK(hipMemset(go.t[1].data, 0, (size_t)M * cf.top_k * 2)); CK(hipMemcpy(go.t[1].data, w.data(), w.size() * 2, hipMemcpyHostToDevice));
            } else { std::fprintf(stderr, "gather weights are neither f32 nor bf16\n"); std::exit(5); }
            CK(hipMemcpy(go.t[2].data, so.data(), so.size() * 4, hipMemcpyHostToDevice));
            launch_row(grow, go, gp);
            out = pull(go.t[5].data, out.size());
        }
        st.out[v] = out;
    }
    return st;
}

void report(const char* stage, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.empty() || b.empty()) { std::printf("    %-22s n/a (the native row takes bf16 weights only)\n", stage); return; }
    size_t diff = 0; const size_t len = std::min(a.size(), b.size());
    for (size_t i = 0; i < len; ++i) diff += a[i] != b[i];
    std::printf("    %-22s %016llx vs %016llx  %s (%zu of %zu bytes differ)\n", stage, (unsigned long long)fnv(a), (unsigned long long)fnv(b), diff ? "DIFFER" : "equal", diff, len);
}

}  // namespace

int main(int argc, char** argv) {
    std::string lib_path, kernels_dir, archs_file; std::vector<int> rowlist = {1, 4, 5, 12};
    Cfg cf{10, 2560, 640, 256, 4096};
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--lib") lib_path = v; else if (k == "--kernels") kernels_dir = v; else if (k == "--archs") archs_file = v; else if (k == "--top-k") cf.top_k = std::atoi(v.c_str()); else if (k == "--hidden") cf.hidden = std::atoi(v.c_str());
        else if (k == "--mid") cf.mid = std::atoi(v.c_str()); else if (k == "--experts") cf.experts = std::atoi(v.c_str()); else if (k == "--declared-m") cf.declared_m = std::atoi(v.c_str());
        else if (k == "--rows") { rowlist.clear(); size_t p = 0; while (p < v.size()) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size(); rowlist.push_back(std::atoi(v.substr(p, q - p).c_str())); p = q + 1; } }
    }
    if (lib_path.empty() && (kernels_dir.empty() || archs_file.empty())) { std::fprintf(stderr, "usage: replay-bench (--lib PLUGIN.so | --kernels DIR --archs archs.yaml) [--rows 1,4,5,12] [--top-k 10] [--hidden 2560] [--mid 640] [--experts 256] [--declared-m 4096]\n"); return 2; }
    CK(hipSetDevice(0)); hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0)); CK(hipStreamCreate(&g_s));
    if (lib_path.empty()) {   /* the arch's first plugin in archs.yaml, from the kernels directory */
        std::string arch = pr.gcnArchName; arch = arch.substr(0, arch.find(':'));
        std::ifstream in(archs_file); std::string line; bool inside = false;
        while (std::getline(in, line)) {
            const size_t ns = line.find_first_not_of(' ');
            if (ns == 2 && line.compare(ns, arch.size() + 1, arch + ":") == 0) inside = true;
            else if (ns == 2 && inside) break;
            else if (inside && line.find("plugins:") != std::string::npos) { const size_t q = line.find('"'); lib_path = kernels_dir + "/" + line.substr(q + 1, line.find('"', q + 1) - q - 1); break; }
        }
        if (lib_path.empty()) { std::fprintf(stderr, "no plugin for %s in %s\n", arch.c_str(), archs_file.c_str()); return 2; }
    }
    g_lib = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    if (auto open = (int (*)(void))dlsym(g_lib, "rad_plugin_open")) (void)open();
    const int even = (cf.experts + 1) / 2, odd = cf.experts / 2;
    Tables tb{{2 * cf.mid, cf.hidden, "token", 2, {}, {}}, {cf.hidden, cf.mid, "sorted", 1, {}, {}}};
    for (Cls* c : {&tb.gu, &tb.dn}) {
        table(even, c->N * c->K / 2, false, &c->w[0]); table(even, c->N * c->K / 64, true, &c->ws[0]);
        table(std::max(odd, 1), c->N * c->K / 2, false, &c->w[1]); table(std::max(odd, 1), c->N * c->K / 64, true, &c->ws[1]);
    }
    std::printf("device=%s lib=%s top_k=%d hidden=%d mid=%d experts=%d declared M=%d\n", pr.gcnArchName, lib_path.c_str(), cf.top_k, cf.hidden, cf.mid, cf.experts, cf.declared_m);
    for (int R : rowlist) {
        Fixture fx; fx.rows = R;
        const int routes = R * cf.top_k;
        fx.aq.resize((size_t)R * cf.hidden); for (auto& b : fx.aq) { b = (uint8_t)g_rng(); if ((b & 0x7F) >= 0x7F) b &= 0x77; }
        fx.as.resize((size_t)R * cf.hidden / 128); { std::uniform_real_distribution<float> u(0.004f, 0.02f); for (auto& f : fx.as) f = u(g_rng); }
        { std::vector<std::vector<int32_t>> by(cf.experts);
          for (int t = 0; t < R; ++t) { std::vector<int> ex(cf.experts); for (int e = 0; e < cf.experts; ++e) ex[e] = e; std::shuffle(ex.begin(), ex.end(), g_rng); for (int j = 0; j < cf.top_k; ++j) by[ex[j]].push_back(t * cf.top_k + j); }
          fx.off.assign(cf.experts + 1, 0);
          for (int e = 0; e < cf.experts; ++e) { fx.off[e] = (int32_t)fx.sorted.size(); for (int32_t f : by[e]) fx.sorted.push_back(f); }
          fx.off[cf.experts] = (int32_t)fx.sorted.size(); }
        for (int v = 0; v < 2; ++v) {
            fx.ew[v].resize(routes); std::uniform_real_distribution<float> u(0.03f, 0.4f);
            for (auto& f : fx.ew[v]) { f = u(g_rng); if (v == 0) { uint32_t b; std::memcpy(&b, &f, 4); b &= 0xFFFF0000u; std::memcpy(&f, &b, 4); } }
        }
        std::printf("\n== rows=%d routes=%d ==\n", R, routes);
        const Stage ref = run_arm(P, cf, tb, fx, nullptr);
        std::printf("  GEMV rows: gate_up %s ; down %s\n", ref.gu_row.c_str(), ref.dn_row.c_str());
        for (Arm arm : {NR, D1, D2}) {
            const Stage iso = run_arm(arm, cf, tb, fx, &ref);   /* each stage fed the private arm's previous stage */
            const Stage chain = run_arm(arm, cf, tb, fx, nullptr);
            std::printf("  %s   (gate_up row %s ; down row %s)\n", arm_name[arm], iso.gu_row.c_str(), iso.dn_row.c_str());
            std::printf("   stage by stage, inputs from P:\n");
            report("1 gate/up (live rows)", ref.gu, iso.gu); report("2 quant codes", ref.qcodes, iso.qcodes); report("2 quant scales", ref.qscales, iso.qscales);
            report("3 down (live rows)", ref.down, iso.down); report("4 combine, bf16 weights", ref.out[0], iso.out[0]); report("4 combine, f32 weights", ref.out[1], iso.out[1]);
            std::printf("   whole chain, each stage its own:\n");
            report("final, bf16 weights", ref.out[0], chain.out[0]); report("final, f32 weights", ref.out[1], chain.out[1]);
        }
        std::fflush(stdout);
    }
    for (void* p : g_keep) (void)hipFree(p);
    return 0;
}
