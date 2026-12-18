/* One-card, no-engine, no-model bench of the helper lanes' differing stages with the real kernels, at the same shapes.
 *
 *   native  the plugin's rows (dlopen of libr2d-bc.so / libr3d-bc.so): gated_had_quant_fp8_bc and moe_gather_bf16_bc, operands sized by
 *           the rows' own opd_shape hooks, launched through the row's launch hook as the recorded pass does
 *   private the lane's own kernels (moe-remote): lane_gated_quant<true> and lane_reduce_tokens_v (result to device memory, or to
 *           mapped host memory as the lane writes it)
 *
 * Per op: launches of one kernel back to back in one stream (hipEvent over N launches): the kernel plus the dependent-dispatch gap, the
 * way a stage costs inside a pass. Then the pair (quant, then reduce/gather) the same way. The GEMVs are the same plugin row in both
 * lanes and are not run. Shapes: rows M, top_k, hidden, mid (the expert width) from the arguments.
 *
 * Usage: real-op-bench --lib /path/libr2d-bc.so --rows 1|4|8 [--top-k 8] [--hidden 2048] [--mid 512] [--n 3000]
 * Build: see tools/lab/radiance/real-op-bench.sh
 */
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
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


/* The W4 GEMVs of the helper, through the plugin's moe_gemm_q row exactly as both lanes launch it (the private lane's gemm_params and tensors,
 * moe_remote_gpu.h): gate/up then down, at `rows` live tokens, once with the output buffer sized to the live routes (the private lane's
 * `{routes, ...}`) and once sized to a capacity of `cap_rows` tokens (the native pass's persistent buffers) with the same live routes.
 * Weights are distinct per-expert device buffers of the real size, filled with random bytes; the kernel's arithmetic is not checked here. */
int run_gemv(void* lib, const char* arch, hipStream_t s, int rows, int cap_rows, int top_k, int hidden, int mid, int experts, int n) {
    auto count = (int (*)(void))dlsym(lib, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(lib, "rad_kernel_at");
    std::mt19937 rng(11);
    const int even = (experts + 1) / 2, odd = experts / 2;
    auto make_table = [&](int cnt, int64_t bytes_each, void** table_dev, std::vector<void*>& keep) {
        std::vector<void*> ptrs(cnt);
        std::vector<uint8_t> host(bytes_each);
        for (auto& b : host) b = (uint8_t)rng();
        for (int i = 0; i < cnt; ++i) { void* p; CK(hipMalloc(&p, bytes_each + 256)); CK(hipMemcpy(p, host.data(), bytes_each, hipMemcpyHostToDevice)); ptrs[i] = p; keep.push_back(p); }
        CK(hipMalloc(table_dev, cnt * sizeof(void*))); keep.push_back(*table_dev);
        CK(hipMemcpy(*table_dev, ptrs.data(), cnt * sizeof(void*), hipMemcpyHostToDevice));
    };
    auto table_t = [&](void* tab, uint32_t dt, int cnt, int64_t nn, int64_t kk) { RadTensor t = tensor(tab, dt, {cnt, nn, kk}); t.stride[0] = 0; return t; };
    std::vector<void*> keep;
    struct Cls { int64_t N, K; const char* order; int parts; void *w[2], *ws[2]; };
    Cls gu{2 * mid, hidden, "token", 2, {}, {}}, dn{hidden, mid, "sorted", 1, {}, {}};
    for (Cls* c : {&gu, &dn}) {
        make_table(even, c->N * c->K / 2, &c->w[0], keep); make_table(even, c->N * c->K / 64, &c->ws[0], keep);
        make_table(std::max(odd, 1), c->N * c->K / 2, &c->w[1], keep); make_table(std::max(odd, 1), c->N * c->K / 64, &c->ws[1], keep);
    }
    /* live routing: `rows` tokens, top_k distinct experts each, sorted by expert */
    const int routes_live = rows * top_k;
    std::vector<int32_t> sorted_h, off_h(experts + 1, 0);
    { std::vector<std::vector<int32_t>> by(experts);
      for (int t = 0; t < rows; ++t) { std::vector<int> ex(experts); for (int e = 0; e < experts; ++e) ex[e] = e; std::shuffle(ex.begin(), ex.end(), rng); for (int j = 0; j < top_k; ++j) by[ex[j]].push_back(t * top_k + j); }
      for (int e = 0; e < experts; ++e) { off_h[e] = (int32_t)sorted_h.size(); for (int32_t f : by[e]) sorted_h.push_back(f); }
      off_h[experts] = (int32_t)sorted_h.size(); }
    printf("device=%s live rows=%d routes=%d experts=%d (even %d odd %d) mid=%d hidden=%d top_k=%d\n", arch, rows, routes_live, experts, even, odd, mid, hidden, top_k);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int variant = 0; variant < 2; ++variant) {
        const int out_tokens = variant == 0 ? rows : cap_rows;
        const int64_t y_routes = (int64_t)out_tokens * top_k;
        for (Cls* c : {&gu, &dn}) {
            const bool is_gu = c == &gu;
            const int64_t a_rows = is_gu ? out_tokens : y_routes;
            const int64_t a_cols = is_gu ? hidden : mid;
            void *aq, *as, *ys, *so, *of, *y;
            CK(hipMalloc(&aq, a_rows * a_cols + 64)); CK(hipMemset(aq, 0x38, a_rows * a_cols));
            CK(hipMalloc(&as, a_rows * (a_cols / 128) * 4 + 64)); { std::vector<float> sc(a_rows * (a_cols / 128), 0.01f); CK(hipMemcpy(as, sc.data(), sc.size() * 4, hipMemcpyHostToDevice)); }
            CK(hipMalloc(&so, y_routes * 4 + 64)); { std::vector<int32_t> h(y_routes, -1); for (size_t i = 0; i < sorted_h.size() && (int64_t)i < y_routes; ++i) h[i] = sorted_h[i]; CK(hipMemcpy(so, h.data(), y_routes * 4, hipMemcpyHostToDevice)); }
            CK(hipMalloc(&of, (experts + 1) * 4 + 64)); CK(hipMemcpy(of, off_h.data(), (experts + 1) * 4, hipMemcpyHostToDevice));
            CK(hipMalloc(&y, y_routes * c->N * 2 + 64)); CK(hipMemset(y, 0xff, y_routes * c->N * 2));
            std::vector<RadTensor> ts = { tensor(aq, RAD_F8E4M3, {a_rows, a_cols}), tensor(as, RAD_F32, {a_rows, a_cols / 128}),
                table_t(c->w[0], RAD_I4, even, c->N, c->K), table_t(c->ws[0], RAD_F8E4M3, even, c->N, c->K / 64),
                tensor(so, RAD_I32, {y_routes}), tensor(of, RAD_I32, {experts + 1}),
                table_t(c->w[1], RAD_I4, std::max(odd, 1), c->N, c->K), table_t(c->ws[1], RAD_F8E4M3, std::max(odd, 1), c->N, c->K / 64),
                tensor(y, RAD_BF16, {y_routes, c->N}) };
            std::vector<RadParam> ps = { pi("M", rows), pi("N", c->N), pi("K", c->K), pi("N_odd", c->N), pi("K_odd", c->K), pi("parts", c->parts), pi("n_expert", experts),
                                         pi("top_k", top_k), pi("group", 128), ps_str("a_order", c->order), ps_str("dtype", "w4nl64a8h") };
            const RadKernelInfo* row = nullptr; Buffer scratch;
            for (int i = 0; i < count() && !row; ++i) {
                const RadKernelInfo* r = at(i);
                if (!r || std::strcmp(r->op, "moe_gemm_q") || !r->launch) continue;
                RadArgs a{}; a.t = ts.data(); a.n_t = (int)ts.size(); a.p = ps.data(); a.n_p = (int)ps.size(); a.world_size = 1;
                if (r->scratch) { const int64_t need = r->scratch(&a); if (need < 0) continue; if (need > 0 && !scratch.ensure((size_t)need)) continue; a.scratch = scratch.p; a.scratch_bytes = (int64_t)scratch.bytes; }
                if (r->launch(&a, (RadStream)s) == RAD_OK && hipStreamSynchronize(s) == hipSuccess) row = r; else (void)hipGetLastError();
            }
            if (!row) { std::printf("  %s: no moe_gemm_q row took this geometry\n", is_gu ? "gate_up" : "down"); continue; }
            RadArgs a{}; a.t = ts.data(); a.n_t = (int)ts.size(); a.p = ps.data(); a.n_p = (int)ps.size(); a.world_size = 1;
            if (row->scratch) { const int64_t need = row->scratch(&a); if (need > 0) scratch.ensure((size_t)need); a.scratch = scratch.p; a.scratch_bytes = (int64_t)scratch.bytes; }
            for (int i = 0; i < 200; ++i) row->launch(&a, (RadStream)s);
            CK(hipStreamSynchronize(s));
            std::vector<double> reps;
            for (int rep = 0; rep < 5; ++rep) {
                CK(hipEventRecord(e0, s)); for (int i = 0; i < n; ++i) row->launch(&a, (RadStream)s); CK(hipEventRecord(e1, s)); CK(hipEventSynchronize(e1));
                float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1)); reps.push_back(ms * 1000.0 / n);
            }
            std::sort(reps.begin(), reps.end());
            std::printf("  %-8s y buffer %2d tokens (%3ld routes, live %d): row %-24s %8.2f us (min %.2f max %.2f)\n", is_gu ? "gate_up" : "down", out_tokens, (long)y_routes, routes_live, row->name, reps[2], reps.front(), reps.back());
            for (void* p : {aq, as, so, of, y}) (void)hipFree(p);
        }
    }
    for (void* p : keep) (void)hipFree(p);
    return 0;
}

int main(int argc, char** argv) {
    std::string lib_path; int rows = 1, top_k = 8, hidden = 2048, mid = 512, n = 3000, experts = 256; bool gemv = false; int cap_rows = 8;
    for (int i = 1; i < argc; ++i) {
        auto next = [&] { return argv[++i]; };
        if (!std::strcmp(argv[i], "--lib")) lib_path = next(); else if (!std::strcmp(argv[i], "--rows")) rows = std::atoi(next());
        else if (!std::strcmp(argv[i], "--top-k")) top_k = std::atoi(next()); else if (!std::strcmp(argv[i], "--hidden")) hidden = std::atoi(next());
        else if (!std::strcmp(argv[i], "--mid")) mid = std::atoi(next()); else if (!std::strcmp(argv[i], "--experts")) experts = std::atoi(next());
        else if (!std::strcmp(argv[i], "--gemv")) gemv = true; else if (!std::strcmp(argv[i], "--cap-rows")) cap_rows = std::atoi(next()); else if (!std::strcmp(argv[i], "--n")) n = std::atoi(next());
    }
    if (lib_path.empty() || rows < 1 || rows > 8) { std::fprintf(stderr, "usage: --lib PLUGIN.so --rows 1..8 [--top-k --hidden --mid --n]\n"); return 2; }
    CK(hipSetDevice(0)); hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    void* lib = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    if (auto open = (int (*)(void))dlsym(lib, "rad_plugin_open")) (void)open();
    const int64_t routes = (int64_t)rows * top_k;
    std::mt19937 rng(7);
    hipStream_t s; CK(hipStreamCreate(&s));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

    if (gemv) return run_gemv(lib, pr.gcnArchName, s, rows, cap_rows, top_k, hidden, mid, experts, n);
    /* native: quant */
    const RadKernelInfo* qrow = find_row(lib, "gated_had_quant_fp8", "");
    const RadKernelInfo* grow = find_row(lib, "moe_gather", "");
    std::vector<RadParam> qp = {pi("M", routes), pi("n", mid), pi("group", 128), ps("dtype", "bf16"), ps("act", "silu")};
    std::vector<RadParam> gp = {pi("M", rows), pi("n", hidden), pi("top_k", top_k), ps("dtype", "bf16")};
    Operands qo, go; build(qrow, qp, qo, rng); build(grow, gp, go, rng);
    Buffer scratch;
    auto launch = [&](const RadKernelInfo* r, Operands& o, std::vector<RadParam>& ps_) {
        RadArgs a{}; a.t = o.t.data(); a.n_t = (int)o.t.size(); a.p = ps_.data(); a.n_p = (int)ps_.size(); a.rank = 0; a.world_size = 1;
        if (r->scratch) { const int64_t need = r->scratch(&a); if (need > 0 && !scratch.ensure((size_t)need)) std::exit(3); a.scratch = scratch.p; a.scratch_bytes = (int64_t)scratch.bytes; }
        const int rc = r->launch(&a, (RadStream)s);
        if (rc != RAD_OK) { std::fprintf(stderr, "%s launch rc=%d\n", r->name, rc); std::exit(4); }
    };
    /* private: the lane's kernels at the lane's own geometry */
    LaneShape shape{(uint32_t)hidden, (uint32_t)top_k, 128, 256, 1, 1};
    struct Words { uint32_t request_sequence; char p0[60]; uint32_t done_sequence; char p1[60]; };
    void* hq = nullptr; CK(hipHostMalloc(&hq, sizeof(r3::moe_shm::Request) + 256, hipHostMallocMapped | hipHostMallocCoherent)); std::memset(hq, 0, sizeof(r3::moe_shm::Request) + 256);
    auto* q = (r3::moe_shm::Request*)hq; void* dq = nullptr; CK(hipHostGetDevicePointer(&dq, hq, 0));
    q->sequence = 1; q->slot = 0; q->world = 1; q->layer = 0; q->rows = rows; q->hidden = hidden; q->route_count = (uint32_t)routes;
    q->activation_stride = hidden * 2; q->activation_q_stride = hidden; q->activation_s_stride = hidden / 128 * 4; q->lane = 0; q->generation_slot = 0; q->placement_epoch = 1;
    const uint32_t nkb = (uint32_t)((mid + 127) / 128); const dim3 qb(std::min<uint32_t>(nkb, 32u) * 32u);
    uint16_t *gu, *down, *dst_dev, *dst_host; uint8_t* mid_q; float* mid_s; int32_t* inv; float* ew; void* dst_host_raw = nullptr;
    CK(hipMalloc(&gu, routes * 2 * mid * 2 + 64)); CK(hipMalloc(&mid_q, routes * mid + 64)); CK(hipMalloc(&mid_s, routes * nkb * 4 + 64));
    CK(hipMalloc(&down, routes * hidden * 2 + 64)); CK(hipMalloc(&dst_dev, rows * hidden * 2 + 64)); CK(hipMalloc(&inv, routes * 4 + 64)); CK(hipMalloc(&ew, routes * 4 + 64));
    CK(hipMemset(gu, 0x3c, routes * 2 * mid * 2)); CK(hipMemset(down, 0x3c, routes * hidden * 2));
    { std::vector<int32_t> iv(routes); for (int64_t i = 0; i < routes; ++i) iv[i] = (int32_t)i; CK(hipMemcpy(inv, iv.data(), routes * 4, hipMemcpyHostToDevice)); std::vector<float> wv(routes, 0.125f); CK(hipMemcpy(ew, wv.data(), routes * 4, hipMemcpyHostToDevice)); }
    CK(hipHostMalloc(&dst_host_raw, rows * hidden * 2 + 256, hipHostMallocMapped | hipHostMallocCoherent)); void* dh = nullptr; CK(hipHostGetDevicePointer(&dh, dst_host_raw, 0)); dst_host = (uint16_t*)dh;
    const LaneChunks chunks{nullptr, nullptr, 0u};
    auto p_quant = [&] { hipLaunchKernelGGL((lane_gated_quant<true>), dim3(routes), qb, 0, s, (const r3::moe_shm::Request*)dq, 0u, 1u, 8u, 1u, shape, (const uint16_t*)gu, mid_q, mid_s, (uint32_t)mid, nkb, (uint32_t)(2 * mid), (uint32_t)mid, nkb); };
    auto p_red_dev = [&] { hipLaunchKernelGGL(lane_reduce_tokens_v, dim3(rows), dim3(256), 0, s, (const uint16_t*)down, (const int32_t*)inv, (const float*)ew, dst_dev, (uint32_t)rows, (uint32_t)hidden, 0u, shape, chunks); };
    auto p_red_host = [&] { hipLaunchKernelGGL(lane_reduce_tokens_v, dim3(rows), dim3(256), 0, s, (const uint16_t*)down, (const int32_t*)inv, (const float*)ew, dst_host, (uint32_t)rows, (uint32_t)hidden, 0u, shape, chunks); };
    auto n_quant = [&] { launch(qrow, qo, qp); };
    auto n_gather = [&] { launch(grow, go, gp); };

    auto time_us = [&](const char* label, auto&& body) {
        for (int i = 0; i < 300; ++i) body();
        CK(hipStreamSynchronize(s));
        std::vector<double> reps;
        for (int rep = 0; rep < 5; ++rep) {
            CK(hipEventRecord(e0, s));
            for (int i = 0; i < n; ++i) body();
            CK(hipEventRecord(e1, s)); CK(hipEventSynchronize(e1));
            float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1)); reps.push_back(ms * 1000.0 / n);
        }
        std::sort(reps.begin(), reps.end());
        std::printf("  %-34s %7.2f us  (min %.2f max %.2f of 5 x %d)\n", label, reps[2], reps.front(), reps.back(), n);
    };
    std::printf("device=%s lib=%s rows=%d routes=%ld top_k=%d hidden=%d mid=%d; native rows: %s, %s\n", pr.gcnArchName, lib_path.c_str(), rows, (long)routes, top_k, hidden, mid, qrow->name, grow->name);
    time_us("native  gated_had_quant_fp8", n_quant);
    time_us("native  moe_gather", n_gather);
    time_us("native  quant;gather", [&] { n_quant(); n_gather(); });
    time_us("private lane_gated_quant<ROT>", p_quant);
    time_us("private lane_reduce (device dst)", p_red_dev);
    time_us("private lane_reduce (mapped dst)", p_red_host);
    time_us("private quant;reduce (device)", [&] { p_quant(); p_red_dev(); });
    time_us("private quant;reduce (mapped)", [&] { p_quant(); p_red_host(); });
    return 0;
}
