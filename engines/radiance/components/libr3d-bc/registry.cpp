// A single M-banded IQ8R tiled row, using the unchanged native libr3d
// implementation and its native weight-format layout and relayout hooks.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "r3d_i8_gemm_rows.h"
#include "r3d_plugin.h"  // upstream quantiser priority and operand shape
#include "r4d_plugin.h"  // upstream hc_read launchers, scratch size, layout and shape hooks

#include <array>
#include <iterator>
#include <string_view>
#include <vector>

#ifdef BC_NCK_TP3
#include "nck_rows.h"
#endif
#include "bc_schema_ops.inc"  // generated: the ops of libr4d's row table

namespace {

// docs/evidence tile bench libr3 vs libr3d: the native tiled IQ8R row
// improves at M >= 65, but regresses decode and some M <= 64 shapes.
// Keep the measured boundary in the row constraint, not in a launcher.
constexpr int kMeasuredTiledMinM = 65;

// Derive every other constraint from the upstream tiled row, so the IQ8R
// dtype, group-256, K/N divisibility and minima cannot drift apart.
constexpr size_t kUpstreamMConstraint = 2;
static_assert(std::string_view(r3d_i8_gemm::halo_iq8r_tiled_constraints[kUpstreamMConstraint].key) == "M");
static_assert(r3d_i8_gemm::halo_iq8r_tiled_constraints[kUpstreamMConstraint].op == RAD_C_GE);
constexpr auto kWideConstraints = [] {
    constexpr auto& native = r3d_i8_gemm::halo_iq8r_tiled_constraints;
    std::array<RadConstraint, std::size(native)> constraints{};
    for (size_t i = 0; i < constraints.size(); ++i) constraints[i] = native[i];
    constraints[kUpstreamMConstraint].ival = kMeasuredTiledMinM;
    return constraints;
}();

constexpr RadKernelInfo kRow = [] {
    auto row = r3d_i8_gemm::halo_iq8r_tiled;
    row.name = "gemm_nt_q_iq8r_halo_tiled_bc";
    row.shape = "M >= 65, group 256, dtype i8a8h, K a multiple of 256, "
                "N a multiple of 128; same native IQ8R stored-weight layout";
    row.priority = r3d_i8_gemm::halo_iq8r_m16.priority + 1;
    row.constraints = kWideConstraints.data();
    row.n_constraints = static_cast<int>(kWideConstraints.size());
    return row;
}();

// hc_read over E4M3 mixing matrices, the row Qwen4's decode graph selects (n 2048, hc 4, lowrank 256, mix e4m3). The launcher, scratch,
// layout and shape hooks are upstream's, unchanged; the row differs from upstream's hc_read_e4m3 in the register cap of
// its kernels (hc_read.hip) and in a gfx1100 geometry bound, n 2048 with hc 4 (Qwen4), where the decode form is the G pair of kernels (hc_read_g_down, hc_up_w): the E4M3 conversion
// below removes hc_up_w's spills there, while the fused kernel the n 2560 shapes use spills more with it, so those stay on libr3, as does inject 0, which takes hc_read_a and spills with it.
const RadConstraint kHcConstraints[] = {
    RAD_CGE("M", 1), RAD_CEQ("n", 2048), RAD_CEQ("hc", 4),
    RAD_CDIV("lowrank", 64), RAD_CLE("lowrank", 512), RAD_CLE("group", 128), RAD_CEQ("inject", 1),
    RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "e4m3"),
};

constexpr RadKernelInfo hc_row(const char* name, const char* op, RadLaunchFn launch, RadShapeFn shape) {
    return {
        name, op, "norm",
        "hc_read with E4M3 mixing matrices (libr4d's unit, register cap set for gfx11)",
        "any M; n 2048; hc 4; inject gains present; lowrank a multiple of 64 up to 512; group 0 or 128",
        "bf16 stream, E4M3 mixing matrices with f32 scales in each row, f32 gain, bf16 out, E4M3 + f32 scale for the twin",
        RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
        kHcConstraints, (int)(sizeof(kHcConstraints) / sizeof(kHcConstraints[0])),
        nullptr, 0, nullptr,
        nullptr, nullptr, launch, r4d_rad_hc_read_scratch, r4d_rad_layout_hc_e4m3, r4d_rad_relayout_hc_e4m3,
        shape, r4d_rad_unrelayout_hc_e4m3, nullptr, 0,
    };
}
const RadKernelInfo kHcReadRow = hc_row("hc_read_e4m3_bc", "hc_read", r4d_rad_hc_read, r4d_shape_hc_read);

// The lm_head projection over an int8 head: libr4d's row (r4d_logits_gemm_i8.hip through the gfx11 shim headers, logits_i8.hip), with libr4d's own
// constraints, launcher and stored-form hooks (RUM45; the libr3d row it replaces differed from libr4d's at float rounding, 1e-7 relative). Listed ahead
// of the generic build so the head is served from here (RCS29 S08).
const RadConstraint kLogitsI8Constraints[] = { RAD_CDIV("n_embd", 128), RAD_CIN("dtype", "bf16") };
const RadKernelInfo kLogitsI8Row = {
    "logits_gemm_i8_bc", "logits_gemm", "vocab",
    "the lm_head over an int8 head: each stored row holds its i8 codes and its own scales in its tail; a scalar matvec at M <= 2, a WMMA tile above",
    "any M, n_embd a multiple of 128",
    "bf16 x, i8 head with a bf16 scale per ROW per 128 columns stored in the row's tail, F32 LOGITS OUT, fp32 accumulate",
    RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
    kLogitsI8Constraints, (int)(sizeof(kLogitsI8Constraints) / sizeof(kLogitsI8Constraints[0])),
    nullptr, 0, nullptr,
    nullptr, nullptr, r4d_rad_logits_gemm_i8, nullptr, r4d_rad_layout_i8_logits, r4d_rad_relayout_i8_logits,
    nullptr, r4d_rad_unrelayout_i8_logits, nullptr, 0,
};

}  // namespace

// i8a8_rows.cpp: the libr4d int8 GEMM rows (RCS29 S06).
int bc_i8a8_row_count();
const RadKernelInfo* bc_i8a8_row_at(int);
int bc_i8a8_chain(const RadKernelInfo*);
int bc_i8a8_concurrent(const RadKernelInfo*);
// moe_iqr_rows.cpp: the libr4d routed-experts IQR rows (RCS29 S07).
int bc_moe_iqr_row_count();
const RadKernelInfo* bc_moe_iqr_row_at(int);
int bc_moe_iqr_owns(const RadKernelInfo*);
// moe_w4i8_rows.cpp: the libr4d int8-activation routed-experts rows (RCS29 S07c).
int bc_moe_w4i8_row_count();
const RadKernelInfo* bc_moe_w4i8_row_at(int);
int bc_moe_w4i8_owns(const RadKernelInfo*);
// attn_prefill_rows.cpp: the libr4d paged-prefill attention rows of r4d_attn_paged_h256_gqa6 (RCS29 S08a).
int bc_attn_prefill_row_count();
const RadKernelInfo* bc_attn_prefill_row_at(int);
int bc_attn_prefill_owns(const RadKernelInfo*);
// attn_gqa8_bs4_rows.cpp: the libr4d Qwen4 attention rows of r4d_attn_paged_h256_gqa8_bs4 (RCS29 S08d).
int bc_attn_gqa8_row_count();
const RadKernelInfo* bc_attn_gqa8_row_at(int);
int bc_attn_gqa8_owns(const RadKernelInfo*);
int bc_attn_gqa8_chain(const RadKernelInfo*);
// attn_h128_gqa8_rows.cpp: the libr4d h128 gqa-8 attention rows (global and window prefill, global decode) and the query-row body under attn_paged (GLM05).
int bc_attn_h128_gqa8_row_count();
const RadKernelInfo* bc_attn_h128_gqa8_row_at(int);
int bc_attn_h128_gqa8_owns(const RadKernelInfo*);
int bc_attn_h128_gqa8_chain(const RadKernelInfo*);
// attn_h128_gqa16_rows.cpp: the libr4d h128 gqa-16 attention rows (global prefill and decode, and the any-window row), Muse Glimmer at two ranks (GLM02).
int bc_attn_h128_gqa16_row_count();
const RadKernelInfo* bc_attn_h128_gqa16_row_at(int);
int bc_attn_h128_gqa16_owns(const RadKernelInfo*);
int bc_attn_h128_gqa16_chain(const RadKernelInfo*);
// attn_gqa12_rows.cpp: the libr4d Flash-Next E4M3 attention rows of r4d_attn_paged_h256_gqa12 (RCS29 S08e).
int bc_attn_gqa12_row_count();
const RadKernelInfo* bc_attn_gqa12_row_at(int);
int bc_attn_gqa12_owns(const RadKernelInfo*);
int bc_attn_gqa12_chain(const RadKernelInfo*);
// quant_vit_rows.cpp: libr4d's vision-tower attention row and int8 activation quantiser rows (RCS29 S08e part 2).
int bc_quant_vit_row_count();
const RadKernelInfo* bc_quant_vit_row_at(int);
int bc_quant_vit_owns(const RadKernelInfo*);
int bc_quant_vit_chain(const RadKernelInfo*);
// kv_store_rows.cpp: libr4d's KV-store rows kv_store_fp8, kv_store_page16_b16i8 and the fused qk_norm_rope_gate_kv_store_page16_b16i8 (RCS29 S08e part 3).
int bc_kv_store_row_count();
const RadKernelInfo* bc_kv_store_row_at(int);
int bc_kv_store_owns(const RadKernelInfo*);
int bc_kv_store_chain(const RadKernelInfo*);
// moe_bf16_rows.cpp: libr4d's bf16 routed-experts rows router_gemm_topk_scatter_bf16, moe_scatter_i32, moe_gemm_bf16 and moe_gather_bf16 (RCS29 S11).
int bc_moe_bf16_row_count();
const RadKernelInfo* bc_moe_bf16_row_at(int);
int bc_moe_bf16_owns(const RadKernelInfo*);
int bc_moe_bf16_chain(const RadKernelInfo*);
// fused_quant_rows.cpp: libr4d's fused gate / norm quantiser rows (RCS29 S10).
int bc_fused_quant_row_count();
const RadKernelInfo* bc_fused_quant_row_at(int);
int bc_fused_quant_owns(const RadKernelInfo*);
int bc_fused_quant_chain(const RadKernelInfo*);
// dense_gdn_rows.cpp: libr4d's dense bf16 / w2a8 GEMM rows, gdn rows, qsa_score and prefetch (RCS29 S09).
int bc_dense_gdn_row_count();
const RadKernelInfo* bc_dense_gdn_row_at(int);
int bc_dense_gdn_owns(const RadKernelInfo*);
int bc_dense_gdn_chain(const RadKernelInfo*);
// hc_rows.cpp: libr4d's gated-residual rows from a plain-shim copy of the unit (RCS29 S12).
int bc_hc_row_count();
const RadKernelInfo* bc_hc_row_at(int);
int bc_hc_owns(const RadKernelInfo*);
int bc_hc_chain(const RadKernelInfo*);
int bc_attn_decode_row_count();
const RadKernelInfo* bc_attn_decode_row_at(int);
int bc_attn_decode_owns(const RadKernelInfo*);
int bc_attn_decode_chain(const RadKernelInfo*);
// collectives_rows.cpp: libr4d's host-mailbox collective rows (RCS29 collectives).
int bc_collectives_row_count();
const RadKernelInfo* bc_collectives_row_at(int);
int bc_collectives_owns(const RadKernelInfo*);
int bc_collectives_chain(const RadKernelInfo*);
// moe_helper_rows.cpp: the rows the gfx1100 MoE helper selects (RCS29 S13).
int bc_moe_helper_row_count();
const RadKernelInfo* bc_moe_helper_row_at(int);
int bc_moe_helper_owns(const RadKernelInfo*);
int bc_moe_helper_chain(const RadKernelInfo*);
// wfmt_rows.cpp: the Hadamard E4M3 quantiser row the gfx1100 MoE helper selects (RCS29).
int bc_wfmt_row_count();
const RadKernelInfo* bc_wfmt_row_at(int);
int bc_wfmt_owns(const RadKernelInfo*);
int bc_wfmt_chain(const RadKernelInfo*);
// w4_gemv_row.hip: the owned W4NL64 Gemv row over moe_gemm_w4a8_bc (RUM26 S3c); the last table.
int bc_w4_gemv_row_count();
const RadKernelInfo* bc_w4_gemv_row_at(int);
int bc_w4_gemv_owns(const RadKernelInfo*);
int bc_w4_gemv_chain(const RadKernelInfo*);
// ds41_rows.cpp: DeepSeek-V4.1's element and sparse-attention rows, libr4d's own table text (RUM22).
int bc_iqr_row_count();                  // ../kernel-shared/iqr/iqr_rows.cpp: the owned IQR GEMM rows, gfx1100's here
const RadKernelInfo* bc_iqr_row_at(int);
int bc_ds41_row_count();
const RadKernelInfo* bc_ds41_row_at(int);
int bc_ds41_owns(const RadKernelInfo*);
#ifdef BC_NCK_TP3
constexpr int kOwnRows = 3 + nck::count;
#else
constexpr int kOwnRows = 3;
#endif
extern "C" int rad_kernel_count(void);
// The rows moved from libr4d, after the three own rows: the int8 GEMM rows, then the routed-experts IQR rows, then the int8 routed-experts rows, then the paged-prefill attention rows, then the Qwen4 gqa-8 attention rows, then the attention decode rows, then the Flash-Next gqa-12 attention rows, then the vision attention and int8 quantiser rows, then the KV-store rows, then the bf16 routed-experts rows, then the fused quantiser rows, then the dense GEMM / gdn / qsa_score / prefetch rows, then the gated-residual rows.
const RadKernelInfo* moved_row_at(int j) {
    // The last three tables are the helper's rows, the S13 audit's rows and the DeepSeek rows: everything before them is the chain below.
    const int before = rad_kernel_count() - kOwnRows - bc_moe_helper_row_count() - bc_wfmt_row_count() - bc_ds41_row_count() - bc_w4_gemv_row_count() - bc_iqr_row_count();
    if (j >= before + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_ds41_row_count() + bc_w4_gemv_row_count()) return bc_iqr_row_at(j - before - bc_moe_helper_row_count() - bc_wfmt_row_count() - bc_ds41_row_count() - bc_w4_gemv_row_count());
    if (j >= before + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_ds41_row_count()) return bc_w4_gemv_row_at(j - before - bc_moe_helper_row_count() - bc_wfmt_row_count() - bc_ds41_row_count());
    if (j >= before + bc_moe_helper_row_count() + bc_wfmt_row_count()) return bc_ds41_row_at(j - before - bc_moe_helper_row_count() - bc_wfmt_row_count());
    if (j >= before + bc_moe_helper_row_count()) return bc_wfmt_row_at(j - before - bc_moe_helper_row_count());
    if (j >= before) return bc_moe_helper_row_at(j - before);
    const int n8 = bc_i8a8_row_count();
    const int ni = bc_moe_iqr_row_count();
    const int nw = bc_moe_w4i8_row_count();
    const int na = bc_attn_prefill_row_count();
    const int ng = bc_attn_gqa8_row_count();
    const int nd = bc_attn_decode_row_count();
    const int nh = bc_attn_h128_gqa8_row_count();
    const int n16 = bc_attn_h128_gqa16_row_count();
    const int n12 = bc_attn_gqa12_row_count();
    const int nv = bc_quant_vit_row_count();
    const int nk = bc_kv_store_row_count();
    const int nm = bc_moe_bf16_row_count();
    const int nq = bc_fused_quant_row_count();
    const int nx = bc_dense_gdn_row_count();
    return j < n8 ? bc_i8a8_row_at(j) : j < n8 + ni ? bc_moe_iqr_row_at(j - n8)
         : j < n8 + ni + nw ? bc_moe_w4i8_row_at(j - n8 - ni)
         : j < n8 + ni + nw + na ? bc_attn_prefill_row_at(j - n8 - ni - nw) : j < n8 + ni + nw + na + ng ? bc_attn_gqa8_row_at(j - n8 - ni - nw - na) : j < n8 + ni + nw + na + ng + nd ? bc_attn_decode_row_at(j - n8 - ni - nw - na - ng) : j < n8 + ni + nw + na + ng + nd + n12 ? bc_attn_gqa12_row_at(j - n8 - ni - nw - na - ng - nd) : j < n8 + ni + nw + na + ng + nd + n12 + nv ? bc_quant_vit_row_at(j - n8 - ni - nw - na - ng - nd - n12) : j < n8 + ni + nw + na + ng + nd + n12 + nv + nk ? bc_kv_store_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv) : j < n8 + ni + nw + na + ng + nd + n12 + nv + nk + nm ? bc_moe_bf16_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv - nk) : j < n8 + ni + nw + na + ng + nd + n12 + nv + nk + nm + nq ? bc_fused_quant_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv - nk - nm) : j < n8 + ni + nw + na + ng + nd + n12 + nv + nk + nm + nq + nx ? bc_dense_gdn_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv - nk - nm - nq) : j < n8 + ni + nw + na + ng + nd + n12 + nv + nk + nm + nq + nx + bc_hc_row_count() ? bc_hc_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv - nk - nm - nq - nx) : j < n8 + ni + nw + na + ng + nd + n12 + nv + nk + nm + nq + nx + bc_hc_row_count() + nh ? bc_attn_h128_gqa8_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv - nk - nm - nq - nx - bc_hc_row_count()) : j < n8 + ni + nw + na + ng + nd + n12 + nv + nk + nm + nq + nx + bc_hc_row_count() + nh + n16 ? bc_attn_h128_gqa16_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv - nk - nm - nq - nx - bc_hc_row_count() - nh) : bc_collectives_row_at(j - n8 - ni - nw - na - ng - nd - n12 - nv - nk - nm - nq - nx - bc_hc_row_count() - nh - n16);
}

// Expose only the plugin ABI; the source-included r3dh_* functions remain
// internal, including the original native tiled launcher used by kRow.
#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr3d-bc", "0.0.1",
        "BigCherry RDNA3 IQ8R tiled row built from pristine native libr3d sources", "gfx1100",
    };
    return &info;
}
// Upstream's schemas for the ops libr4d's row table names (what libr3 declared) and for any op only a row here names, so that this plugin
// can stand where libr3 stood in a kernel list. Not the whole catalogue: an architecture picks graph forms by whether an op is declared.
static const RadKernelSchemaSubset& bc_schemas() {
    static const RadKernelSchemaSubset sub = [] {
        std::vector<RadKernelInfo> named;
        for (const char* op : kBcLibr4dOps) {
            RadKernelInfo row{};
            row.name = row.op = op;
            named.push_back(row);
        }
        for (int i = 0; i < rad_kernel_count(); ++i) named.push_back(*rad_kernel_at(i));
        return rad_build_kernel_schema_subset(named.data(), static_cast<int>(named.size()));
    }();
    return sub;
}
extern "C" int rad_kernel_schema_count(void) { return bc_schemas().count; }
// As libr4d does: this library leaves ops to the generic GPU library (rope, cast, the samplers and the like), so the loader brings
// one in under a --kernels list that names none. Without this, a list with no libr3 resolves those bands to no kernel.
extern "C" int rad_plugin_uses_generic(void) { return 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i >= 0 && i < bc_schemas().count ? bc_schemas().items[i] : nullptr; }
extern "C" int rad_kernel_count(void) { return kOwnRows + bc_i8a8_row_count() + bc_moe_iqr_row_count() + bc_moe_w4i8_row_count() + bc_attn_prefill_row_count() + bc_attn_gqa8_row_count() + bc_attn_decode_row_count() + bc_attn_gqa12_row_count() + bc_attn_h128_gqa8_row_count() + bc_attn_h128_gqa16_row_count() + bc_quant_vit_row_count() + bc_kv_store_row_count() + bc_moe_bf16_row_count() + bc_fused_quant_row_count() + bc_dense_gdn_row_count() + bc_hc_row_count() + bc_collectives_row_count() + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_ds41_row_count() + bc_w4_gemv_row_count() + bc_iqr_row_count(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef BC_NCK_TP3
    if (i >= 3 && i < kOwnRows) return &nck::rows[i-3];
#endif
    return i == 0 ? &kRow : i == 1 ? &kHcReadRow : i == 2 ? &kLogitsI8Row : moved_row_at(i - kOwnRows); }
// Concurrent: 1 for the rows that replace libr3's rows of the same job and carry their answer (the libr4d rule: a row that touches only its
// operands and its scratch): the logits head and the moved rows. The own IQ8R halo tile and hc_read answer 0 as before, since they are served in
// production already and a change needs its own measurement (S13 checklist: compare every row's concurrent and chain answer with the libr3 row it
// replaces). Chain: only the rows whose libr4d launch emits chained kernel forms (i8a8_rows.cpp, hc_read_e4m3_bc: Qwen4 decode
// 253.0 -> 263.8 tok/s with chain 2, text identical, docs/evidence/2026-12-08-rcs29-hc-read-chain); the int8 logits head (libr4d's row, whose launch emits the chained forms) answers 2 as libr4d's row does. Which shipped configurations reach a row is not written in comments: tools/tests/release/test_libr3d_bc_own_rows.py
// derives it from the served graphs.
extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && (k == &kLogitsI8Row || bc_i8a8_concurrent(k) || bc_moe_iqr_owns(k) || bc_moe_w4i8_owns(k) || bc_attn_prefill_owns(k) || bc_attn_gqa8_owns(k) || bc_attn_decode_owns(k) || bc_attn_gqa12_owns(k) || bc_attn_h128_gqa8_owns(k) || bc_attn_h128_gqa16_owns(k) || bc_quant_vit_owns(k) || bc_kv_store_owns(k) || bc_moe_bf16_owns(k) || bc_fused_quant_owns(k) || bc_dense_gdn_owns(k) || bc_moe_helper_owns(k) || bc_wfmt_owns(k) || bc_ds41_owns(k) || bc_w4_gemv_owns(k)) ? 1 : 0;
}
extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && bc_collectives_owns(k);
}
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k == &kHcReadRow || k == &kLogitsI8Row ? 2 : bc_moe_helper_chain(k) || bc_w4_gemv_chain(k) ? 2 : bc_wfmt_chain(k) ? 2 : bc_i8a8_chain(k) ? 2 : bc_moe_iqr_owns(k) || bc_moe_w4i8_owns(k) ? 2 : bc_attn_gqa8_chain(k) || bc_attn_h128_gqa8_chain(k) || bc_attn_h128_gqa16_chain(k) || bc_attn_decode_chain(k) || bc_attn_gqa12_chain(k) || bc_quant_vit_chain(k) || bc_kv_store_chain(k) || bc_moe_bf16_chain(k) || bc_fused_quant_chain(k) || bc_dense_gdn_chain(k) || bc_hc_chain(k) || bc_collectives_chain(k) ? 2 : 0;
}
#pragma GCC visibility pop
