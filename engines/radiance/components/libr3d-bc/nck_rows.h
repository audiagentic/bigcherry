// NCK03. Included when the gfx1100 plugin has Nano ownership support. Keep the
// launchers, constraints and scratch/shape hooks paired with libr4d's rows.
// No chained or concurrent launches until those paths have device evidence.
#pragma once
#include "r4d_plugin.h"
#include "r3d_plugin.h"
#include "rad_row_macros.h"

extern "C" {
int r4d_rad_router_sigmoid_gemm_topk_scatter_init(const RadParam*, int, int, int, void**);
void r4d_rad_router_sigmoid_gemm_topk_scatter_fini(void*);
int r4d_rad_router_sigmoid_gemm_topk_scatter(const RadArgs*, RadStream);
int r4d_shape_router_sigmoid_gemm_topk_scatter(const RadParam*, int, int, RadOpdDesc*);
}

#include "bc_nck_mx.h"
#include "nck_limits.h"
namespace nck {
// Both launchers consume the same canonical MXFP4 planes and group-32
// activations. Operand 8 is the BF16 output in sorted (M * top_k) order.
// Limit the native 16-row run-walk to prefill. At small M its mostly empty
// tiles were the dominant cost on both XTX ranks.
inline int grouped_mx(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    if (a->t[8].shape[0] > nck_limits::small_routes) return r3d_rad_moe_gemm_mxfp4a8(a, stream);
    return r4d_rad_moe_mxfp4(a, stream);
}

constexpr RadConstraint router[] = {
    C_GE("M",1), C_LE("M",nck_limits::small_tokens), C_DIV("K",16), C_GE("n_expert",1), C_LE("n_expert",512),
    C_EQ("top_k",nck_limits::top_k), C_IN("dtype","bf16"),
};
constexpr RadConstraint gather[] = {C_GE("M",1), C_GE("n",1), C_EQ("top_k",nck_limits::top_k), C_IN("dtype","bf16")};
constexpr RadConstraint inverse[] = {
    C_GE("M",1), C_GE("n_expert",1), C_LE("n_expert",512), C_EQ("top_k",nck_limits::top_k),
};
constexpr RadConstraint vision[] = {
    C_IN("dtype","bf16"), C_GE("M",1), C_LE("M",2147483647), C_EQ("head_dim",128), C_EQ("causal",0),
};
constexpr RadConstraint update[] = {
    C_EQ("head_k",128), C_GE("head_v",32), C_LE("head_v",128), C_DIV("head_v",32),
    C_GE("householder",1), C_LE("householder",4), C_GE("heads",1), C_LE("heads",65535),
    C_IN("mode","prefill verify"), C_IN("dtype","bf16"),
};
constexpr RadConstraint chunk[] = {
    C_EQ("head_k",128), C_GE("head_v",32), C_LE("head_v",128), C_DIV("head_v",32),
    C_GE("householder",2), C_LE("householder",4), C_GE("heads",1), C_LE("heads",65535),
    C_IN("dtype","bf16"),
};
constexpr RadConstraint unary[] = {C_GE("M",1), C_GE("n",1), C_IN("dtype","bf16")};
constexpr RadConstraint fp8[] = {C_DIV("n",32), C_EQ("group",32), C_IN("dtype","bf16")};
constexpr RadConstraint had[] = {C_DIV("n",128), C_EQ("group",128), C_IN("dtype","bf16")};
constexpr RadConstraint wide[] = {
    C_GE("M",1), C_GE("n",1), C_GE("streams",1), C_LE("streams",8), C_IN("dtype","bf16"),
};
constexpr RadConstraint rotated[] = {
    C_GE("M",1), C_DIV("n",128), C_GE("streams",1), C_LE("streams",8), C_EQ("group",128), C_IN("dtype","bf16"),
};
constexpr RadConstraint gate[] = {
    C_GE("M",1), C_DIV("n",128), C_EQ("head_dim",64), C_EQ("group",128), C_IN("dtype","bf16"),
};
#define NCK_ROW(op, family, constraints, scratch, shape) \
    ROW_DEV_NOTUNE(#op "_nck_bc", #op, family, "NemoChonk " #op, #constraints, "bf16", \
                   R4D_PRIO_ONLY, constraints, r4d_rad_##op, scratch, nullptr, nullptr, shape, nullptr, nullptr, 0)
const RadKernelInfo rows[] = {
    ROW_DEV_NOTUNE("moe_gemm_mxfp4a8_nck_bc", "moe_gemm_q", "moe",
        "Nano up and down", "group 32", "mxfp4a8", 85, nck_mx::mx,
        grouped_mx, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, r4d_shape_moe_mxfp4),
    ROW_DEV_NOTUNE("moe_mxfp4_relu2_fp8_nck_bc", "moe_gemm_q_relu2_fp8", "moe",
        "Nano fused up and squared ReLU", "group 32", "mxfp4a8", 85, nck_mx::fused,
        r4d_rad_moe_mxfp4_relu2_fp8, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, nck_mx::shape_moe_mxfp4_relu2_fp8),
    NCK_ROW(moe_gather_inv,"moe",gather,nullptr,r4d_shape_moe_gather_inv),
    ROW_DEV("router_sigmoid_gemm_topk_scatter_nck_bc", "router_sigmoid_gemm_topk_scatter", "moe",
        "Nano sigmoid routing with correction bias", "top 10", "bf16", R4D_PRIO_ONLY, router,
        NOTUNE, r4d_rad_router_sigmoid_gemm_topk_scatter_init, r4d_rad_router_sigmoid_gemm_topk_scatter_fini,
        r4d_rad_router_sigmoid_gemm_topk_scatter, nullptr, nullptr, nullptr, r4d_shape_router_sigmoid_gemm_topk_scatter),
    ROW_DEV_NOTUNE("moe_scatter_inv_nck_bc", "moe_scatter_inv", "moe",
        "Nano inverse scatter", "top 10", "i32", R4D_PRIO_ONLY, inverse,
        r4d_rad_moe_scatter_inv, r4d_rad_moe_scatter_scratch, nullptr, nullptr, r4d_shape_moe_scatter_inv),
    ROW_DEV_NOTUNE("embed_attn_nck_bc", "embed_attn", "attn",
        "Nano vision encoder", "noncausal H128", "bf16", 50, vision, r4d_rad_embed_attn, r4d_nemotron_scratch),
    NCK_ROW(gdp_update,"gdn",update,nullptr,nullptr),
    NCK_ROW(gdp_chunk,"gdn",chunk,r4d_rad_gdp_chunk_scratch,nullptr),
    NCK_ROW(gdp_gate_norm_had_quant_i8g,"quant",gate,nullptr,r4d_shape_gdp_gate_norm_had_quant_i8g),
    NCK_ROW(relu2_clamped,"elem",unary,nullptr,r4d_shape_unary),
    NCK_ROW(relu2_clamped_quant_fp8,"quant",fp8,nullptr,r4d_shape_relu2_clamped_quant_fp8),
    NCK_ROW(relu2_clamped_had_quant_i8g,"quant",had,nullptr,r4d_shape_relu2_clamped_had_quant_i8g),
    NCK_ROW(quant_act_fp8,"quant",fp8,nullptr,r4d_shape_quant_act_fp8),
    NCK_ROW(wres_read,"norm",wide,nullptr,r4d_shape_wres_read),
    NCK_ROW(wres_read_had_quant_i8g,"quant",rotated,nullptr,r4d_shape_wres_read_had_quant_i8g),
    NCK_ROW(wres_read_had_quant_i8g_dual,"quant",rotated,nullptr,r4d_shape_wres_read_had_quant_i8g_dual),
    NCK_ROW(wres_write,"norm",wide,nullptr,r4d_shape_wres_write),
};
#undef NCK_ROW
constexpr int count = NELEM(rows);
} // namespace nck
