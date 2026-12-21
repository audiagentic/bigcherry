// NCK03. Only included in the opt-in build of the gfx1100 plugin. Keep the
// launchers, constraints and scratch/shape hooks paired with libr4d's rows.
// No chained or concurrent launches until those paths have device evidence.
#pragma once
#include "r4d_plugin.h"
#include "rad_row_macros.h"

namespace nck {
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
