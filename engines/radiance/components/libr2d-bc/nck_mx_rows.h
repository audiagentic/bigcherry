// NCK10. Group-32 MXFP8 activations and canonical E2M1/E8M0 weight planes.
// Keep these rows off the concurrent and chained paths during qualification.
#pragma once
#include <cstring>
#include "rad_row_macros.h"
extern "C" int r4d_rad_moe_mxfp4_relu2_fp8(const RadArgs*, RadStream);
namespace nano {
#include "nck_mx_shape.inc"
constexpr RadConstraint quant[] = {
    C_DIV("n", 32), C_EQ("group", 32), C_IN("dtype", "bf16"),
};
constexpr RadConstraint mx[] = {
    C_GE("M", 1), C_LE("M", 32767), C_DIV("N", 32), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512), C_EQ("top_k", 10),
    C_EQ("group", 128), C_EQ("a_group", 32), C_IN("dtype", "mxfp4a8"),
};
constexpr RadConstraint fused[] = {
    C_GE("M", 1), C_LE("M", 32767), C_DIV("N", 32), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512), C_EQ("top_k", 10),
    C_EQ("group", 128), C_EQ("a_group", 32), C_IN("a_order", "token"), C_IN("dtype", "mxfp4a8"),
};
const RadKernelInfo rows[] = {
    ROW_DEV_NOTUNE("quant_act_fp8_g32_nck_bc", "quant_act_fp8", "quant",
        "Nano latent", "group 32", "bf16", R4D_PRIO_ONLY, quant,
        r4d_rad_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8),
    ROW_DEV_NOTUNE("relu2_clamped_quant_fp8_g32_nck_bc", "relu2_clamped_quant_fp8", "quant",
        "Nano squared ReLU", "group 32", "bf16", R4D_PRIO_ONLY, quant,
        r4d_rad_relu2_clamped_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_relu2_clamped_quant_fp8),
    ROW_DEV_NOTUNE("moe_gemm_mxfp4a8_nck_bc", "moe_gemm_q", "moe",
        "Nano up and down", "group 32", "mxfp4a8", R4D_PRIO_ONLY, mx,
        r4d_rad_moe_mxfp4, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, r4d_shape_moe_mxfp4),
    ROW_DEV_NOTUNE("moe_mxfp4_relu2_fp8_nck_bc", "moe_gemm_q_relu2_fp8", "moe",
        "Nano fused up and squared ReLU", "group 32", "mxfp4a8", R4D_PRIO_ONLY, fused,
        r4d_rad_moe_mxfp4_relu2_fp8, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, shape_moe_mxfp4_relu2_fp8),
};
constexpr int count = NELEM(rows);
}
