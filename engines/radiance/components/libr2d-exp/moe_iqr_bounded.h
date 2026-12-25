// KSR12: the RDNA2 IQR expert GEMM with a launch grid bounded by its rows (moe_iqr_bounded.hip). Same operands, same
// stored form and same output bytes as upstream's r2d_moe_gemm_q_iqr; the layout hooks are libr4d's vector and threaded
// ones (the same bytes), narrowed to the forms the RDNA2 kernel is compiled for (moe_iqr_bounded_layout.cpp).
#pragma once
#include "rad_abi.h"

extern "C" int bc_moe_gemm_iqr_bounded(const RadArgs*, RadStream);
extern "C" int bc_layout_moe_iqr_bounded(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int,
                                         RadLayout*);

#ifdef RAD_ROW_MACROS_H
namespace iqr_rows {
// Upstream's band for this row: whole 128-K units, whole 16-row tiles, at most 512 experts.
constexpr RadConstraint band[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 128), C_IN("a_group", "128 256"), C_DIV("K", 128), C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
const RadKernelInfo rows[] = {
    ROW_DEV_NOTUNE("moe_gemm_iqr_bounded_bc", "moe_gemm_q", "moe",
        "Upstream's RDNA2 IQR expert GEMM on a launch grid bounded by its rows", "as r2d_moe_gemm_q_iqr", "i8a8h",
        R4D_PRIO_ONLY, band,
        bc_moe_gemm_iqr_bounded, nullptr, bc_layout_moe_iqr_bounded, r4d_rad_relayout_moe_iqr, nullptr,
        r4d_rad_unrelayout_moe_iqr),
};
constexpr int count = NELEM(rows);
}  // namespace iqr_rows
#endif
