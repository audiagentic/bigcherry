// The gated Hadamard FP8 quantiser selected by the gfx1100 MoE helper.
// Constraints, priority and hooks are libr4d’s. Concurrent 1, chain 0.
#include "rad_abi.h"
#include "r4d_plugin.h"

namespace {

const RadConstraint kGatedHadQuantFp8[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"gated_had_quant_fp8_bc", "gated_had_quant_fp8", "quant",
     "a bf16-rounded gated product, FWHT128, and the per-group E4M3 activation quantiser",
     "n a multiple of 128; packed gate then up; group 128",
     "bf16 in, E4M3 codes and f32 scales, with optional unrotated bf16 product",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kGatedHadQuantFp8, (int)(sizeof(kGatedHadQuantFp8) / sizeof(kGatedHadQuantFp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gated_had_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gated_quant_fp8, nullptr, nullptr, 0},
};

}  // namespace

int bc_moe_helper_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_moe_helper_row_at(int i) { return i >= 0 && i < bc_moe_helper_row_count() ? &kRows[i] : nullptr; }
int bc_moe_helper_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
