// The block-scaled E4M3 GEMM rows of libr4d's unit r4d_gemm_fp8a8 (built in fp8a8.hip), served from here instead of libr3 (RCS29 S06). The unit
// has no libr3 rewrite block: it is libr4d's text through the shim. Constraints, priorities, launchers, the scratch hook and the layout hooks
// (r4d_fp8_layout.cpp) are libr4d's own; the chain answer is libr4d's (r4d_rows.cpp lists gemm_fp8a8_nt_m16 as chainable, the tiled row not).
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

namespace {

const RadConstraint kM16[] = {
    RAD_CLE("M", 64), RAD_CDIV("K", 128), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "fp8a8"),
};
const RadConstraint kTiled[] = {
    RAD_CDIV("K", R4D_I8_GROUP), RAD_CDIV("N", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "fp8a8"),
};

constexpr const char* kDtypes = "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 block, bf16 C";

const RadKernelInfo kRows[] = {
    {"gemm_fp8a8_nt_m16_bc", "gemm_nt_q", "gemm",
     "the narrow block-scaled E4M3 GEMM: a wave's 16 weight rows against up to four 16-token tiles with the fp8 WMMA, split-K over the call's scratch",
     "M <= 64; K a multiple of 128; N a multiple of 16", kDtypes, RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_FP8_M16, kM16,
     (int)(sizeof(kM16) / sizeof(kM16[0])), nullptr, 0, nullptr, nullptr, nullptr, r4d_rad_gemm_fp8a8_m16, r4d_rad_gemm_fp8a8_m16_scratch,
     r4d_rad_layout_fp8_block, r4d_rad_relayout_fp8_block, nullptr, r4d_rad_unrelayout_fp8_block, nullptr, 0},
    {"gemm_fp8a8_tiled_bc", "gemm_nt_q", "gemm",
     "the block-scaled E4M3 prefill GEMM: a 128x128 tile with the fp8 WMMA and the weight's block scale",
     "any M; K and N multiples of 128", kDtypes, RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_FP8_TILED, kTiled,
     (int)(sizeof(kTiled) / sizeof(kTiled[0])), nullptr, 0, nullptr, nullptr, nullptr, r4d_rad_gemm_fp8a8_tiled, nullptr,
     r4d_rad_layout_fp8_block, r4d_rad_relayout_fp8_block, nullptr, r4d_rad_unrelayout_fp8_block, nullptr, 0},
};

}  // namespace

int bc_fp8a8_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_fp8a8_row_at(int i) { return i >= 0 && i < bc_fp8a8_row_count() ? &kRows[i] : nullptr; }
int bc_fp8a8_concurrent(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_fp8a8_chain(const RadKernelInfo* k) { return k == &kRows[0] ? 2 : 0; }
