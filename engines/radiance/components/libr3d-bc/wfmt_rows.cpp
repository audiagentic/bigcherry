// The rows the S13 graph audit found a shipped configuration selecting that libr3d-bc did not register (RCS29; docs/evidence/2026-12-08-rcs29-wfmt-rows): the MXFP4
// GEMM rows gemv, decode and tiled (units r4d_gemm_mxfp4a8_*, with libr3's native gfx11 loops), the E4M3 activation quantisers, plain and Hadamard-rotated (unit r4d_quant_act_fp8), and
// rmsnorm_had_quant_i8g (unit r4d_fused_quant). Priority, hooks and tunables are libr4d's. Constraints are libr4d's except the decode row's, which ends at 16 rows as
// libr3's does on gfx11 (RAD47, libr3/rewrites.txt). concurrent 1 (none is stateful); chain as libr4d's (the plain quantiser and rmsnorm_had_quant_i8g 2, the rotated one 0). The rotated quantiser's scales do NOT fold in the 1/sqrt(128) of the unnormalised transform: the stored weight scale carries it (r4d_quant_act_fp8.hip). test_wfmt_rows_in_libr3d_bc.py compares this table.
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "mxfp4_tunables.h"

namespace {

const RadConstraint k_gemm_mxfp4a8_decode[] = {
    RAD_CLE("M", 16), RAD_CLE("N", 36864), RAD_CDIV("K", 64), RAD_CDIV("N", 16), RAD_CIN("dtype", "mxfp4a8"),
};
const RadConstraint k_gemm_mxfp4a8_gemv[] = {
    RAD_CLE("M", 8), RAD_CDIV("K", 64), RAD_CDIV("N", 16), RAD_CIN("dtype", "mxfp4a8"),
};
const RadConstraint k_gemm_mxfp4a8_tiled[] = {
    RAD_CGE("M", 1), RAD_CDIV("K", 64), RAD_CDIV("N", 16), RAD_CIN("dtype", "mxfp4a8"),
};
const RadConstraint k_quant_act_fp8[] = {
    RAD_CDIV("n", 4), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};
const RadConstraint k_had_quant_act_fp8[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};
const RadConstraint k_rmsnorm_had_quant_i8g[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"gemm_mxfp4a8_decode_bc", "gemm_nt_q", "gemm",
     "the OCP-MXFP4 GEMM for the DECODE band: split-K across workgroups with a fused last-arriver reduction, the weight unpacked through LDS, streaming weight loads",
     "M <= 128; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the split partial in the op's scratch",
     "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded into the element against a per-row reference, bf16 C, fp32 accumulate",
     RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_MXDEC, k_gemm_mxfp4a8_decode, (int)(sizeof(k_gemm_mxfp4a8_decode) / sizeof(k_gemm_mxfp4a8_decode[0])), tGemmMxfp4Decode, (int)(sizeof(tGemmMxfp4Decode) / sizeof((tGemmMxfp4Decode)[0])), nullptr, nullptr, nullptr,
     r4d_rad_gemm_mxfp4a8_decode, r4d_rad_gemm_mxfp4a8_decode_scratch, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4, nullptr, nullptr, nullptr, 0},
    {"gemm_mxfp4a8_gemv_bc", "gemm_nt_q", "gemm",
     "the OCP-MXFP4 GEMM for ONE TO EIGHT rows: the weight streamed straight to registers and folded to e4m3 there, no LDS staging; WMMA when K is a multiple of 128, v_dot4 otherwise, chosen from K alone so a row's bits do not depend on M",
     "M <= 8; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent",
     "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded into the element against a per-row reference, bf16 C, fp32 accumulate",
     RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_MXGEMV, k_gemm_mxfp4a8_gemv, (int)(sizeof(k_gemm_mxfp4a8_gemv) / sizeof(k_gemm_mxfp4a8_gemv[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gemm_mxfp4a8_gemv, nullptr, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4, nullptr, nullptr, nullptr, 0},
    {"gemm_mxfp4a8_tiled_bc", "gemm_nt_q", "gemm",
     "the OCP-MXFP4 GEMM tiled for PREFILL row counts: the activation re-tiled into fragment order in the op's scratch, its fragments read straight into registers, the weight unpacked once per K slab into LDS for a 256-row block",
     "any M; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the re-tiled activation in the op's scratch",
     "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded into the element against a per-row reference, bf16 C, fp32 accumulate",
     RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_TILED, k_gemm_mxfp4a8_tiled, (int)(sizeof(k_gemm_mxfp4a8_tiled) / sizeof(k_gemm_mxfp4a8_tiled[0])), tGemmMxfp4Tiled, (int)(sizeof(tGemmMxfp4Tiled) / sizeof((tGemmMxfp4Tiled)[0])), nullptr, nullptr, nullptr,
     r4d_rad_gemm_mxfp4a8_tiled, r4d_rad_gemm_mxfp4a8_tiled_scratch, r4d_rad_layout_mxfp4, r4d_rad_relayout_mxfp4, nullptr, nullptr, nullptr, 0},
    {"quant_act_fp8_bc", "quant_act_fp8", "quant",
     "per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation",
     "n a multiple of 4 -- a lane owns four columns, so the store is one dword and the wave's is 128 contiguous bytes; group 128, the weight's scale group, not a knob; a ragged last group is written zero-padded",
     "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 128 columns)",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_quant_act_fp8, (int)(sizeof(k_quant_act_fp8) / sizeof(k_quant_act_fp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8, nullptr, nullptr, 0},
    {"rmsnorm_had_quant_i8g_bc", "rmsnorm_had_quant_i8g", "quant",
     "RMS norm, a 128-wide Hadamard and the per-(row, 128) int8 quantiser in one pass over the row, plus the bf16 norm output",
     "n a multiple of 128 -- a rotation block cannot straddle the end of a row; one workgroup per row and two passes over it, as rmsnorm_quant_fp8; the gain is f32 or bf16; group 128, both the rotation width and the scale's block width; an optional residual may ALIAS out_bf16",
     "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out that receives the UNROTATED norm output; the codes are taken over the rotated BF16-ROUNDED norm output, byte-identical to rmsnorm + had_quant_act_i8g",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_rmsnorm_had_quant_i8g, (int)(sizeof(k_rmsnorm_had_quant_i8g) / sizeof(k_rmsnorm_had_quant_i8g[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_rmsnorm_had_quant_i8g, nullptr, nullptr, 0},
    {"had_quant_act_fp8_bc", "had_quant_act_fp8", "quant",
     "128-wide Hadamard followed by symmetric E4M3 quantisation",
     "n a multiple of 128, group 128", "bf16 input, row-major E4M3 codes and f32 scales",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_had_quant_act_fp8, (int)(sizeof(k_had_quant_act_fp8) / sizeof(k_had_quant_act_fp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_had_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8, nullptr, nullptr, 0},
};

}  // namespace

int bc_wfmt_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_wfmt_row_at(int i) { return i >= 0 && i < bc_wfmt_row_count() ? &kRows[i] : nullptr; }
int bc_wfmt_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_wfmt_chain(const RadKernelInfo* k) { return k == &kRows[3] || k == &kRows[4] ? 2 : 0; }
