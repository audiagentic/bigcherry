// libr4d's gated-residual row hc_read_bf16 (RCS29 S12). The E4M3 hc rows (hc_read_e4m3_bc, hc_read_e4m3_general_bc, hc_write_read_e4m3_bc) are stock libr3d's, all in
// libr3d's one stored form of the mixing weights: measured on 2090.27.1 stock hc_read was faster at M 1-4, 64 and 512 and at inject 0 at every M (ours won only at M 128), and a
// band served from here while its twin is stock's makes declare refuse the weight as wanted in two stored forms. The launcher, scratch size and shape hook are libr4d's r4d_hc_bf16 unit
// built through units/hc_pristine.hip: the text unchanged through bc_gfx11_compat.h alone, no register cap, no conversion override; with the shim headers alone it assembles to the same
// text as libr3's build for all 512 kernels (unit_asm_compare.py --symbol, docs/evidence/2026-12-08-rcs29-hc-rows). The extern "C" names of that copy carry the suffix _p (macros in
// the wrapper). Constraints, priority (R4D_PRIO_ONLY), strings and operand shapes are libr4d's, field for field (test_hc_rows_in_libr3d_bc.py, with the suffix stripped from the
// launch and scratch names); there is no tunable, fusion hook or init/fini. libr4d answers concurrent 0 for every hc_ row (kStateful), so it is not in registry.cpp's concurrent
// answer, and it is not chained.
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

extern "C" {
int r4d_rad_hc_read_p(const RadArgs*, RadStream);
int64_t r4d_rad_hc_read_scratch_p(const RadArgs*);
}

namespace {

const RadConstraint k_hc_read_bf16[] = {
    RAD_CGE("M", 1), RAD_CDIV("n", 128), RAD_CLE("n", 7552), RAD_CGE("hc", 2), RAD_CLE("hc", 4), RAD_CGE("lowrank", 1), RAD_CLE("group", 128), RAD_CLE("inject", 1), RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"hc_read_bf16_bc", "hc_read", "norm",
     "grouped rmsnorm, the low-rank read gate, the stream mean, the per-branch write gains and the fp8 twin of the block input -- in two launches",
     "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
     "bf16 stream and mixing matrices, f32 gain, bf16 out, E4M3 + f32 scale for the optional twin",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_hc_read_bf16, (int)(sizeof(k_hc_read_bf16) / sizeof(k_hc_read_bf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_hc_read_p, r4d_rad_hc_read_scratch_p, nullptr, nullptr, r4d_shape_hc_read, nullptr, nullptr, 0},
};

}  // namespace

int bc_hc_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_hc_row_at(int i) { return i >= 0 && i < bc_hc_row_count() ? &kRows[i] : nullptr; }
int bc_hc_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
