// The gated-residual read for gfx1100: libr4d's hc_read unit, compiled unchanged for gfx11 through libr3's
// compatibility header, with the register cap of this instantiation set for gfx11.
//
// Upstream tags the fused decode kernel and kernel A with amdgpu_waves_per_eu(9, 9), a 168-VGPR cap sized on gfx1201,
// where the fused kernel needs 127-137 VGPRs. Through the gfx11 compat paths the same kernels need about 245, so under
// the cap every instance spilled 119-137 dwords to scratch (Qwen4 decode, one XTX: 69 us a call against 39 us on the
// R9700). The wrapper below keeps the upper bound and drops the lower one, so the compiler may use the registers
// instead of scratch. The text of r4d_hc_bf16.hip is not edited: the macro only changes how its attribute spells.
#include "r3_compat.h"
#define amdgpu_waves_per_eu(lo, hi) amdgpu_waves_per_eu(1, hi)
#include <r4d_hc_bf16.hip>
