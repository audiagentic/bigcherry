// GLM11: Muse Glimmer attention rows of our own, on the gfx11 native form of the prefill kernel (no libr4d descriptor; attn_h128_gqa16_rows.cpp stays libr4d's table
// field for field and appends these through bc_glimmer_native_row_*).
// attn_prefill_win_h128_gqa16_i8_bc: the sliding layers of a prefill step (causal, window 1 or more, 17 or more query rows) on r4d_attn_prefill_kernel with WIN = 1 and
// O_R3NATIVE, entered through the h128 gqa-16 unit (native/r4d_attn_paged_gqa8.hip.rw). Below 17 rows (decode, verify) the window unit's row still serves.
#include "rad_abi.h"
#include "r4d_plugin.h"

extern "C" int r4d_rad_attn_prefill_h128_gqa16_i8_win(const RadArgs*, RadStream);

namespace {
const RadConstraint kPrefWinI8[] = {
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1), RAD_CGE("q_len", 17),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadKernelInfo kRows[] = {
    {"attn_prefill_win_h128_gqa16_i8_bc", "attn_paged", "attn", "paged causal sliding-window attention, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 16 queries per kv head, paged block 16, varlen, window 1 or more, 17 or more query rows",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefWinI8, (int)(sizeof(kPrefWinI8) / sizeof(kPrefWinI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h128_gqa16_i8_win, nullptr, nullptr, nullptr, nullptr},
};
}  // namespace

int bc_glimmer_native_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_glimmer_native_row_at(int i) { return i >= 0 && i < bc_glimmer_native_row_count() ? &kRows[i] : nullptr; }
int bc_glimmer_native_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
