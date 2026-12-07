// The paged-prefill attention rows for the int8 and bf16 caches of libr4d's unit r4d_attn_paged_h256_gqa6 (built in units/attn.hip: libr4d's text through the shim, with the
// transitional launch-site block of native/r4d_attn_paged_h256_gqa6.hip.rw), served from here instead of libr3 (RCS29 S08a). Priority, constraints,
// launchers, scratch hooks and operand shape are libr4d's, row for row; concurrent 1 is libr4d's answer (these rows are not in its chain list).
// Not here: the E4M3 cache rows (attn_prefill_h256_gqa6_fp8kv and the opt-in qk8/pv8 rows). libr3's native form of them reads the E4M3 codes through
// its own conversion block (r4d_dt16.h.rw), so a row from this unit would compile different code; they stay served by libr3 until that block is decided (S08b).
// tools/tests/release/test_attn_prefill_in_libr3d_bc.py compares this table with libr4d's descriptors after macro expansion, field by field.
#include "rad_abi.h"
#include "r4d_plugin.h"

namespace {

// Both rows share the geometry and differ in the cache dtype: libr4d spells the two arrays out (cAttnPrefillI8, cAttnPrefillBf16); the expanded
// elements are what tools/tests/release/test_attn_prefill_in_libr3d_bc.py compares.
const RadConstraint kPrefillI8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};

const RadConstraint kPrefillBf16[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa6_i8_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 6 queries per kv head, paged block 16, varlen",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefillI8, (int)(sizeof(kPrefillI8) / sizeof(kPrefillI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_i8, r4d_rad_attn_prefill_h256_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_prefill_h256_gqa6_bf16kv_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 6 queries per kv head, paged block 16, varlen",
     "bf16 query, bf16 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefillBf16, (int)(sizeof(kPrefillBf16) / sizeof(kPrefillBf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_bf16, r4d_rad_attn_prefill_h256_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
};

}  // namespace

int bc_attn_prefill_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_prefill_row_at(int i) { return i >= 0 && i < bc_attn_prefill_row_count() ? &kRows[i] : nullptr; }
int bc_attn_prefill_owns(const RadKernelInfo* k) { return k >= kRows && k < kRows + bc_attn_prefill_row_count() ? 1 : 0; }
