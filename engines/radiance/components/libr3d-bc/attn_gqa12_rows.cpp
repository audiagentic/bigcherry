// Flash-Next's gqa-12, 4-token-page attention rows over the native E4M3 cache (RCS29 S08e): the paged prefill, the split-KV decode and the gated decode of libr4d's unit
// r4d_attn_paged_h256_gqa12 (geometry only; the body is r4d_attn_paged_gqa8.hip). The unit is built in units/attn12.hip from libr4d's text through the shim, with no rewrite of it:
// libr3 carries no block for this unit. Priority, constraints, launchers, scratch hooks, operand shapes and the fusion hook (r4d_fuse.cpp, libr4d's own, built by fuse.cpp) are
// libr4d's, row for row; tAttnSplit is libr4d's one tunable. Concurrent 1 is libr4d's answer (no stateful prefix matches), chain 2 for the plain decode row only (libr4d's kChained;
// the gated form chains only behind an opt-in that names the gqa-6 rows). The other gqa-12 rows of libr4d (the b16, i8, i4r, i6r and V4 caches, and the rotated gated form) are not
// selected by any shipped config and stay in libr3 (docs/design/radiance-libr3-row-disposition.md).
// tools/tests/release/test_attn_gqa12_in_libr3d_bc.py compares this table, the tunable and the answers with libr4d's after macro expansion, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "attn_tunables.h"

namespace {

const RadConstraint k_prefill_fp8kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 12), RAD_CEQ("block_size", 4), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"),
    RAD_CEQ("causal", 1),
};

const RadConstraint k_decode_fp8kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 12), RAD_CEQ("block_size", 4), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"),
    RAD_CGE("causal", 0), RAD_CLE("q_len", 5),
};

const RadConstraint k_decode_gq_fp8kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 12), RAD_CEQ("block_size", 4), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"),
    RAD_CGE("causal", 0), RAD_CLE("q_len", 5), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa12_fp8kv_bc", "attn_paged", "attn",
     "Paged E4M3 cache attention with dynamic prefill splits",
     "H256/GQA12/page4",
     "bf16 query and output, E4M3 K and V",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, k_prefill_fp8kv, (int)(sizeof(k_prefill_fp8kv) / sizeof(k_prefill_fp8kv[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_gqa12_fp8, r4d_rad_attn_prefill_h256_gqa12_fp8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h256_gqa12_fp8kv_bc", "attn_paged", "attn",
     "Paged E4M3 cache attention with split-KV decode and verification",
     "H256/GQA12/page4",
     "bf16 query and output, E4M3 K and V",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_fp8kv, (int)(sizeof(k_decode_fp8kv) / sizeof(k_decode_fp8kv[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h256_gqa12_fp8, r4d_rad_attn_decode_h256_gqa12_fp8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_decode_gq_h256_gqa12_fp8kv_bc", "attn_paged_gate_quant", "attn",
     "Paged split-KV decode with the output gate and quantiser in the merge",
     "H256/GQA12/page4",
     "bf16 query and gated output, E4M3 K and V, group-128 quantised output",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_gq_fp8kv, (int)(sizeof(k_decode_gq_fp8kv) / sizeof(k_decode_gq_fp8kv[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_gq_h256_gqa12_fp8, r4d_rad_attn_decode_h256_gqa12_fp8_scratch, nullptr, nullptr, r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant, 0},
};

const char* const kChainedRows[] = {
    "attn_decode_h256_gqa12_fp8kv_bc",
};

}  // namespace

int bc_attn_gqa12_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_gqa12_row_at(int i) { return i >= 0 && i < bc_attn_gqa12_row_count() ? &kRows[i] : nullptr; }
int bc_attn_gqa12_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_attn_gqa12_chain(const RadKernelInfo* k) {
    if (!bc_attn_gqa12_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}
