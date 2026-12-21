// Muse Glimmer / MiniCPM5-2B attention rows at head_dim 128, eight queries per kv head, page 16 (GLM05): the global prefill and decode rows of libr4d's
// r4d_attn_paged_gqa8 (built in units/attn_gqa8.hip, libr4d's text through the shim, no rewrite), the window prefill rows of r4d_attn_paged_h128_gqa8w, and the
// query-row body of r4d_attn_paged_h256_gqa6 (the gqa-4 kernel with each kv head mapped onto two query groups), which the two halves of a verify of 9 to 16
// positions need: libr4d serves it under attn_paged_qrow, which the Glimmer block never asks for, so it is registered here under attn_paged as well.
// The qrow rows add q_len >= 9: below that the decode rows of this file and of the window row answer, and one op group must not hold two rows for a shape.
// Descriptors are libr4d's, field for field (strings, constraints, priority, launch, scratch, shape), except the qrow rows' op name.
// tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py compares this table with libr4d's descriptors after macro expansion.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "attn_tunables.h"

extern "C" int bc_rad_attn_prefill_h128_gqa8_b16i8(const RadArgs*, RadStream);
extern "C" int bc_rad_attn_decode_h128_gqa8_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa8_b16i8_scratch(const RadArgs*);
extern "C" int bc_rad_attn_window_h128_gqa8_b16i8(const RadArgs*, RadStream);

namespace {

const RadConstraint kPrefI8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kPrefBf16[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};
const RadConstraint kDecI8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CLE("q_len", 8),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kDecBf16[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CLE("q_len", 8),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};
const RadConstraint kPrefWI8[] = {
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kPrefWBf16[] = {
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};
const RadConstraint kQrowI8[] = {
    RAD_CGE("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CGE("q_len", 9), RAD_CLE("q_len", 16),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kQrowBf16[] = {
    RAD_CGE("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CGE("q_len", 9), RAD_CLE("q_len", 16),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};
const RadConstraint kPrefB16I8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kDecB16I8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CLE("q_len", 8),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kWinB16I8[] = {
    RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CGE("window", 0),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadKernelInfo kRows[] = {
    {"attn_prefill_h128_gqa8_i8_bc", "attn_paged", "attn", "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 8 queries per kv head, paged block 16, varlen",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefI8, (int)(sizeof(kPrefI8) / sizeof(kPrefI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h128_gqa8_i8, nullptr, nullptr, nullptr, nullptr},
    {"attn_prefill_h128_gqa8_bf16kv_bc", "attn_paged", "attn", "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 8 queries per kv head, paged block 16, varlen",
     "bf16 query, bf16 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefBf16, (int)(sizeof(kPrefBf16) / sizeof(kPrefBf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h128_gqa8_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_decode_h128_gqa8_i8_bc", "attn_paged", "attn", "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecI8, (int)(sizeof(kDecI8) / sizeof(kDecI8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h128_gqa8_i8, r4d_rad_attn_decode_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr},
    {"attn_decode_h128_gqa8_bf16kv_bc", "attn_paged", "attn", "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
     "bf16 query, bf16 kv cache, bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecBf16, (int)(sizeof(kDecBf16) / sizeof(kDecBf16[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h128_gqa8_bf16, r4d_rad_attn_decode_h128_gqa8_scratch, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_prefill_h128_gqa8w_i8_bc", "attn_paged", "attn", "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefWI8, (int)(sizeof(kPrefWI8) / sizeof(kPrefWI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h128_gqa8w_i8, nullptr, nullptr, nullptr, nullptr},
    {"attn_prefill_h128_gqa8w_bf16kv_bc", "attn_paged", "attn", "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
     "bf16 query, bf16 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefWBf16, (int)(sizeof(kPrefWBf16) / sizeof(kPrefWBf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h128_gqa8w_bf16, nullptr, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_qrow_h128_gqa8_i8_bc", "attn_paged", "attn", "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
     "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
     "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kQrowI8, (int)(sizeof(kQrowI8) / sizeof(kQrowI8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_qrow_h128_gqa8_i8, r4d_rad_attn_qrow_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr},
    {"attn_qrow_h128_gqa8_bf16kv_bc", "attn_paged", "attn", "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
     "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
     "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kQrowBf16, (int)(sizeof(kQrowBf16) / sizeof(kQrowBf16[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_qrow_h128_gqa8_bf16, r4d_rad_attn_qrow_h128_gqa8_scratch, nullptr, nullptr, nullptr},
    {"attn_prefill_h128_gqa8_b16i8_bc", "attn_paged", "attn", "paged causal attention over a packed 16/8 cache (prefill / chunked prefill)",
     "head_dim 128, 8 queries per kv head, paged block 16, varlen", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefB16I8, (int)(sizeof(kPrefB16I8) / sizeof(kPrefB16I8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_prefill_h128_gqa8_b16i8, nullptr, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_decode_h128_gqa8_b16i8_bc", "attn_paged", "attn", "paged attention over a packed 16/8 cache, split-KV (decode / speculative verify)",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window", "bf16 query, bf16_i8 kv cache, bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecB16I8, (int)(sizeof(kDecB16I8) / sizeof(kDecB16I8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa8_b16i8, bc_rad_attn_decode_h128_gqa8_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_window_h128_gqa8_b16i8kv_bc", "attn_paged", "attn", "paged attention over a packed 16/8 cache, any window, causal or not; split-KV with a merge where tiles are few",
     "head_dim 128, 8 queries per kv head, paged block 16, any q_len, varlen", "bf16 query, bf16_i8 kv cache, bf16 out, f32 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW, kWinB16I8, (int)(sizeof(kWinB16I8) / sizeof(kWinB16I8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_window_h128_gqa8_b16i8, r4d_rad_attn_window_h128_scratch, nullptr, nullptr, r4d_shape_attn_paged},
};

const char* const kChainedRows[] = {
    "attn_decode_h128_gqa8_i8_bc",
    "attn_decode_h128_gqa8_bf16kv_bc",
};

}  // namespace

int bc_attn_h128_gqa8_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_h128_gqa8_row_at(int i) { return i >= 0 && i < bc_attn_h128_gqa8_row_count() ? &kRows[i] : nullptr; }
int bc_attn_h128_gqa8_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_attn_h128_gqa8_chain(const RadKernelInfo* k) {
    if (!bc_attn_h128_gqa8_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}
