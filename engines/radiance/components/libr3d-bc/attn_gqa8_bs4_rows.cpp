// The Qwen4 attention rows of libr4d's unit r4d_attn_paged_h256_gqa8_bs4 (geometry only; the body is r4d_attn_paged_gqa8.hip): paged prefill, split-KV decode and the
// two gated decode forms, for the bf16, int8, rotated int4 and rotated int6 caches, 8 queries per KV head, 4-token pages (RCS29 S08d). The unit is built in units/attn8.hip
// from libr4d's text through the shim, with no rewrite of it: libr3 carries no block for this unit. Priority, constraints, launchers, scratch hooks, operand shapes and fusion
// hooks (r4d_fuse.cpp, libr4d's own) are libr4d's, row for row; tAttnSplit is libr4d's one tunable. Concurrent 1 is libr4d's answer (no stateful prefix matches), chain 2 for
// the four plain decode rows only (libr4d's kChained; the gated forms chain only behind an opt-in that names the gqa-6 rows).
// tools/tests/release/test_attn_gqa8_bs4_in_libr3d_bc.py compares this table, the tunable and the answers with libr4d's after macro expansion, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"

namespace {

const int64_t kSplits[] = { 0, 8, 16, 32, 64 };
const RadTunable tAttnSplit[] = {
  { "splits", kSplits, (int)(sizeof(kSplits) / sizeof(kSplits[0])), 0, "split-KV segments per sequence. 0 = libr4d's split law" },
};

const RadConstraint k_prefill_bf16kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};

const RadConstraint k_decode_bf16kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};

const RadConstraint k_decode_gq_bf16kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadConstraint k_decode_ghq_bf16kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadConstraint k_prefill_i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};

const RadConstraint k_decode_i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};

const RadConstraint k_decode_gq_i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadConstraint k_decode_ghq_i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadConstraint k_prefill_i4r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i4r"),
};

const RadConstraint k_decode_i4r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i4r"),
};

const RadConstraint k_decode_gq_i4r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i4r"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadConstraint k_decode_ghq_i4r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i4r"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadConstraint k_prefill_i6r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i6r"),
};

const RadConstraint k_decode_i6r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i6r"),
};

const RadConstraint k_decode_gq_i6r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i6r"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadConstraint k_decode_ghq_i6r[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i6r"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};

const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa8_bs4_bf16kv_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 8 queries per kv head, paged block 4, varlen",
     "bf16 query, bf16 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, k_prefill_bf16kv, (int)(sizeof(k_prefill_bf16kv) / sizeof(k_prefill_bf16kv[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_gqa8_bs4_bf16, r4d_rad_attn_prefill_h256_gqa8_bs4_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h256_gqa8_bs4_bf16kv_bc", "attn_paged", "attn",
     "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
     "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
     "bf16 query, bf16 kv cache, bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_bf16kv, (int)(sizeof(k_decode_bf16kv) / sizeof(k_decode_bf16kv[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h256_gqa8_bs4_bf16, r4d_rad_attn_decode_h256_gqa8_bs4_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_decode_gq_h256_gqa8_bs4_bf16kv_bc", "attn_paged_gate_quant", "attn",
     "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
     "attn_decode_h256_gqa8_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_gq_bf16kv, (int)(sizeof(k_decode_gq_bf16kv) / sizeof(k_decode_gq_bf16kv[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_gq_h256_gqa8_bs4_bf16, r4d_rad_attn_decode_h256_gqa8_bs4_scratch, nullptr, nullptr, r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant, 0},
    {"attn_decode_ghq_h256_gqa8_bs4_bf16kv_bc", "attn_paged_gate_had_quant", "attn",
     "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
     "attn_decode_gq_h256_gqa8_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_ghq_bf16kv, (int)(sizeof(k_decode_ghq_bf16kv) / sizeof(k_decode_ghq_bf16kv[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16, r4d_rad_attn_decode_h256_gqa8_bs4_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant, 0},
    {"attn_prefill_h256_gqa8_bs4_i8_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 8 queries per kv head, paged block 4, varlen",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, k_prefill_i8, (int)(sizeof(k_prefill_i8) / sizeof(k_prefill_i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_gqa8_bs4_i8, r4d_rad_attn_prefill_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h256_gqa8_bs4_i8_bc", "attn_paged", "attn",
     "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
     "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_i8, (int)(sizeof(k_decode_i8) / sizeof(k_decode_i8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h256_gqa8_bs4_i8, r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
    {"attn_decode_gq_h256_gqa8_bs4_i8_bc", "attn_paged_gate_quant", "attn",
     "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
     "attn_decode_h256_gqa8_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_gq_i8, (int)(sizeof(k_decode_gq_i8) / sizeof(k_decode_gq_i8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_gq_h256_gqa8_bs4_i8, r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_quant, 0},
    {"attn_decode_ghq_h256_gqa8_bs4_i8_bc", "attn_paged_gate_had_quant", "attn",
     "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
     "attn_decode_gq_h256_gqa8_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_ghq_i8, (int)(sizeof(k_decode_ghq_i8) / sizeof(k_decode_ghq_i8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i8, r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant, 0},
    {"attn_prefill_h256_gqa8_bs4_i4r_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 8 queries per kv head, paged block 4, varlen",
     "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (un-rotated at the store)",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, k_prefill_i4r, (int)(sizeof(k_prefill_i4r) / sizeof(k_prefill_i4r[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_gqa8_bs4_i4r, r4d_rad_attn_prefill_h256_gqa8_bs4_i4r_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h256_gqa8_bs4_i4r_bc", "attn_paged", "attn",
     "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
     "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
     "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_i4r, (int)(sizeof(k_decode_i4r) / sizeof(k_decode_i4r[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h256_gqa8_bs4_i4r, r4d_rad_attn_decode_h256_gqa8_bs4_i4r_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
    {"attn_decode_gq_h256_gqa8_bs4_i4r_bc", "attn_paged_gate_quant", "attn",
     "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
     "attn_decode_h256_gqa8_bs4_i4r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_gq_i4r, (int)(sizeof(k_decode_gq_i4r) / sizeof(k_decode_gq_i4r[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_gq_h256_gqa8_bs4_i4r, r4d_rad_attn_decode_h256_gqa8_bs4_i4r_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_quant, 0},
    {"attn_decode_ghq_h256_gqa8_bs4_i4r_bc", "attn_paged_gate_had_quant", "attn",
     "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
     "attn_decode_gq_h256_gqa8_bs4_i4r's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query (rotated at load), i4r kv cache (4-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_ghq_i4r, (int)(sizeof(k_decode_ghq_i4r) / sizeof(k_decode_ghq_i4r[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i4r, r4d_rad_attn_decode_h256_gqa8_bs4_i4r_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant, 0},
    {"attn_prefill_h256_gqa8_bs4_i6r_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 8 queries per kv head, paged block 4, varlen",
     "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (un-rotated at the store)",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, k_prefill_i6r, (int)(sizeof(k_prefill_i6r) / sizeof(k_prefill_i6r[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_gqa8_bs4_i6r, r4d_rad_attn_prefill_h256_gqa8_bs4_i6r_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h256_gqa8_bs4_i6r_bc", "attn_paged", "attn",
     "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
     "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
     "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), bf16 out (the merge un-rotates), f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_i6r, (int)(sizeof(k_decode_i6r) / sizeof(k_decode_i6r[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h256_gqa8_bs4_i6r, r4d_rad_attn_decode_h256_gqa8_bs4_i6r_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
    {"attn_decode_gq_h256_gqa8_bs4_i6r_bc", "attn_paged_gate_quant", "attn",
     "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
     "attn_decode_h256_gqa8_bs4_i6r's geometry; gate_quant_fp8 over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_gq_i6r, (int)(sizeof(k_decode_gq_i6r) / sizeof(k_decode_gq_i6r[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_gq_h256_gqa8_bs4_i6r, r4d_rad_attn_decode_h256_gqa8_bs4_i6r_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_quant, 0},
    {"attn_decode_ghq_h256_gqa8_bs4_i6r_bc", "attn_paged_gate_had_quant", "attn",
     "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
     "attn_decode_gq_h256_gqa8_bs4_i6r's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query (rotated at load), i6r kv cache (6-bit K and V rotated, one f16 scale each per token and head), the merged row un-rotated before the gate, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_ghq_i6r, (int)(sizeof(k_decode_ghq_i6r) / sizeof(k_decode_ghq_i6r[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i6r, r4d_rad_attn_decode_h256_gqa8_bs4_i6r_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant, 0},
};

const char* const kChainedRows[] = {
    "attn_decode_h256_gqa8_bs4_bf16kv_bc",
    "attn_decode_h256_gqa8_bs4_i8_bc",
    "attn_decode_h256_gqa8_bs4_i4r_bc",
    "attn_decode_h256_gqa8_bs4_i6r_bc",
};

}  // namespace

int bc_attn_gqa8_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_gqa8_row_at(int i) { return i >= 0 && i < bc_attn_gqa8_row_count() ? &kRows[i] : nullptr; }
int bc_attn_gqa8_owns(const RadKernelInfo* k) { return k >= kRows && k < kRows + bc_attn_gqa8_row_count() ? 1 : 0; }
int bc_attn_gqa8_chain(const RadKernelInfo* k) {
    if (!bc_attn_gqa8_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}
