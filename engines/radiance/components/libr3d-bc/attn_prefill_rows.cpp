// The paged-prefill attention rows for every cache layout of libr4d's unit r4d_attn_paged_h256_gqa6 (built in units/attn.hip: libr4d's text through the shim, with the
// transitional launch-site block of native/r4d_attn_paged_h256_gqa6.hip.rw), served from here instead of libr3 (RCS29 S08a). Priority, constraints,
// launchers, scratch hooks and operand shape are libr4d's, row for row; concurrent 1 is libr4d's answer (these rows are not in its chain list).
// The E4M3 rows read the cache through the DT16<1> conversion, which libr3 rewrites; here shim/bc_attn_fp8_f16.h supplies the same conversion as an explicit specialisation
// over the unchanged upstream header (no rewrite), and the compiled kernels are byte-identical to libr3's (RCS29 S08b).
// tools/tests/release/test_attn_prefill_in_libr3d_bc.py compares this table with libr4d's descriptors after macro expansion, field by field.
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "rad_builder.h"  // RAD_ATTN_FP8_QK, RAD_ATTN_FP8_PV: the prefill_fp8 values the opt-in rows select on

namespace {

// Constraint arrays: libr4d spells them out per row family; the expanded elements are what tools/tests/release/test_attn_prefill_in_libr3d_bc.py compares.
const RadConstraint kP_i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};

const RadConstraint kP_fp8kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"),
};

const RadConstraint kP_fp8_qk8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_QK),
};

const RadConstraint kP_fp8_pv8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_PV),
};

const RadConstraint kP_fp8_qk8pv8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_QK | RAD_ATTN_FP8_PV),
};

const RadConstraint kP_fp8v4_qk8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_v4"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_QK),
};

const RadConstraint kP_fp8v4_pv8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_v4"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_PV),
};

const RadConstraint kP_fp8v4_qk8pv8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_v4"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_QK | RAD_ATTN_FP8_PV),
};

const RadConstraint kP_k6v4_qk8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "k6_v4"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_QK),
};

const RadConstraint kP_k6v4_pv8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "k6_v4"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_PV),
};

const RadConstraint kP_k6v4_qk8pv8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "k6_v4"), RAD_CEQ("prefill_fp8", RAD_ATTN_FP8_QK | RAD_ATTN_FP8_PV),
};

const RadConstraint kP_bf16kv[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa6_i8_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 6 queries per kv head, paged block 16, varlen",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kP_i8, (int)(sizeof(kP_i8) / sizeof(kP_i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_i8, r4d_rad_attn_prefill_h256_i8_scratch, nullptr, nullptr, 0, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_prefill_h256_gqa6_fp8kv_bc", "attn_paged", "attn",
     "Native E4M3 paged prefill",
     "H256/GQA6/page16",
     "BF16 Q, native E4M3 K and V",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kP_fp8kv, (int)(sizeof(kP_fp8kv) / sizeof(kP_fp8kv[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_fp8, r4d_rad_attn_prefill_h256_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_prefill_h256_gqa6_fp8_qk8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "fp8_e4m3, qk8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_fp8_qk8, (int)(sizeof(kP_fp8_qk8) / sizeof(kP_fp8_qk8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_fp8_qk8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_fp8_pv8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "fp8_e4m3, pv8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_fp8_pv8, (int)(sizeof(kP_fp8_pv8) / sizeof(kP_fp8_pv8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_fp8_pv8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_fp8_qk8pv8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "fp8_e4m3, qk8pv8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_fp8_qk8pv8, (int)(sizeof(kP_fp8_qk8pv8) / sizeof(kP_fp8_qk8pv8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_fp8_qk8pv8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_fp8v4_qk8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "fp8_v4, qk8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_fp8v4_qk8, (int)(sizeof(kP_fp8v4_qk8) / sizeof(kP_fp8v4_qk8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_fp8v4_qk8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_fp8v4_pv8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "fp8_v4, pv8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_fp8v4_pv8, (int)(sizeof(kP_fp8v4_pv8) / sizeof(kP_fp8v4_pv8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_fp8v4_pv8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_fp8v4_qk8pv8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "fp8_v4, qk8pv8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_fp8v4_qk8pv8, (int)(sizeof(kP_fp8v4_qk8pv8) / sizeof(kP_fp8v4_qk8pv8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_fp8v4_qk8pv8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_k6v4_qk8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "k6_v4, qk8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_k6v4_qk8, (int)(sizeof(kP_k6v4_qk8) / sizeof(kP_k6v4_qk8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_k6v4_qk8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_k6v4_pv8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "k6_v4, pv8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_k6v4_pv8, (int)(sizeof(kP_k6v4_pv8) / sizeof(kP_k6v4_pv8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_k6v4_pv8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_k6v4_qk8pv8_bc", "attn_paged", "attn",
     "Opt-in unsplit E4M3 prefill products",
     "H256/GQA6/page16",
     "k6_v4, qk8pv8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL_FP8, kP_k6v4_qk8pv8, (int)(sizeof(kP_k6v4_qk8pv8) / sizeof(kP_k6v4_qk8pv8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_k6v4_qk8pv8, nullptr, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_prefill_h256_gqa6_bf16kv_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 6 queries per kv head, paged block 16, varlen",
     "bf16 query, bf16 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kP_bf16kv, (int)(sizeof(kP_bf16kv) / sizeof(kP_bf16kv[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_bf16, r4d_rad_attn_prefill_h256_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
};

}  // namespace

int bc_attn_prefill_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_prefill_row_at(int i) { return i >= 0 && i < bc_attn_prefill_row_count() ? &kRows[i] : nullptr; }
int bc_attn_prefill_owns(const RadKernelInfo* k) { return k >= kRows && k < kRows + bc_attn_prefill_row_count() ? 1 : 0; }
