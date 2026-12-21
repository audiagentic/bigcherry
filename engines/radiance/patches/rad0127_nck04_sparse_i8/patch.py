"""Nano sparse MQA, mixed KV on the trunk only. Reuse the existing ABI44 writer."""

import re

from bigcherry.patcher import Edit, FilePatch


def edit(name, old, new):
    mark = "/* NCK04_" + name.upper().replace("-", "_") + " */"
    return Edit(
        id="nck04-" + name,
        anchor=re.escape(old),
        mode="replace",
        text=mark + " " + new,
        guard=re.escape(mark),
        expect_matches=1,
        max_span_lines=6,
        rationale="NCK04: keep the packed layout specific to Nano sparse attention.",
    )


def file(path, *changes):
    return FilePatch(
        path=path,
        language="none",
        description="Nano BF16/I8 sparse cache",
        edits=changes,
    )


MAIN = file(
    "arch/mistrallarge5/mistrallarge5.cpp",
    edit(
        "probe",
        "out->kv_fp8_ok = 1;",
        """out->kv_fp8_ok = 1;
    if (meta->n_head == 16 && meta->n_head_kv == 1)
        out->kv_layout_ok = 1u << RAD_KVQ_B16I8;""",
    ),
    edit(
        "admit",
        "if (owned && (!ctx->expert_split",
        """const bool mixed = ctx->kv_layout == RAD_KVQ_B16I8 && ctx->kv_dtype == RAD_U8;
    if (ctx->kv_layout != RAD_KVQ_NONE && (!mixed || (world != 1 && !owned) ||
        meta->n_head != 16 || meta->n_head_kv != 1)) return RAD_E_UNSUPPORTED;
    if (owned && (!ctx->expert_split""",
    ),
    edit(
        "dtype",
        "rad_kv_cache_dtype(ctx, RAD_BF16) != RAD_BF16",
        "(!mixed && rad_kv_cache_dtype(ctx, RAD_BF16) != RAD_BF16)",
    ),
    edit(
        "message",
        'fprintf(stderr, "Nano TP3 requires expert-split, BF16 KV',
        'fprintf(stderr, "Nano TP3 requires expert-split and BF16 or bf16_i8 KV',
    ),
    edit(
        "allow",
        "if (kv_dt != RAD_BF16 && kv_dt != RAD_F8E4M3)",
        "if (!mixed && kv_dt != RAD_BF16 && kv_dt != RAD_F8E4M3)",
    ),
    edit(
        "draft",
        "m.mtp_sdsa_cfg = m.sdsa_cfg;",
        """m.mtp_sdsa_cfg = m.sdsa_cfg;
    m.sdsa_cfg.b16i8 = mixed;
    m.mtp_sdsa_cfg.b16i8 = false;""",
    ),
    edit(
        "split",
        "if (m.mtp_sdsa_cfg.fp8_kv != m.sdsa_cfg.fp8_kv)",
        "if (m.sdsa_cfg.b16i8 || m.mtp_sdsa_cfg.fp8_kv != m.sdsa_cfg.fp8_kv)",
    ),
    edit(
        "notice",
        "if (s.fp8_kv && !m.sdsa_cfg.fp8_kv",
        "if (!mixed && s.fp8_kv && !m.sdsa_cfg.fp8_kv",
    ),
)

ATTN = file(
    "arch/mistrallarge5/rad_block_sdsa.h",
    edit("flag", "bool fp8_kv = false;", "bool fp8_kv = false, b16i8 = false;"),
    edit(
        "empty",
        "d.dtype = RAD_BF16;\n                d.n_head_kv = 1;",
        """d.dtype = cfg.b16i8 ? RAD_U8 : RAD_BF16;
                if (cfg.b16i8) d.kv_layout = RAD_KVQ_B16I8;
                d.n_head_kv = 1;""",
    ),
    edit(
        "index",
        "RAD_ARCH_TRY(rad_kv_group_zero(b, out_caches->core));",
        """RAD_ARCH_TRY(rad_kv_group_zero(b, out_caches->core));
            }
            if (!out_caches->index) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.n_head_kv = 1;""",
    ),
    edit(
        "layout",
        "if (cfg.fp8_kv) {",
        """if (cfg.b16i8) {
                d.dtype = RAD_U8;
                d.kv_layout = RAD_KVQ_B16I8;
                d.head_dim = kHeadDim;
            } else if (cfg.fp8_kv) {""",
    ),
    edit(
        "store",
        'RAD_STR("kv_dtype", "bf16")',
        'RAD_STR("kv_dtype", cfg.b16i8 ? "bf16_i8" : "bf16")',
    ),
    edit(
        "resident",
        "core_bs = stream_core ? kCoreBlockStream : kKvBlock;",
        """if (stream_core && cfg.b16i8) return RAD_E_UNSUPPORTED;
        core_bs = stream_core ? kCoreBlockStream : kKvBlock;""",
    ),
    edit(
        "read",
        'RAD_STR("dtype", "bf16"),\n                                          RAD_STR("kv_dtype", cfg.fp8_kv ? "fp8_ds" : "bf16")',
        'RAD_STR("dtype", "bf16"),\n                                          RAD_STR("kv_dtype", cfg.b16i8 ? "bf16_i8" : cfg.fp8_kv ? "fp8_ds" : "bf16")',
    ),
)
BUILDER = file(
    "core/build/rad_builder.cpp",
    edit(
        "draft-page",
        'group.name == "kv_sdsa_core"',
        'group.name == "kv_sdsa_core" || group.name == "mtp.kv_sdsa_core"',
    ),
)

ROWS = file(
    "libr4d/r4d_rows.cpp",
    edit(
        "constraints",
        "static const RadConstraint cMqaSparseBf16[]",
        """static const RadConstraint cMqaSparseB16I8[] = {
    C_GE("M",1), C_LE("M",65535), C_EQ("heads",16), C_EQ("head_dim",256),
    C_EQ("block_size",16), C_IN("dtype","bf16"), C_IN("kv_dtype","bf16_i8") };
static const RadConstraint cMqaSparseBf16[]""",
    ),
    edit(
        "register",
        'ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16",',
        """ROW_DEV_NOTUNE("mqa_attn_sparse_h256_b16i8", "mqa_attn_sparse", "attn",
    "Nano sparse MQA, BF16 keys and group-scaled INT8 values", "H256, 16 heads, page 16",
    "bf16 q and out, bf16_i8 cache", R4D_PRIO_ONLY, cMqaSparseB16I8,
    r4d_rad_mqa_attn_sparse_h256, r4d_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16",""",
    ),
)

HIP = file(
    "libr4d/r4d_attn_mqa_sparse_h256.hip",
    edit(
        "format",
        '#include "r4d_common.h"',
        '#include "r4d_common.h"\n#include "r4d_b16_kv.h"',
    ),
    edit(
        "unpack",
        "template <bool H8>\n__device__ __forceinline__ void mqa_sparse_h256_bf16_body()",
        """template <bool Packed>
__device__ __forceinline__ r4d_u32x4 nck_value_rad0127(const uint8_t* row, int lane) {
    if constexpr (!Packed) return *(g_cu32x4)(row + kD * 2 + lane * 16);
    using F = R4dKvBytes<RAD_KVQ_B16I8>;
    static_assert(F::group > 0 && F::row16 == F::value_scale16 + 16 * sizeof(_Float16) / F::group);
    // A lane's eight consecutive values share a scale. Round once entering the BF16 PV tile.

    typedef signed char I8x8 __attribute__((ext_vector_type(8)));
    static_assert(kD == 32 * sizeof(I8x8) && F::group % sizeof(I8x8) == 0);
    const int d = lane * sizeof(I8x8);
    const I8x8 q = *(const I8x8*)(row + kD / 16 * F::value16 + d);
    const float scale = (float)*(const _Float16*)(row + kD / 16 * F::value_scale16 + 2 * (d / F::group));
    v8s_t v;
#pragma unroll
    for (int i=0; i<8; ++i) v[i] = (short)f32_to_bf16((float)q[i] * scale);
    return __builtin_bit_cast(r4d_u32x4, v);
}

template <bool H8, bool Packed>
__device__ __forceinline__ void mqa_sparse_h256_bf16_body()""",
    ),
    edit(
        "flat",
        "for (int j = 0; j < 4; ++j)\n                    raw_v[j] = *(g_cu32x4)((kv + (size_t)off[j]) + kD * 2 + lane * 16);",
        "for (int j = 0; j < 4; ++j)\n                    raw_v[j] = nck_value_rad0127<Packed>(kv + (size_t)off[j], lane);",
    ),
    edit(
        "flat-tail",
        "if ((ok_bits >> j) & 1u)\n                        raw_v[j] = *(g_cu32x4)((kv + (size_t)off[j]) + kD * 2 + lane * 16);",
        "if ((ok_bits >> j) & 1u)\n                        raw_v[j] = nck_value_rad0127<Packed>(kv + (size_t)off[j], lane);",
    ),
    edit(
        "paged",
        "for (int j = 0; j < 4; ++j) raw_v[j] = *(g_cu32x4)(rp[j] + kD * 2 + lane * 16);",
        "for (int j = 0; j < 4; ++j) raw_v[j] = nck_value_rad0127<Packed>(rp[j], lane);",
    ),
    edit(
        "paged-tail",
        "if (rp[j]) raw_v[j] = *(g_cu32x4)(rp[j] + kD * 2 + lane * 16);",
        "if (rp[j]) raw_v[j] = nck_value_rad0127<Packed>(rp[j], lane);",
    ),
    edit(
        "kernel",
        "template <bool FP8, bool H8, class CH>",
        "template <bool FP8, bool H8, class CH, bool Packed>",
    ),
    edit(
        "body",
        "mqa_sparse_h256_bf16_body<H8>();",
        "mqa_sparse_h256_bf16_body<H8, Packed>();",
    ),
    edit(
        "emit",
        "template <bool FP8, bool H8>",
        "template <bool FP8, bool H8, bool Packed = false>",
    ),
    edit(
        "chain",
        "mqa_sparse_h256_kernel<FP8, H8, r4dchain>",
        "mqa_sparse_h256_kernel<FP8, H8, r4dchain, Packed>",
    ),
    edit(
        "plain",
        "mqa_sparse_h256_kernel<FP8, H8, R4dUnchained>",
        "mqa_sparse_h256_kernel<FP8, H8, R4dUnchained, Packed>",
    ),
    edit(
        "accept",
        "if (kvd && *kvd) {",
        """const bool mixed = kvd && !std::strcmp(kvd, "bf16_i8");
    if (mixed && (heads != 16 || bs != 16)) return R4D_NO(RAD_E_UNSUPPORTED);
    if (!mixed && kvd && *kvd) {""",
    ),
    edit(
        "bytes",
        "kv->dtype != (fp8 ? RAD_U8 : RAD_BF16)",
        "kv->dtype != ((fp8 || mixed) ? RAD_U8 : RAD_BF16)",
    ),
    edit(
        "row",
        "const long row = fp8 ?",
        "const long row = mixed ? kD / 16 * R4dKvBytes<RAD_KVQ_B16I8>::row16 : fp8 ?",
    ),
    edit(
        "stride",
        "const long eb = fp8 ? 1 : 2",
        "const long eb = (fp8 || mixed) ? 1 : 2",
    ),
    edit(
        "dispatch",
        "const int rc = fp8",
        """const int rc = mixed
        ? emit_mqa_main<false, false, true>(s, chain_main, grid, m)
        : fp8""",
    ),
)

REF = file(
    "libref/ref_sdsa.cpp",
    edit(
        "ref-type",
        "bool fp8 = false;",
        """bool fp8 = false;
    const bool mixed = kvd && !std::strcmp(kvd, "bf16_i8");""",
    ),
    edit(
        "ref-accept",
        'if (!std::strcmp(kvd, "fp8_ds")) {',
        """if (mixed) {
            if (kv->dtype != RAD_U8 || D != 256 || bs != 16) return RAD_E_SHAPE;
        } else if (!std::strcmp(kvd, "fp8_ds")) {""",
    ),
    edit(
        "ref-row",
        "const int64_t row = fp8 ?",
        "const int64_t row = mixed ? 784 : fp8 ?",
    ),
    edit(
        "ref-kv",
        "if (!fp8) return ldt(kv, kb + c);",
        """if (mixed) {
            const uint8_t* rowp = (const uint8_t*)kv->data + kb;
            uint16_t bits;
            if (c < D) {
                std::memcpy(&bits, rowp + c * 2, 2);
                return bf16_to_f32(bits);
            }
            const int64_t v = c - D;
            std::memcpy(&bits, rowp + 768 + (v / 32) * 2, 2);
            return round_dt(RAD_BF16, (float)(int8_t)rowp[512 + v] * f16_to_f32(bits));
        }
        if (!fp8) return ldt(kv, kb + c);""",
    ),
)
PATCHES = (MAIN, ATTN, BUILDER, ROWS, HIP, REF)
