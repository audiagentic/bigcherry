"""Packed bf16_i8 KV: BF16 keys, int8 values with an FP16 scale a group.

One patch over the ABI44 KV contract (rad0048): the runtime option and planning, the typed stores and
readers, the H256 GQA6/GQA8/GQA12 geometries, the Qwen3.8 and Qwen4-Exp declarations and their tests. It
replaces rad0049 to rad0052; the BF16-key/E4M3-value and native E4M3 Flash-Next paths they also
carried are retired (patches/archive). The Qwen35 DFlash2 drafter's native E4M3 cache over a packed
trunk stays.
"""
from __future__ import annotations

import re
from pathlib import Path

from bigcherry.patcher import Edit, FilePatch


def _replace(edit_id: str, before: str, after: str) -> Edit:
    return Edit(
        id=edit_id, anchor=re.escape(before), text=after, mode="replace", guard=re.escape(after),
        expect_matches=1, max_span_lines=before.count("\n") + 1,
        rationale="long-anchor: exact reviewed context of the packed bf16_i8 KV change",
    )


# NB the registry's implementation_digest is the hash of this file only, not of the owned files: a
# change to an owned file must also change this revision, or a cached patched source tree is reused.
_OWNED_REVISION = 1


def _owned(path: str, edit_id: str) -> FilePatch:
    """A file this package creates, read as it stands."""
    contents = Path(__file__).with_name(Path(path).name).read_text(encoding="utf-8")
    return FilePatch(path=path, language="none", create=True, edits=(
        Edit(id=edit_id, anchor=r"\A", mode="insert_after", text=contents,
             guard=re.escape(contents.splitlines()[0]), expect_matches=1,
             rationale="long-anchor: create a file this package owns; no vendor edit"),
    ))


# The B16 kernel templates are owned files. Upstream's template is compiled out in place; bounds are
# constrained, so a moved section boundary fails the rebase check instead of truncating a definition.
_PREFILL_SIG = (r"^template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT, int WIN = 0>\n"
                r"__global__ __launch_bounds__\(NWARPS \* 32\)[^\n]*\n"
                r"void r4d_attn_prefill_kernel\(const R4DArgs a\)\n")
_DECODE_SIG = (r"^template<int NWARPS, int TILE, int HEAD_DIM, int GQA, int BS, int KVP, int OPT,\n"
               r"         int WIN = 0>\n__device__ __forceinline__\n"
               r"void r4d_attn_decode_body\(const R4DArgs& a, int splits\)\n")
_DECODE_NEXT = r"^// Vectorised merge, used by the h256 launcher"


def _fence(path, sig, next_def, header, tag) -> FilePatch:
    begin = f"#if 0 /* BC_B16_UPSTREAM_TEMPLATE_BEGIN (rad0056 {tag}) */\n"
    end = f'#endif /* BC_B16_UPSTREAM_TEMPLATE_END (rad0056 {tag}) */\n#include "{header}"\n'
    return FilePatch(path=path, language="none", edits=(
        Edit(id=f"b16-{tag}-fence-begin", anchor=sig, mode="insert_before", text=begin,
             guard=re.escape(begin.strip()), expect_matches=1, max_span_lines=sig.count(r"\n") + 1,
             rationale="long-anchor: fence the upstream template from its signature"),
        Edit(id=f"b16-{tag}-fence-end", anchor=(next_def if next_def else r"\Z"),
             mode="insert_before" if next_def else "insert_after",
             text=end if next_def else "\n" + end,
             guard=re.escape(f'#include "{header}"'), expect_matches=1, max_span_lines=1,
             rationale="close the fence before upstream's next definition (prefill: end of file)"),
    ))


PATCHES = (
    _owned("core/mem/packed_kv.h", "b16i8-packed-kv"),
    _owned("libr4d/bc_b16_decode_impl.h", "b16i8-bc-b16-decode-impl"),
    _owned("libr4d/bc_b16_prefill_impl.h", "b16i8-bc-b16-prefill-impl"),
    _owned("libr4d/bc_kv_rows.h", "b16i8-bc-kv-rows"),
    _owned("libr4d/r4d_b16_kv.h", "b16i8-r4d-b16-kv"),
    _owned("tests/bc_b16_kv_runtime_test.cpp", "b16i8-bc-b16-kv-runtime-test"),
    _fence("libr4d/r4d_attn_prefill_h256_gqa6.hip", _PREFILL_SIG, None, "bc_b16_prefill_impl.h", "prefill"),
    _fence("libr4d/r4d_attn_decode_h256_gqa6.hip", _DECODE_SIG, _DECODE_NEXT, "bc_b16_decode_impl.h", "decode"),
    FilePatch(path="arch/common/rad_arch.h", language="none", edits=(
        _replace("b16-draft-cache-choice",
                 r"""uint32_t layer_mask = 0, const char* group_name = "kv_draft") {""",
                 r"""uint32_t layer_mask = 0, const char* group_name = "kv_draft",
                            bool native_e4m3 = false) {"""),
        Edit(id="b16-draft-cache-native",
             anchor=re.escape(r"""    d.dtype     = (ctx && (ctx->kv_dtype == RAD_I4R || ctx->kv_dtype == RAD_I6R ||"""),
             mode="replace",
             text=r"""    // A packed Qwen35 trunk has its own H128 E4M3 draft kernels.
    d.dtype     = native_e4m3 ? (uint32_t)RAD_F8E4M3 :
                  (ctx && (ctx->kv_layout != RAD_KVQ_NONE ||
                           ctx->kv_dtype == RAD_I4R || ctx->kv_dtype == RAD_I6R ||""",
             guard=re.escape(r"""native_e4m3 ? (uint32_t)RAD_F8E4M3"""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
    )),
    FilePatch(path="arch/common/rad_block_attn_gated_q.h", language="none", edits=(
        _replace("b16-arch-q4-no-resolve",
                 r"""    if (qsa_sel && qsa_nsel)
        op_resolve = kv_resolve_declare""",
                 r"""    const bool resident_packed = rad_kvq_from_name(g.kv_dtype) != RAD_KVQ_NONE;
    if (!resident_packed && qsa_sel && qsa_nsel)
        op_resolve = kv_resolve_declare"""),
        _replace("b16-arch-no-stream-store",
                 r"""    if (rad_op_declared(b, "kv_store_streamed"))""",
                 r"""    if (!resident_packed && rad_op_declared(b, "kv_store_streamed"))"""),
        _replace("b16-arch-no-stream-fold",
                 r"""    if (rad_op_declared(b, "qk_norm_rope_gate_kv_store_streamed"))""",
                 r"""    if (!resident_packed && rad_op_declared(b, "qk_norm_rope_gate_kv_store_streamed"))"""),
    )),
    FilePatch(path="arch/common/rad_block_dflash2.h", language="none", edits=(
        Edit(id="b16-dflash-option",
             anchor=re.escape(r"""struct Dflash2MetaOpts {
"""),
             mode="replace",
             text=r"""struct Dflash2MetaOpts {
    /* Over a packed trunk the drafter keeps a native E4M3 cache (H128/GQA4/page16 only). */
    bool        native_cache_over_packed = false;
""",
             guard=re.escape(r"""native_cache_over_packed = false;"""),
             max_span_lines=2,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
        Edit(id="b16-dflash-native-context",
             anchor=re.escape(r"""        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, o.base_layer, kv_out));"""),
             mode="replace",
             text=r"""        const bool native_e4m3 = o.native_cache_over_packed && ctx->kv_layout != RAD_KVQ_NONE;
        if (native_e4m3 && (dg.head_dim != 128 || dg.gqa() != 4 || dc.block > 16)) {
            fprintf(stderr, "radiance: qwen35: DFlash2 over a B16 trunk requires "
                            "H128/GQA4/page16 and at most 16 query rows\n");
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, o.base_layer, kv_out,
                                      0, "kv_draft", native_e4m3));""",
             guard=re.escape(r"""const bool native_e4m3 = o.native_cache_over_packed"""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
    )),
    FilePatch(path="arch/museglimmer/museglimmer.cpp", language="none", edits=(
        Edit(id="b16-muse-groups",
             anchor=re.escape(r"""    const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
"""),
             mode="insert_before",
             text=r"""    const bool packed = ctx->kv_layout != RAD_KVQ_NONE;   /* BC_GLM09 */
    if (packed && (ctx->kv_layout != RAD_KVQ_B16I8 || g.head_dim != 128 || g.gqa() != 16)) {   /* only gqa-16 rows exist */
        fprintf(stderr, "radiance: museglimmer: the packed cache is bf16_i8 at head_dim 128 with 16 queries a KV head on each rank\n");
        return RAD_E_UNSUPPORTED;
    }
""",
             guard=re.escape(r"""BC_GLM09"""),
             max_span_lines=2,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
        Edit(id="b16-muse-window-layout",
             anchor=re.escape(r"""    m.kv_win = rad_decl_kv_group("""),
             mode="insert_before",
             text=r"""    sd.kv_layout = ctx->kv_layout;
""",
             guard=re.escape(r"""    sd.kv_layout = ctx->kv_layout;
"""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
        Edit(id="b16-muse-full-layout",
             anchor=re.escape(r"""    m.kv_full = rad_decl_kv_group("""),
             mode="insert_before",
             text=r"""    gd.kv_layout = ctx->kv_layout;
""",
             guard=re.escape(r"""    gd.kv_layout = ctx->kv_layout;
"""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
        _replace("b16-muse-op-dtype",
                 r"""    g.kv_dtype = rad_dtype_name(kvdt);""",
                 r"""    g.kv_dtype = packed ? rad_kvq_desc(ctx->kv_layout)->name : rad_dtype_name(kvdt);"""),
        Edit(id="b16-muse-probe",
             anchor=re.escape(r"""    /* The drafter denoises `block_size` positions, the anchor row proposes nothing. */"""),
             mode="insert_before",
             text=r"""    {   /* BC_GLM09: the 16/8 cache at head_dim 128 */
        const auto hd = meta->head_dim ? meta->head_dim : (meta->n_head ? meta->n_embd / meta->n_head : 0);
        out->kv_layout_ok = hd == 128 ? (1u << RAD_KVQ_B16I8) : 0;
    }
""",
             guard=re.escape(r"""out->kv_layout_ok = hd == 128"""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
    )),
    FilePatch(path="arch/qwen35_fp8/qwen35_fp8.cpp", language="none", edits=(
        _replace("qwen35-fp8-cpp-1",
                 r"""    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, m.g, o, &m.df, &m.dfw, &m.kv_draft));
""",
                 r"""    o.native_cache_over_packed = true;
    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, m.g, o, &m.df, &m.dfw, &m.kv_draft));
"""),
        _replace("qwen35-fp8-cpp-2",
                 r"""    RadKVGroupDecl fd{};
""",
                 r"""    if (ctx->kv_layout != RAD_KVQ_NONE &&
        (ctx->kv_dtype != RAD_U8 || g.head_dim != 256 || g.gqa() != 6 ||
         ctx->kv_layout != RAD_KVQ_B16I8)) {
        fprintf(stderr, "radiance: qwen35: the packed B16 cache requires H256/GQA6/page16\n");
        return RAD_E_UNSUPPORTED;
    }
    RadKVGroupDecl fd{};
"""),
        _replace("qwen35-fp8-cpp-3",
                 r"""    if ((fd.dtype == RAD_I4R || fd.dtype == RAD_I6R) &&
""",
                 r"""    fd.kv_layout = ctx->kv_layout;
    if ((fd.dtype == RAD_I4R || fd.dtype == RAD_I6R) &&
"""),
        _replace("qwen35-fp8-cpp-4",
                 r"""    g.kv_dtype = rad_dtype_name(fd.dtype);
""",
                 r"""    const RadKVLayoutDesc* packed = rad_kvq_desc(fd.kv_layout);
    g.kv_dtype = packed ? packed->name : rad_dtype_name(fd.dtype);
"""),
        _replace("qwen35-fp8-cpp-5",
                 r"""    /* The delta-net state cache is declared at RadBuildCtx::state_dtype. */
""",
                 r"""    const auto hd = meta->head_dim ? meta->head_dim :
                     (meta->n_head ? meta->n_embd / meta->n_head : 0);
    const auto kv_heads = meta->n_head_kv ? meta->n_head_kv : meta->n_head;
    out->kv_layout_ok = hd == 256 && kv_heads > 0 && meta->n_head % kv_heads == 0 &&
                        meta->n_head / kv_heads == 6
        ? (1u << RAD_KVQ_B16I8) : 0;
    /* The delta-net state cache is declared at RadBuildCtx::state_dtype. */
"""),
    )),
    FilePatch(path="arch/qwen4exp_fp8/qwen4exp_fp8.cpp", language="none", edits=(
        _replace("qwen4exp-fp8-cpp-1",
                 r"""static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
""",
                 r"""static bool b16_geometry(int64_t head_dim, int64_t n_head, int64_t n_head_kv) {
    if (head_dim != 256 || n_head_kv <= 0 || n_head % n_head_kv != 0) return false;
    const int64_t gqa = n_head / n_head_kv;
    return gqa == 6 || gqa == 8 || gqa == 12;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
"""),
        _replace("qwen4exp-fp8-cpp-2",
                 r"""
    /* Qwen4-Exp's norms are all `x_hat * (1 + w)` (`Qwen3NextRMSNorm.forward` is
""",
                 r"""    if (ctx->kv_layout != RAD_KVQ_NONE &&
        (ctx->kv_dtype != RAD_U8 || !b16_geometry(g.head_dim, g.n_head, g.n_head_kv) ||
         ctx->kv_layout != RAD_KVQ_B16I8)) {
        fprintf(stderr, "radiance: qwen4exp: the packed B16 cache requires H256, GQA6, GQA8 or GQA12, and page4\n");
        return RAD_E_UNSUPPORTED;
    }
    /* Qwen4-Exp's norms are all `x_hat * (1 + w)` (`Qwen3NextRMSNorm.forward` is
"""),
        _replace("qwen4exp-fp8-cpp-3",
                 r"""        if ((fd.dtype == RAD_I4R || fd.dtype == RAD_I6R) && g.head_dim != 256) {
""",
                 r"""        fd.kv_layout = ctx->kv_layout;
        if ((fd.dtype == RAD_I4R || fd.dtype == RAD_I6R) && g.head_dim != 256) {
"""),
        _replace("qwen4exp-fp8-cpp-4",
                 r"""        g.kv_dtype = rad_dtype_name(fd.dtype);
""",
                 r"""        const RadKVLayoutDesc* packed = rad_kvq_desc(fd.kv_layout);
        g.kv_dtype = packed ? packed->name : rad_dtype_name(fd.dtype);
"""),
        _replace("qwen4exp-fp8-cpp-5",
                 r"""    /* The gated attention block declares the streamed store and the resolve
""",
                 r"""    const int64_t hd = meta->head_dim ? meta->head_dim :
                       (meta->n_head > 0 ? meta->n_embd / meta->n_head : 0);
    const int64_t kv_heads = meta->n_head_kv ? meta->n_head_kv : meta->n_head;
    /* Probe sees the model geometry; declare checks the resulting rank geometry. */
    out->kv_layout_ok = b16_geometry(hd, meta->n_head, kv_heads)
        ? (1u << RAD_KVQ_B16I8) : 0;
    /* The gated attention block declares the streamed store and the resolve
"""),
    )),
    FilePatch(path="core/build/rad_builder.cpp", language="none", edits=(
        _replace("b16-builder-helper",
                 r"""#include "kvstream/bringup.h"
""",
                 r"""#include "kvstream/bringup.h"
#include "mem/packed_kv.h"
"""),
        Edit(id="b16-declare-group",
             anchor=re.escape(r"""    g.decl = *d;"""),
             mode="replace",
             text=r"""    g.decl = *d;
    /* Only the trunk attention group inherits the deployment selection. Auxiliary groups,
     * including the sparse index and recurrent state, keep their own layouts. The declaring
     * plugin still owns the physical dtype and the matching store and reader. */
    if (n == "kv_attn" && prog_.ctx.kv_layout != RAD_KVQ_NONE) {
        if (d->kv_layout != RAD_KVQ_NONE && d->kv_layout != prog_.ctx.kv_layout)
            return err(RAD_E_INVAL, "kv group '%s': layout differs from deployment", name);
        g.decl.kv_layout = prog_.ctx.kv_layout;
    }
    if (g.decl.kv_layout != RAD_KVQ_NONE && !packed_kv_group_supported(g.decl))
        return err(RAD_E_UNSUPPORTED, "kv group '%s': packed B16 needs a RAD_U8 cache, full H256 or bf16_i8 H128",
                   name);""",
             guard=re.escape(r"""packed_kv_group_supported(g.decl)"""),
             max_span_lines=1,
             rationale='Carry the selected packed KV layout to the resident pool'),
        Edit(id="b16-layer-sizing",
             anchor=re.escape(r"""    const int64_t bs = kv_block_size(g);
    if (bs <= 0) return 0;"""),
             mode="replace",
             text=r"""    const int64_t bs = kv_block_size(g);
    if (bs <= 0) return 0;
    if (gi.decl.kv_layout != RAD_KVQ_NONE)
        return packed_kv_block_bytes(gi.decl, bs, 1);""",
             guard='packed_kv_block_bytes\\(gi\\.decl, bs, 1\\)',
             max_span_lines=2,
             rationale='Carry the selected packed KV layout to the resident pool'),
        Edit(id="b16-planner-sizing",
             anchor=re.escape(r"""                gi.bytes_per_block =
                    rad_dtype_bytes(d.dtype, gi.block_size * elem_n_head *
                                             rad_kv_group_row_elems(&d)) * n_bound;"""),
             mode="replace",
             text=r"""                if (d.kv_layout != RAD_KVQ_NONE) {
                    gi.bytes_per_block = packed_kv_block_bytes(d, gi.block_size, n_bound);
                    if (gi.bytes_per_block == 0)
                        err(RAD_E_UNSUPPORTED,
                            "kv group '%s': unsupported packed B16 page geometry (block %lld)",
                            gi.name.c_str(), (long long)gi.block_size);
                } else {
                    gi.bytes_per_block =
                        rad_dtype_bytes(d.dtype, gi.block_size * elem_n_head *
                                                 rad_kv_group_row_elems(&d)) * n_bound;
                }""",
             guard='packed_kv_block_bytes\\(d, gi\\.block_size, n_bound\\)',
             max_span_lines=3,
             rationale='Carry the selected packed KV layout to the resident pool'),
    )),
    FilePatch(path="core/config.cpp", language="none", edits=(
        _replace("config-cpp-1",
                 r"""#include "rad_core.h"
""",
                 r"""#include "rad_core.h"
#include "mem/packed_kv.h"
"""),
        _replace("config-cpp-2",
                 r"""        std::strcmp(v, "i4r") && std::strcmp(v, "fp8")) {
        RAD_ERR("--kv-cache-dtype takes bf16, i8, i6r, i4r or fp8, not '%s'", v);
""",
                 r"""        std::strcmp(v, "i4r") && std::strcmp(v, "fp8") &&
        configured_b16_kv_layout(v) == RAD_KVQ_NONE) {
        RAD_ERR("--kv-cache-dtype takes bf16, i8, i6r, i4r, fp8 or bf16_i8, not '%s'", v);
"""),
        _replace("config-cpp-3",
                 r"""                "latent and index keys, exact (the bf16 cache's bits)",
""",
                 r"""                "latent and index keys, exact (the bf16 cache's bits).\n"
                "bf16_i8: bf16 K, packed; packed caches require model support\n"
                "and stay resident",
"""),
    )),
    FilePatch(path="core/engine_bringup.cpp", language="none", edits=(
        Edit(id="b16-engine-helper",
             anchor=re.escape(r"""#include "mem/vram_budget.h"
"""),
             mode="replace",
             text=r"""#include "mem/vram_budget.h"
#include "mem/packed_kv.h"
""",
             guard=re.escape(r"""#include "mem/packed_kv.h"
"""),
             max_span_lines=2,
             rationale='Carry the selected packed KV layout to the resident pool'),
        _replace("b16-build-ctx",
                 r"""    bc.kv_dtype = cfg_.kv_cache_dtype == "i8" ? RAD_I8
                : cfg_.kv_cache_dtype == "i4r" ? RAD_I4R
                : cfg_.kv_cache_dtype == "i6r" ? RAD_I6R
                : cfg_.kv_cache_dtype == "fp8" ? RAD_F8E4M3 : RAD_BF16;""",
                 r"""    set_build_kv_format(cfg_.kv_cache_dtype.c_str(), &bc);"""),
        Edit(id="b16-model-admission",
             anchor=re.escape(r"""    (void)rad_tools_probe(plugins_, meta_, &arch_probe_, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
    if (cfg_.kv_resident > 0 && arch_probe_.kv_stream_ok == 0) {"""),
             mode="replace",
             text=r"""    const int probe = rad_tools_probe(plugins_, meta_, &arch_probe_, cfg_.image_gen_max_pixels,
                                      cfg_.image_gen_max_refs);
    const RadKVLayout layout = configured_b16_kv_layout(cfg_.kv_cache_dtype.c_str());
    if (layout != RAD_KVQ_NONE) {
        if (probe < 0 || !packed_kv_model_supported(layout, arch_probe_)) {
            RAD_ERR("--kv-cache-dtype %s: the '%s' plugin does not serve this packed cache "
                    "for this model", cfg_.kv_cache_dtype.c_str(), plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.kv_resident > 0) {
            RAD_WARN("--kv-resident ignored with --kv-cache-dtype %s: packed KV stays resident",
                     cfg_.kv_cache_dtype.c_str());
            cfg_.kv_resident = 0;
            decide("--kv-resident", "0", "the packed KV layout has no streamed writer");
        }
    }
    if (cfg_.kv_resident > 0 && arch_probe_.kv_stream_ok == 0) {""",
             guard='packed_kv_model_supported\\(layout, arch_probe_\\)',
             max_span_lines=2,
             rationale='Carry the selected packed KV layout to the resident pool'),
    )),
    FilePatch(path="core/kvstream/bringup.cpp", language="none", edits=(
        _replace("b16-stream-refusal",
                 r"""    const KVStreamOps ops = kvstream_ops(prog, &gi);""",
                 r"""    if (gi.decl.kv_layout != RAD_KVQ_NONE) {
        RAD_WARN("--kv-resident ignored: group '%s' has no packed KV stream writer and stays resident",
                 gi.name.c_str());
        *out = KVStreamSetup{};
        return RAD_OK;
    }
    const KVStreamOps ops = kvstream_ops(prog, &gi);"""),
    )),
    FilePatch(path="core/mem/kv.cpp", language="none", edits=(
        _replace("b16-kv-manager-helper",
                 r"""#include "mem/kv.h"
""",
                 r"""#include "mem/kv.h"
#include "mem/packed_kv.h"
"""),
        Edit(id="b16-preallocation-geometry",
             anchor=re.escape(r"""        const int64_t elt = rad_dtype_bytes(g.decl.dtype, 1);"""),
             mode="replace",
             text=r"""        if (g.decl.kv_layout != RAD_KVQ_NONE && !packed_kv_group_supported(g.decl)) {
            RAD_ERR("KV group '%s': packed B16 needs a RAD_U8 cache, full H256 or bf16_i8 H128", p.name.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const int64_t elt = rad_dtype_bytes(g.decl.dtype, 1);""",
             guard=re.escape(r"""packed_kv_group_supported(g.decl)"""),
             max_span_lines=1,
             rationale='Carry the selected packed KV layout to the resident pool'),
        Edit(id="b16-allocation-fallback",
             anchor=re.escape(r"""            p.bytes_per_block = g.bytes_per_block > 0
                ? g.bytes_per_block
                : p.block_size * g.decl.n_head_kv * rad_kv_group_row_elems(&g.decl) *
                  elt * p.n_layers;"""),
             mode="replace",
             text=r"""            if (g.decl.kv_layout != RAD_KVQ_NONE) {
                p.bytes_per_block = packed_kv_block_bytes(g.decl, p.block_size, p.n_layers);
                if (g.bytes_per_block > 0 && g.bytes_per_block != p.bytes_per_block) {
                    RAD_ERR("KV group '%s': packed B16 page bytes disagree with its declaration",
                            p.name.c_str());
                    return RAD_E_INVAL;
                }
            } else {
                p.bytes_per_block = g.bytes_per_block > 0
                    ? g.bytes_per_block
                    : p.block_size * g.decl.n_head_kv * rad_kv_group_row_elems(&g.decl) *
                      elt * p.n_layers;
            }""",
             guard='packed_kv_block_bytes\\(g\\.decl, p\\.block_size, p\\.n_layers\\)',
             max_span_lines=4,
             rationale='Carry the selected packed KV layout to the resident pool'),
    )),
    FilePatch(path="core/runtime/kvbind.cpp", language="none", edits=(
        _replace("b16-bind-row",
                 r"""            b.shape[3] = rad_kv_group_row_elems(&d);""",
                 r"""            b.shape[3] = bc_kv_group_row_elems(d.kv_layout, d.dtype, d.head_dim);"""),
    )),
    FilePatch(path="kernelcommon/rad_gpu_shapes.h", language="none", edits=(
        Edit(id="b16-shapes-token-row",
             anchor=re.escape(r"""/* kv_store, both rows:"""),
             mode="insert_before",
             text=r"""/* Keep the logical head width and physical packed operand extent distinct. */
static RadOpdDesc r4d_kv_storage_operand(const RadParam* p, int n_p, uint32_t native_dtype,
                                         int64_t blocks, int64_t heads, int64_t page, int64_t hd,
                                         int64_t native_row) {
#if !RAD_SHAPES_IS_R4D
    (void)p; (void)n_p;
    return opd(native_dtype, blocks, heads, page, native_row);
#else
    const RadKVLayout layout = rad_kvq_from_name(r4d_pgets(p, n_p, "kv_dtype"));
    if (layout == RAD_KVQ_NONE)
        return opd(native_dtype, blocks, heads, page, native_row);
    return opd(RAD_U8, blocks, heads, page, bc_kv_group_row_elems(layout, RAD_U8, hd));
#endif
}

""",
             guard=re.escape(r"""static RadOpdDesc r4d_kv_storage_operand("""),
             max_span_lines=1,
             rationale='Add the resident packed KV path at the matching native attachment'),
        _replace("b16-shapes-stores-row",
                 r"""opd(KV, nb, kvh, bs, row),""",
                 r"""r4d_kv_storage_operand(p, n_p, KV, nb, kvh, bs, hd, row),"""),
        Edit(id="b16-shapes-stores-cache-row",
             anchor=re.escape(r"""opd(KV, nb, kvh, bs, kv_cache_row(KV, hd)),"""),
             mode="replace_all",
             text=r"""r4d_kv_storage_operand(p, n_p, KV, nb, kvh, bs, hd, kv_cache_row(KV, hd)),""",
             guard=re.escape(r"""r4d_kv_storage_operand(p, n_p, KV, nb, kvh, bs, hd, kv_cache_row(KV, hd)),"""),
             expect_matches=2,
             max_span_lines=1,
             rationale='Attach the packed KV contract to the reviewed ABI44 composition'),
        _replace("b16-shapes-attention",
                 r"""opd(KV, nblk, kvh, bs, kv_cache_row(KV, hd))""",
                 r"""r4d_kv_storage_operand(p, n_p, KV, nblk, kvh, bs, hd, kv_cache_row(KV, hd))"""),
    )),
    FilePatch(path="libr4d/r4d.h", language="none", edits=(
        Edit(id="b16-drafter-native-declaration",
             anchor=re.escape(r"""int  r4d_attn_decode_h128_gqa4_i8kv"""),
             mode="insert_before",
             text=r"""int  r4d_attn_decode_h128_gqa4_fp8kv (const R4DArgs* a, hipStream_t stream);
""",
             guard=re.escape(r"""int  r4d_attn_decode_h128_gqa4_fp8kv"""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
    )),
    FilePatch(path="libr4d/r4d_attn_paged_gqa8.hip", language="none", edits=(
        _replace("r4d-attn-paged-gqa8-hip-1",
                 r"""template <int HEAD_DIM, int OPT, int KVP>
""",
                 r"""template <int HEAD_DIM, int OPT, int KVP, RadKVLayout Layout = RAD_KVQ_NONE>
"""),
        _replace("r4d-attn-paged-gqa8-hip-2",
                 r"""                                                        G8_BLOCK_SIZE, KVP, OPT | O_PSPLIT>),
""",
                 r"""                                                        G8_BLOCK_SIZE, KVP, OPT | O_PSPLIT, 0, Layout>),
"""),
        _replace("r4d-attn-paged-gqa8-hip-3",
                 r"""                                                G8_BLOCK_SIZE, KVP, OPT>),
""",
                 r"""                                                G8_BLOCK_SIZE, KVP, OPT, 0, Layout>),
"""),
        _replace("r4d-attn-paged-gqa8-hip-4",
                 r"""template <int HEAD_DIM, int KVP, int XOPT = 0>
""",
                 r"""template <int HEAD_DIM, int KVP, int XOPT = 0, RadKVLayout Layout = RAD_KVQ_NONE>
"""),
        _replace("r4d-attn-paged-gqa8-hip-5",
                 r"""                                   G8_D_OPT | OPT_ | XOPT>),                                   \
""",
                 r"""                                   G8_D_OPT | OPT_ | XOPT, 0, Layout>),                                   \
"""),
        _replace("r4d-attn-paged-gqa8-hip-6",
                 r"""#define G8_I8_ENTRIES(TAG, ROWB, XOPT)                                                        \
""",
                 r"""/* The byte caches share the split/merge shims; the packed one is checked for its tensor type. */
static bool g8_b16_cache(const RadArgs* a) {
    const RadTensor* kv = r4d_opt(a, AP_KV);
    return kv && kv->dtype == RAD_U8;
}
#define G8_BYTE_ENTRIES(TAG, ROWB, XOPT, LAYOUT)                                                        \
"""),
        _replace("r4d-attn-paged-gqa8-hip-7",
                 r"""extern "C" int GQ_SYM(r4d_rad_attn_prefill_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) { \
""",
                 r"""extern "C" int GQ_SYM(r4d_rad_attn_prefill_h256_gqa, _##TAG)(const RadArgs* a, RadStream s) { \
    if ((XOPT) == 0 && !g8_b16_cache(a)) return R4D_NO(RAD_E_DTYPE);                           \
"""),
        _replace("r4d-attn-paged-gqa8-hip-8",
                 r"""    return g8_prefill_launch<256, G8_P_OPT_256 | (XOPT), 0>(&r, (hipStream_t)s);               \
""",
                 r"""    return g8_prefill_launch<256, G8_P_OPT_256 | (XOPT), 0, LAYOUT>(&r, (hipStream_t)s);               \
"""),
        _replace("r4d-attn-paged-gqa8-hip-9",
                 r"""                                                            RadStream stream) {                \
""",
                 r"""                                                            RadStream stream) {                \
    if ((XOPT) == 0 && !g8_b16_cache(a)) return R4D_NO(RAD_E_DTYPE);                           \
"""),
        _replace("r4d-attn-paged-gqa8-hip-10",
                 r"""    return g8_decode_launch<256, 0, (XOPT)>(&r, stream);                                       \
""",
                 r"""    return g8_decode_launch<256, 0, (XOPT), LAYOUT>(&r, stream);                                       \
"""),
        _replace("r4d-attn-paged-gqa8-hip-11",
                 r"""                                                               RadStream stream) {             \
""",
                 r"""                                                               RadStream stream) {             \
    if ((XOPT) == 0 && !g8_b16_cache(a)) return R4D_NO(RAD_E_DTYPE);                           \
"""),
        _replace("r4d-attn-paged-gqa8-hip-12",
                 r"""    return g8_decode_launch<256, 0, (XOPT)>(&r, stream, &gq);                                  \
}                                                                                              \
""",
                 r"""    return g8_decode_launch<256, 0, (XOPT), LAYOUT>(&r, stream, &gq);                                  \
}                                                                                              \
"""),
        _replace("r4d-attn-paged-gqa8-hip-13",
                 r"""    }                                                                                          \
""",
                 r"""    }                                                                                          \
    if ((XOPT) == 0 && !g8_b16_cache(a)) return R4D_NO(RAD_E_DTYPE);                           \
"""),
        _replace("r4d-attn-paged-gqa8-hip-14",
                 r"""    return g8_decode_launch<256, 0, (XOPT)>(&r, stream, &gq);                                  \
}
""",
                 r"""    return g8_decode_launch<256, 0, (XOPT), LAYOUT>(&r, stream, &gq);                                  \
}
"""),
        _replace("r4d-attn-paged-gqa8-hip-15",
                 r"""G8_I8_ENTRIES(i8, 516, O_KVI8)
""",
                 r"""G8_BYTE_ENTRIES(i8, 516, O_KVI8, RAD_KVQ_NONE)
"""),
        _replace("r4d-attn-paged-gqa8-hip-16",
                 r"""G8_I8_ENTRIES(i4r, 260, O_KVI4R)
G8_I8_ENTRIES(i6r, 388, O_KVI6R)
""",
                 r"""G8_BYTE_ENTRIES(i4r, 260, O_KVI4R, RAD_KVQ_NONE)
G8_BYTE_ENTRIES(i6r, 388, O_KVI6R, RAD_KVQ_NONE)
"""),
        _replace("r4d-attn-paged-gqa8-hip-17",
                 r"""#undef G8_I8_ENTRIES
#endif
""",
                 r"""#if G8_BLOCK_SIZE == 4 && (R4D_ATTN_GQA == 6 || R4D_ATTN_GQA == 8 || R4D_ATTN_GQA == 12)
G8_BYTE_ENTRIES(b16i8, (16 * R4dKvBytes<RAD_KVQ_B16I8>::row16), 0, RAD_KVQ_B16I8)
#endif
#undef G8_BYTE_ENTRIES
#endif
"""),
    )),
    FilePatch(path="libr4d/r4d_attn_paged_h128_gqa4.hip", language="none", edits=(
        Edit(id="b16-drafter-native-window",
             anchor=re.escape(r"""// The int8 cache (int8 K and V"""),
             mode="insert_before",
             text=r"""extern "C" int r4d_attn_decode_h128_gqa4_fp8kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 0>(a, s);
}
""",
             guard=re.escape(r"""int r4d_attn_decode_h128_gqa4_fp8kv("""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
    )),
    FilePatch(path="libr4d/r4d_attn_paged_h256_gqa6.hip", language="none", edits=(
        _replace("r4d-attn-paged-h256-gqa6-hip-1",
                 r"""template <int KVP, int XOPT = 0>
static int prefill_launch(const R4DArgs* a, hipStream_t s) {
""",
                 r"""template <int KVP, int XOPT = 0, RadKVLayout Layout = RAD_KVQ_NONE>
static int prefill_launch(const R4DArgs* a, hipStream_t s) {
"""),
        _replace("r4d-attn-paged-h256-gqa6-hip-2",
                 r"""                                                        KVP, P_OPT | XOPT | O_PSPLIT>),
""",
                 r"""                                                        KVP, P_OPT | XOPT | O_PSPLIT, 0, Layout>),
"""),
        _replace("r4d-attn-paged-h256-gqa6-hip-3",
                 r"""                                                KVP, P_OPT | XOPT>),
""",
                 r"""                                                KVP, P_OPT | XOPT, 0, Layout>),
"""),
        _replace("r4d-attn-paged-h256-gqa6-hip-4",
                 r"""template <int KVP, int XOPT = 0>
static int decode_launch(const R4DArgs* a, hipStream_t s) {
""",
                 r"""template <int KVP, int XOPT = 0, RadKVLayout Layout = RAD_KVQ_NONE>
static int decode_launch(const R4DArgs* a, hipStream_t s) {
"""),
        _replace("r4d-attn-paged-h256-gqa6-hip-5",
                 r"""    hipLaunchKernelGGL((K_<NW, D_TILE, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, KVP, D_OPT | XOPT>),   \
""",
                 r"""    hipLaunchKernelGGL((K_<NW, D_TILE, A_HEAD_DIM, A_GQA, A_BLOCK_SIZE, KVP, D_OPT | XOPT, 0, Layout>),   \
"""),
        _replace("r4d-attn-paged-h256-gqa6-hip-6",
                 r"""/* The i8 cache: a token's row is 2 * 256 + 4 = 516 bytes (int8 K and V, an f16 scale each). */
""",
                 r"""/* Resident B16, Qwen35's H256/GQA6/page16 dense attention. */
template<RadKVLayout Layout>
static int b16_page16_launch(const RadArgs* a, RadStream s, bool prefill) {
    if (check_dims_once() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* cache = r4d_opt(a, AP_KV);
    if (!cache || cache->dtype != RAD_U8) return R4D_NO(RAD_E_DTYPE);
    constexpr int row = 16 * R4dKvBytes<Layout>::row16;
    R4DArgs r;
    const int rc = prefill ? fill_paged_row(a, &r, A_HEAD_DIM, row)
                           : decode_common(a, &r, A_HEAD_DIM, 0, row);
    if (rc != RAD_OK) return rc;
    if (prefill) {
        r.splits = prefill_splits(a, &r);
        return prefill_launch<0, 0, Layout>(&r, (hipStream_t)s);
    }
    return decode_launch<0, 0, Layout>(&r, (hipStream_t)s);
}

#define BC_B16_PAGE16(name, layout) \
extern "C" int r4d_rad_attn_prefill_h256_gqa6_page16_##name(const RadArgs* a, RadStream s) { \
    return b16_page16_launch<layout>(a, s, true); \
} \
extern "C" int64_t r4d_rad_attn_prefill_h256_gqa6_page16_##name##_scratch(const RadArgs* a) { \
    return prefill_scratch(a, 16 * R4dKvBytes<layout>::row16); \
} \
extern "C" int r4d_rad_attn_decode_h256_gqa6_page16_##name(const RadArgs* a, RadStream s) { \
    return b16_page16_launch<layout>(a, s, false); \
} \
extern "C" int64_t r4d_rad_attn_decode_h256_gqa6_page16_##name##_scratch(const RadArgs* a) { \
    return decode_scratch(a, A_HEAD_DIM, 0, 16 * R4dKvBytes<layout>::row16); \
}
BC_B16_PAGE16(b16i8, RAD_KVQ_B16I8)
#undef BC_B16_PAGE16

/* The i8 cache: a token's row is 2 * 256 + 4 = 516 bytes (int8 K and V, an f16 scale each). */
"""),
        _replace("r4d-attn-paged-h256-gqa6-hip-7",
                 r"""DEF_DEC(r4d_rad_attn_decode_h128_i8, r4d_attn_decode_h128_gqa4_i8kv, false, 128, 1, 260)
""",
                 r"""DEF_DEC(r4d_rad_attn_decode_h128_i8, r4d_attn_decode_h128_gqa4_i8kv, false, 128, 1, 260)

/* Qwen35 DFlash2: the H128/GQA4 native cache stays E4M3 over a packed trunk. */
extern "C" int r4d_rad_attn_decode_h128_gqa4_fp8(const RadArgs* a, RadStream s) {
    const RadTensor* cache = r4d_opt(a, AP_KV);
    if (!cache || cache->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    R4DArgs r;
    const int rc = decode_common(a, &r, 128, 1);
    if (rc != RAD_OK) return rc;
    return r4d_attn_decode_h128_gqa4_fp8kv(&r, (hipStream_t)s);
}

"""),
    )),
    FilePatch(path="libr4d/r4d_model_bf16.hip", language="none", edits=(
        _replace("b16-store-header",
                 r"""#include "r4d_common.h"
""",
                 r"""#include "r4d_b16_kv.h"
"""),
        Edit(id="b16-store-kernel",
             anchor=re.escape(r"""// The store of a streamed KV group"""),
             mode="insert_before",
             text=r"""// Resident B16 stores: BF16 K bytes followed by V codes and optional group scales.
template<RadKVLayout Layout, uint32_t HD = 256>
__global__ __launch_bounds__(kThreads) void kv_store_b16_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t heads, uint32_t page, uint32_t blocks, uint32_t k_ld, uint32_t v_ld) {
    using Format = R4dKvBytes<Layout>;
    constexpr uint32_t hd = HD, row = hd / 16 * Format::row16;
    constexpr uint32_t value = hd / 16 * Format::value16;
    constexpr uint32_t scale = hd / 16 * Format::value_scale16;
    const uint32_t t = blockIdx.x;
    const int32_t sl = slot[t];
    if (sl < 0 || (uint32_t)sl / page >= blocks) return;
    const uint32_t blk = (uint32_t)sl / page, off = (uint32_t)sl % page;
    for (uint32_t j = threadIdx.x * 4u; j < heads * hd; j += kThreads * 4u) {
        const uint32_t h = j / hd, d = j % hd;
        uint8_t* dst = kv + (((size_t)blk * heads + h) * page + off) * row;
        const uint16_t* key = k + (size_t)t * k_ld + j;
        *(uint2*)(dst + 2 * d) = make_uint2((uint32_t)key[0] | ((uint32_t)key[1] << 16),
                                            (uint32_t)key[2] | ((uint32_t)key[3] << 16));
        const uint16_t* src = v + (size_t)t * v_ld + j;
        const float a = bf16_to_f32(src[0]), b = bf16_to_f32(src[1]);
        const float c = bf16_to_f32(src[2]), d4 = bf16_to_f32(src[3]);
        uint32_t codes;
        if constexpr (Layout == RAD_KVQ_B16I8) {
            constexpr uint32_t group = Format::group;
            float amax = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d4)));
            for (int mask = group / 8; mask >= 1; mask >>= 1)
                amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
            const uint32_t sb = r4d_b16_scale_bits(amax);
            const float sc = (float)__builtin_bit_cast(_Float16, (uint16_t)sb);
            codes = r4d_b16_i8_code(a, sc) | (r4d_b16_i8_code(b, sc) << 8) |
                    (r4d_b16_i8_code(c, sc) << 16) | (r4d_b16_i8_code(d4, sc) << 24);
            if (d % group == 0) *(uint16_t*)(dst + scale + 2 * (d / group)) = (uint16_t)sb;
        }
        *(uint32_t*)(dst + value + d) = codes;
    }
}

""",
             guard=re.escape(r"""void kv_store_b16_kernel("""),
             max_span_lines=1,
             rationale='Add the resident packed KV path at the matching native attachment'),
        Edit(id="b16-store-launch",
             anchor=re.escape(r"""/* The E4M3 store. `k_scale` and `v_scale`"""),
             mode="insert_before",
             text=r"""template<RadKVLayout Layout>
static int kv_store_b16(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, R4dKvBytes<Layout>::row16);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_U8) return R4D_NO(RAD_E_DTYPE);
    const bool h128 = g.head_dim == 128 && Layout == RAD_KVQ_B16I8;   // the packed 16/8 row also at head_dim 128 (GLM09)
    if ((g.head_dim != 256 && !h128) || (g.block_size != 4 && g.block_size != 16))
        return R4D_NO(RAD_E_SHAPE);
    if (h128)
        return R4D_EMIT(stream, (kv_store_b16_kernel<Layout, 128>), dim3((uint32_t)g.T), dim3(kThreads), 0,
                        (const uint16_t*)r4d_p(g.k), (const uint16_t*)r4d_p(g.v),
                        (const int32_t*)r4d_p(g.sm), (uint8_t*)r4d_wp(g.kv),
                        (uint32_t)g.kv_heads, (uint32_t)g.block_size, (uint32_t)g.n_blocks,
                        (uint32_t)g.k_ld, (uint32_t)g.v_ld);
    return R4D_EMIT(stream, (kv_store_b16_kernel<Layout, 256>), dim3((uint32_t)g.T), dim3(kThreads), 0,
                    (const uint16_t*)r4d_p(g.k), (const uint16_t*)r4d_p(g.v),
                    (const int32_t*)r4d_p(g.sm), (uint8_t*)r4d_wp(g.kv),
                    (uint32_t)g.kv_heads, (uint32_t)g.block_size, (uint32_t)g.n_blocks,
                    (uint32_t)g.k_ld, (uint32_t)g.v_ld);
}
extern "C" int r4d_rad_kv_store_b16i8(const RadArgs* a, RadStream stream) {
    return kv_store_b16<RAD_KVQ_B16I8>(a, stream);
}

""",
             guard=re.escape(r"""static int kv_store_b16("""),
             max_span_lines=1,
             rationale='Add the resident packed KV path at the matching native attachment'),
    )),
    FilePatch(path="libr4d/r4d_plugin.h", language="none", edits=(
        _replace("r4d-plugin-h-1",
                 r"""int     r4d_rad_attn_prefill_h256_gqa12_i8(const RadArgs*, RadStream);
""",
                 r"""int     r4d_rad_attn_prefill_h256_gqa6_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_prefill_h256_gqa6_b16i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa6_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa6_b16i8_scratch(const RadArgs*);
int     r4d_rad_attn_prefill_h256_gqa6_page16_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_prefill_h256_gqa6_page16_b16i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa6_page16_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa6_page16_b16i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_gq_h256_gqa6_b16i8(const RadArgs*, RadStream);
int     r4d_rad_attn_decode_ghq_h256_gqa6_b16i8(const RadArgs*, RadStream);
int     r4d_rad_attn_decode_h128_gqa4_fp8(const RadArgs*, RadStream);
int     r4d_rad_attn_prefill_h256_gqa8_bs4_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_prefill_h256_gqa8_bs4_b16i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa8_bs4_b16i8(const RadArgs*, RadStream);
int     r4d_rad_attn_decode_ghq_h256_gqa8_bs4_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa8_bs4_b16i8_scratch(const RadArgs*);

int     r4d_rad_attn_prefill_h256_gqa12_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_prefill_h256_gqa12_b16i8_scratch(const RadArgs*);
int     r4d_rad_attn_decode_h256_gqa12_b16i8(const RadArgs*, RadStream);
int     r4d_rad_attn_decode_gq_h256_gqa12_b16i8(const RadArgs*, RadStream);
int     r4d_rad_attn_decode_ghq_h256_gqa12_b16i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_decode_h256_gqa12_b16i8_scratch(const RadArgs*);
int     r4d_rad_kv_store_b16i8(const RadArgs*, RadStream);
int     r4d_rad_attn_prefill_h256_gqa12_i8(const RadArgs*, RadStream);
"""),
    )),
    FilePatch(path="libr4d/r4d_qk_norm_rope_gate.hip", language="none", edits=(
        _replace("b16-fold-header",
                 r"""#include "r4d_common.h"
""",
                 r"""#include "r4d_b16_kv.h"
"""),
        _replace("b16-fold-kv-none",
                 r"""enum { QK_KV_I4R = 9, """,
                 r"""enum { QK_KV_NONE = 0, QK_KV_I4R = 9, """),
        _replace("b16-fold-kv-type",
                 r"""template <int HD, int KV>
__device__ __forceinline__ void r4d_qk_norm_rope_gate_body""",
                 r"""template <int HD, int KV, RadKVLayout Layout = RAD_KVQ_NONE>
__device__ __forceinline__ void r4d_qk_norm_rope_gate_body"""),
        Edit(id="b16-fold-store",
             anchor=re.escape(r"""  }
}

// The kernel around the body: CH"""),
             mode="insert_before",
             text=r"""  } else if constexpr (r4d_b16_layout(Layout)) {
    if (isk && t < HD) {
      using Format = R4dKvBytes<Layout>;
      constexpr size_t row = HD / 16 * Format::row16;
      constexpr size_t value = HD / 16 * Format::value16;
      const int32_t sl = kvs.slot[tok];
      const uint32_t page = (uint32_t)kvs.block_size;
      if (sl >= 0 && (uint32_t)sl / page < (uint32_t)kvs.n_blocks) {
        const uint32_t blk = (uint32_t)sl / page, off = (uint32_t)sl % page;
        auto* dst = (uint8_t*)kvs.cache + (((size_t)blk * nkv + lh) * page + off) * row;
        ((__hip_bfloat16*)dst)[t] = __float2bfloat16(res);
        const float v = __bfloat162float(kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t]);
        if constexpr (Layout == RAD_KVQ_B16I8) {
          constexpr int group = Format::group;
          constexpr size_t scale = HD / 16 * Format::value_scale16;
          float amax = fabsf(v);
          for (int mask = group / 2; mask >= 1; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
          const uint32_t sb = r4d_b16_scale_bits(amax);
          dst[value + t] = (uint8_t)r4d_b16_i8_code(v, (float)__builtin_bit_cast(_Float16, (uint16_t)sb));
          if (t % group == 0) *(uint16_t*)(dst + scale + (t / group) * 2) = (uint16_t)sb;
        }
      }
    }
""",
             guard=re.escape(r"""else if constexpr (r4d_b16_layout(Layout))"""),
             max_span_lines=4,
             rationale='Add the resident packed KV path at the matching native attachment'),
        _replace("b16-fold-kernel-type",
                 r"""template <int HD, int KV, class CH>""",
                 r"""template <int HD, int KV, class CH, RadKVLayout Layout = RAD_KVQ_NONE>"""),
        _replace("b16-fold-body-call",
                 r"""r4d_qk_norm_rope_gate_body<HD, KV>""",
                 r"""r4d_qk_norm_rope_gate_body<HD, KV, Layout>"""),
        _replace("b16-fold-host-type",
                 r"""template <int KVF>
""",
                 r"""template <int KVF, RadKVLayout Layout = RAD_KVQ_NONE>
"""),
        _replace("b16-fold-emit-type",
                 r"""r4d_qk_norm_rope_gate_kernel<H, KVF, CH_>""",
                 r"""r4d_qk_norm_rope_gate_kernel<H, KVF, CH_, Layout>"""),
        Edit(id="b16-fold-dtype",
             anchor=re.escape(r"""  const char* kvd = r4d_gets(args, "kv_dtype");
  const uint32_t want = kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != want ||
      (kv->dtype != RAD_I4R && kv->dtype != RAD_I6R))
    return R4D_NO(RAD_E_DTYPE);
"""),
             mode="replace",
             text=r"""  const char* kvd = r4d_gets(args, "kv_dtype");
  const RadKVLayout layout = rad_kvq_from_name(kvd);
  const bool b16 = r4d_b16_layout(layout);
  if (b16 && streamed) return R4D_NO(RAD_E_UNSUPPORTED);
  const uint32_t want = b16 ? (uint32_t)RAD_U8 : kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != want ||
      (!b16 && kv->dtype != RAD_I4R && kv->dtype != RAD_I6R))
    return R4D_NO(RAD_E_DTYPE);
""",
             guard=re.escape(r"""const RadKVLayout layout = rad_kvq_from_name(kvd);"""),
             max_span_lines=6,
             rationale='Attach the packed KV contract to the reviewed ABI44 composition'),
        Edit(id="b16-fold-shape",
             anchor=re.escape(r"""  const long long rowe = i4r ? hd + 4 : hd * 3 / 2 + 4;
"""),
             mode="replace",
             text=r"""  if (b16 && (hd != 256 || (bs != 4 && bs != 16))) return R4D_NO(RAD_E_SHAPE);
  const long long rowe = bc_kv_group_row_elems(layout, kv->dtype, hd);
""",
             guard=re.escape(r"""bc_kv_group_row_elems(layout, kv->dtype, hd)"""),
             max_span_lines=2,
             rationale='Attach the packed KV contract to the reviewed ABI44 composition'),
        Edit(id="b16-fold-launch",
             anchor=re.escape(r"""  if (!streamed)
    return i4r ? qk_body<QK_KV_I4R>"""),
             mode="insert_before",
             text=r"""  if (layout == RAD_KVQ_B16I8) return qk_body<QK_KV_NONE, RAD_KVQ_B16I8>(args, stream, kvs);
""",
             guard=re.escape(r"""qk_body<QK_KV_NONE, RAD_KVQ_B16I8>"""),
             max_span_lines=2,
             rationale='Add the resident packed KV path at the matching native attachment'),
    )),
    FilePatch(path="libr4d/r4d_rows.cpp", language="none", edits=(
        Edit(id="bc-kv-row-registry-hook",
             anchor=re.escape(r"""static const RadKernelInfo kKernels[] = {"""),
             mode="replace",
             text=r"""/* BigCherry KV row registry: sole upstream attachment. */
#define BC_KV_DECLS
#include "bc_kv_rows.h"
#undef BC_KV_DECLS
extern "C" const RadKernelInfo* rad_kernel_at(int);
extern "C" int bc_base_rad_kernel_chain(int);
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (k && k->name) {
        static const char* const kBcChained[] = {
#define BC_KV_CHAIN
#include "bc_kv_rows.h"
#undef BC_KV_CHAIN
        };
        for (const char* name : kBcChained)
            if (std::strcmp(name, k->name) == 0) return 2;
    }
    return bc_base_rad_kernel_chain(i);
}
#define rad_kernel_chain bc_base_rad_kernel_chain
static const RadKernelInfo kKernels[] = {
#define BC_KV_ROWS
#include "bc_kv_rows.h"
#undef BC_KV_ROWS
""",
             guard=re.escape(r"""/* BigCherry KV row registry: sole upstream attachment. */"""),
             max_span_lines=1,
             rationale='packed bf16_i8 KV'),
    )),
    FilePatch(path="libr4d/r4d_shapes.cpp", language="none", edits=(
        Edit(id="b16-shapes-header",
             anchor=re.escape(r"""#include "r4d_plugin.h"
"""),
             mode="insert_before",
             text=r"""#include "rad_builder.h"
""",
             guard=re.escape('#include "rad_builder.h"'),
             max_span_lines=2,
             rationale='Add the resident packed KV path at the matching native attachment'),
    )),
    FilePatch(path="libref/ref_attn.cpp", language="none", edits=(
        Edit(id="b16-ref-header",
             anchor=re.escape(r"""#include "ref_common.h"
"""),
             mode="insert_before",
             text=r"""#include "rad_builder.h"
""",
             guard=re.escape('#include "rad_builder.h"'),
             max_span_lines=2,
             rationale='Add the resident packed KV path at the matching native attachment'),
        Edit(id="b16-ref-attention-refusal",
             anchor=re.escape(r"""    const int64_t q_len = cus ? 0 : rows / n_seq;
    if (numel(o) < rows * q_heads * head_dim) return RAD_E_SHAPE;
    if (kv->rank == 4 && kv->shape[2] != block_size) return RAD_E_SHAPE;
"""),
             mode="insert_before",
             text=r"""    if (rad_kvq_from_name(p_str(a, "kv_dtype", nullptr)) != RAD_KVQ_NONE)
        return RAD_E_UNSUPPORTED;   /* the host oracle reads native layouts */
""",
             guard=re.escape(r"""return RAD_E_UNSUPPORTED;   /* the host oracle reads native layouts */"""),
             max_span_lines=4,
             rationale='Add the resident packed KV path at the matching native attachment'),
        Edit(id="b16-ref-relative-attention-refusal",
             anchor=re.escape(r"""    const int64_t q_len = cus ? 0 : rows / n_seq;
    if (numel(o) < rows * q_heads * head_dim) return RAD_E_SHAPE;
    /* The bias operands:"""),
             mode="insert_before",
             text=r"""    if (rad_kvq_from_name(p_str(a, "kv_dtype", nullptr)) != RAD_KVQ_NONE)
        return RAD_E_UNSUPPORTED;   /* the relative host oracle reads native layouts */
""",
             guard=re.escape(r"""return RAD_E_UNSUPPORTED;   /* the relative host oracle reads native layouts */"""),
             max_span_lines=3,
             rationale='Add the resident packed KV path at the matching native attachment'),
        _replace("b16-ref-store-refusal",
                 r"""int ref_kv_store(const RadArgs* a, RadStream) {
""",
                 r"""int ref_kv_store(const RadArgs* a, RadStream) {
    if (rad_kvq_from_name(p_str(a, "kv_dtype", nullptr)) != RAD_KVQ_NONE)
        return RAD_E_UNSUPPORTED;   /* a packed row needs its matching writer */
"""),
    )),
    FilePatch(path="tests/CMakeLists.txt", language="none", edits=(
        _replace("b16-test-registry",
                 r"""  if(n IN_LIST RAD_TESTS_WITH_LEGACY)
""",
                 r"""  if(n STREQUAL "bc_b16_kv_runtime_test")
    add_dependencies(${n} radtest_base)
  endif()
  if(n IN_LIST RAD_TESTS_WITH_LEGACY)
"""),
    )),
    FilePatch(path="tests/arch_test.cpp", language="none", edits=(
        Edit(id="b16-gqa8-draft-test",
             anchor=re.escape("TEST(qwen4exp_finds_its_dflash2_drafter_and_leaves_a_malformed_one_out) {"),
             mode="insert_before",
             text=r"""TEST(qwen4exp_gqa8_packed_trunk_keeps_int8_draft_cache) {
    RadModelMeta meta = qwen4exp_meta();
    meta.n_head = 8 * meta.n_head_kv;
    MetaKV mk = with_dflash2(MetaKV(meta));
    RadArchProbe p{};
    REQUIRE_EQ(qwen4exp_fp8::probe(mk.meta(), &p), RAD_OK);
    CHECK_EQ(p.kv_layout_ok, 1u << RAD_KVQ_B16I8);
    RadBuildCtx ctx = qwen4exp_ctx(0, 1, 64, 4, p.draft_depth, 4096);
    ctx.kv_dtype = RAD_U8;
    ctx.kv_layout = RAD_KVQ_B16I8;
    RadBuilder b;
    b.kv_block = 4;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& m = qwen4exp_fp8::g_model[0];
    REQUIRE(m.have_df && m.kv_full && m.kv_draft);
    CHECK_EQ(b.kv_groups[m.kv_full - 1].d.kv_layout, RAD_KVQ_B16I8);
    CHECK_EQ(b.kv_groups[m.kv_draft - 1].d.kv_layout, RAD_KVQ_NONE);
    CHECK_EQ(b.kv_groups[m.kv_draft - 1].d.dtype, (uint32_t)RAD_I8);
}

""",
             guard=re.escape("TEST(qwen4exp_gqa8_packed_trunk_keeps_int8_draft_cache)"),
             max_span_lines=1,
             rationale="Exercise packed page-four attention with an independent draft cache"),
        _replace("arch-test-cpp-1",
                 r"""TEST(a_streamed_qwen4exp_group_stores_then_resolves_then_attends) {
""",
                 r"""TEST(qwen4exp_packed_b16_keeps_mtp_and_qsa_caches_distinct) {
    const RadModelMeta meta = qwen4exp_meta();
    RadArchProbe probe{};
    REQUIRE_EQ(qwen4exp_fp8::probe(&meta, &probe), RAD_OK);
    CHECK_EQ(probe.kv_layout_ok, 1u << RAD_KVQ_B16I8);
    CHECK_EQ(probe.kv_fp8_ok, 0);
    RadModelMeta smaller = meta;
    smaller.head_dim = 128;
    REQUIRE_EQ(qwen4exp_fp8::probe(&smaller, &probe), RAD_OK);
    CHECK_EQ(probe.kv_layout_ok, 0u);
    for (const auto layout : {RAD_KVQ_B16I8}) {
        const auto* row = rad_kvq_desc(layout);
        REQUIRE(row != nullptr);
        RadBuildCtx c = build_ctx(0, 1);
        c.max_tok = 64; c.max_seqs = 2; c.max_spec = 3; c.max_ctx = 4096;
        c.kv_dtype = RAD_U8;
        c.kv_layout = layout;
        c.kv_resident_blocks = 64;
        c.kv_stream_ok = 1;
        RadBuilder b;
        b.kv_block = 4;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        const auto& model = qwen4exp_fp8::g_model[0];
        REQUIRE(model.kv_full > 0);
        REQUIRE(model.kv_qsa_bkey > 0);
        CHECK(model.kv_qsa_bkey != model.kv_full);
        const auto& cache = b.kv_groups[model.kv_full - 1].d;
        CHECK_EQ(cache.kv_layout, (RadKVLayout)layout);
        CHECK_EQ(cache.dtype, (uint32_t)RAD_U8);
        CHECK_EQ(cache.head_dim, 256);
        CHECK_EQ(cache.n_head_kv, 2);
        CHECK_EQ(bc_kv_group_row_elems(cache.kv_layout, cache.dtype, cache.head_dim),
                 784);
        CHECK_EQ(b.kv_groups[model.kv_qsa_bkey - 1].d.kv_layout, (RadKVLayout)RAD_KVQ_NONE);
        CHECK_EQ(b.kv_groups[model.kv_qsa_bkey - 1].d.dtype, (uint32_t)RAD_BF16);
        CHECK(std::find(b.binds.begin(), b.binds.end(),
                        std::make_pair((int)meta.n_layers, model.kv_full)) != b.binds.end());
        CHECK_EQ(count_op(b, "kv_resolve"), 0);
        CHECK_EQ(count_op(b, "kv_store_streamed"), 0);
        CHECK_EQ(count_op(b, "qk_norm_rope_gate_kv_store_streamed"), 0);

        int reads = 0, writes = 0, fused_writes = 0;
        for (const auto& op : b.ops) {
            const bool read = op.op == "attn_paged";
            const bool write = op.op == "kv_store";
            const bool fused = op.op == "qk_norm_rope_gate_kv_store";
            if (!read && !write && !fused) continue;
            bool dtype = false, page = false;
            for (const auto& p : op.p) {
                if (p.key == "kv_dtype") { CHECK_EQ(p.sval, std::string(row->name)); dtype = true; }
                if (p.key == "block_size") { CHECK_EQ(p.ival, 4); page = true; }
                if (read && p.key == "gqa") CHECK_EQ(p.ival, 12);
            }
            CHECK(dtype && page);
            reads += read;
            writes += write;
            fused_writes += fused;
        }
        CHECK(reads >= 2);
        CHECK_EQ(writes, reads);
        CHECK_EQ(fused_writes, reads);

        c.world_size = 6;   /* post-shard GQA4 remains unsupported */
        RadBuilder unsupported;
        CHECK_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&unsupported, &meta, &c); }),
                 RAD_E_UNSUPPORTED);
        CHECK(unsupported.kv_groups.empty());
    }
}

TEST(qwen4exp_b16_tp4_selects_gqa6_page4) {
    const RadModelMeta meta = qwen4exp_meta();
    RadModelMeta gqa6 = meta;
    gqa6.n_head_kv = 2 * meta.n_head_kv;
    RadArchProbe probe{};
    REQUIRE_EQ(qwen4exp_fp8::probe(&gqa6, &probe), RAD_OK);
    CHECK_EQ(probe.kv_layout_ok, 1u << RAD_KVQ_B16I8);
    for (const auto layout : {RAD_KVQ_B16I8}) {
        RadBuildCtx ctx = build_ctx(0, 4);
        ctx.max_tok = 64; ctx.max_seqs = 2; ctx.max_spec = 3; ctx.max_ctx = 4096;
        ctx.kv_dtype = RAD_U8;
        ctx.kv_layout = layout;
        RadBuilder b;
        b.kv_block = 4;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
        const auto& model = qwen4exp_fp8::g_model[0];
        REQUIRE(model.kv_full > 0);
        CHECK_EQ(b.kv_groups[model.kv_full - 1].d.n_head_kv, 1);
        CHECK_EQ(b.kv_groups[model.kv_full - 1].d.kv_layout, (RadKVLayout)layout);
        int count = 0;
        for (const auto& op : b.ops)
            if (op.op == "attn_paged" && pstr(&op, "kv_dtype") == rad_kvq_desc(layout)->name) {
                CHECK_EQ(pint(&op, "gqa"), 6);
                CHECK_EQ(pint(&op, "block_size"), 4);
                ++count;
            }
        CHECK(count >= 2);
    }
}


TEST(a_streamed_qwen4exp_group_stores_then_resolves_then_attends) {
"""),
        _replace("arch-test-cpp-2",
                 r"""TEST(qwen35_i8_cache_is_an_int8_group_at_the_models_head_dim) {
""",
                 r"""TEST(qwen35_b16_trunk_keeps_the_dflash2_cache_native_e4m3) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    mk.set("draft.use_sliding_window", "1").set("draft.sliding_window", "2048");
    RadArchProbe probe{};
    REQUIRE_EQ(qwen35_fp8::probe(mk.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.kv_layout_ok, 1u << RAD_KVQ_B16I8);
    RadModelMeta unsupported = *mk.meta();
    unsupported.head_dim = 128;
    REQUIRE_EQ(qwen35_fp8::probe(&unsupported, &probe), RAD_OK);
    CHECK_EQ(probe.kv_layout_ok, 0u);
    for (const auto layout : {RAD_KVQ_B16I8}) {
        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        ctx.kv_dtype = RAD_U8;
        ctx.kv_layout = layout;
        RadBuilder b;
        b.kv_block = 16;
        REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        REQUIRE(b.kv_groups.size() >= 4);
        const auto& trunk = b.kv_groups.front();
        const auto& draft = b.kv_groups.back();
        CHECK_EQ(trunk.name, std::string("kv_attn"));
        CHECK_EQ(trunk.d.kv_layout, (RadKVLayout)layout);
        CHECK_EQ(trunk.d.dtype, (uint32_t)RAD_U8);
        CHECK_EQ(trunk.d.head_dim, 256);
        CHECK_EQ(draft.name, std::string("kv_draft"));
        CHECK_EQ(draft.d.dtype, (uint32_t)RAD_F8E4M3);
        CHECK_EQ(draft.d.kv_layout, (RadKVLayout)RAD_KVQ_NONE);
        CHECK_EQ(draft.d.head_dim, 128);
        CHECK_EQ(draft.d.window, 2048);
        int trunk_readers = 0, draft_readers = 0, draft_writers = 0;
        for (const auto& op : b.ops) {
            if (op.op == "attn_paged" && pstr(&op, "kv_dtype") == rad_kvq_desc(layout)->name) {
                CHECK_EQ(pint(&op, "head_dim"), 256);
                CHECK_EQ(pint(&op, "gqa"), 6);
                CHECK_EQ(pint(&op, "block_size"), 16);
                ++trunk_readers;
            }
            if (op.op == "attn_paged" && pstr(&op, "kv_dtype") == "fp8_e4m3") {
                CHECK_EQ(pint(&op, "head_dim"), 128);
                CHECK_EQ(pint(&op, "gqa"), 4);
                CHECK_EQ(pint(&op, "block_size"), 16);
                CHECK_EQ(pint(&op, "window"), 2048);
                ++draft_readers;
            }
            if (op.op == "kv_store" && pstr(&op, "kv_dtype") == "fp8_e4m3") ++draft_writers;
        }
        CHECK(trunk_readers > 0);
        CHECK(draft_readers > 0);
        CHECK(draft_writers > 0);
    }
}

TEST(qwen35_i8_cache_is_an_int8_group_at_the_models_head_dim) {
"""),
    )),
    FilePatch(path="tests/config_test.cpp", language="none", edits=(
        _replace("b16-config-refusal-text",
                 r"""    CHECK_EQ(c.kv_cache_dtype, std::string("i6r"));
    for (const char* bad : { "i4", "i6", "i5r" }) {
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = parse({ "--kv-cache-dtype", bad }, &c); });
        CHECK_EQ(rc, RAD_E_INVAL);
        CHECK(err.find("bf16, i8, i6r, i4r or fp8") != std::string::npos);""",
                 r"""    CHECK_EQ(c.kv_cache_dtype, std::string("i6r"));
    for (const char* bad : { "i4", "i6", "i5r" }) {
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = parse({ "--kv-cache-dtype", bad }, &c); });
        CHECK_EQ(rc, RAD_E_INVAL);
        CHECK(err.find("bf16, i8, i6r, i4r, fp8") != std::string::npos);"""),
        _replace("b16-config-refusal-text-2",
                 r"""    CHECK_EQ(parse({ "--kv-cache-dtype", "fp16" }, &c), RAD_E_INVAL);
    for (const char* bad : { "i4", "i6", "i5r" }) {
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = parse({ "--kv-cache-dtype", bad }, &c); });
        CHECK_EQ(rc, RAD_E_INVAL);
        CHECK(err.find("bf16, i8, i6r, i4r or fp8") != std::string::npos);""",
                 r"""    CHECK_EQ(parse({ "--kv-cache-dtype", "fp16" }, &c), RAD_E_INVAL);
    for (const char* bad : { "i4", "i6", "i5r" }) {
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = parse({ "--kv-cache-dtype", bad }, &c); });
        CHECK_EQ(rc, RAD_E_INVAL);
        CHECK(err.find("bf16, i8, i6r, i4r, fp8") != std::string::npos);"""),
    )),
    FilePatch(path="tests/museglimmer_test.cpp", language="none", edits=(
        Edit(id="b16-muse-test",
             anchor=re.escape(r"""RAD_TEST_MAIN()"""),
             mode="insert_before",
             text=r"""/* BC_GLM09: --kv-cache-dtype bf16_i8 on the trunk's two groups, head_dim 128 only. */
TEST(museglimmer_declares_the_packed_cache_at_head_dim_128_only) {
    MetaKV mk = muse_meta();
    RadBuildCtx ctx = muse_ctx(0, 1);
    ctx.kv_dtype = RAD_U8;
    ctx.kv_layout = RAD_KVQ_B16I8;
    {
        RadBuilder b;   /* the fixture's head_dim is 8 */
        CHECK_EQ(stderr_of_rc([&] { return museglimmer::declare(&b, mk.meta(), &ctx); }), RAD_E_UNSUPPORTED);
    }
    RadModelMeta wide = *mk.meta();
    wide.head_dim = 128;
    {
        RadBuilder b;   /* the fixture's gqa is 2: no attention row would serve it */
        CHECK_EQ(stderr_of_rc([&] { return museglimmer::declare(&b, &wide, &ctx); }), RAD_E_UNSUPPORTED);
    }
    wide.n_head = 32;
    RadArchProbe probe{};
    CHECK_OK(museglimmer::probe(&wide, &probe));
    CHECK_EQ(probe.kv_layout_ok, 1u << RAD_KVQ_B16I8);
    RadBuilder b;
    REQUIRE_EQ(museglimmer::declare(&b, &wide, &ctx), RAD_OK);
    REQUIRE_EQ(b.kv_groups.size(), (size_t)2);
    for (const auto& g : b.kv_groups) {
        CHECK_EQ(g.d.kv_layout, RAD_KVQ_B16I8);
        CHECK_EQ(g.d.dtype, (uint32_t)RAD_U8);
    }
    int attn = 0;
    for (const auto& op : b.ops)
        if (op.op == "attn_paged") {
            CHECK_EQ(pstr(&op, "kv_dtype"), std::string("bf16_i8"));
            ++attn;
        }
    CHECK_EQ(attn, 8);

    /* a drafter over the packed trunk keeps its own int8 cache */
    MetaKV dk = muse_dflash2_meta();
    RadModelMeta dw = *dk.meta();
    dw.head_dim = 128;
    dw.n_head = 32;
    RadBuildCtx spec = spec_ctx(0, 1, 3);
    spec.kv_dtype = RAD_U8;
    spec.kv_layout = RAD_KVQ_B16I8;
    RadBuilder d;
    REQUIRE_EQ(museglimmer::declare(&d, &dw, &spec), RAD_OK);
    int draft = 0;
    for (const auto& g : d.kv_groups)
        if (g.name != "kv_sliding" && g.name != "kv_full") {
            CHECK_EQ(g.d.kv_layout, RAD_KVQ_NONE);
            CHECK_EQ(g.d.dtype, (uint32_t)RAD_I8);
            ++draft;
        }
    CHECK_EQ(draft, 1);
}

""",
             guard=re.escape(r"""museglimmer_declares_the_packed_cache_at_head_dim_128_only"""),
             max_span_lines=1,
             rationale='Attach the remaining historical B16 and independent DFlash2 geometry'),
    )),
)
