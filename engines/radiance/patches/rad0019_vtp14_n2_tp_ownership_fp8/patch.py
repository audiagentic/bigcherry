"""rad0019 (VTP14 N2, fp8): --tp-ownership for the fp8 Qwen3.8 plugin (qwen35_fp8, and qwen35_w8a8 built from it).

rad0018 adds the split spec, the Geom fields and the BF16 plugin. The fp8 plugin serves the block-fp8, MXFP4, w8a8 and
other quantised containers. Its blocks already take per-rank spans: attention spans q|gate, k/v and the output by head
(rad_block_attn_gated_q.h), the delta net takes uneven heads through Config::k_first / v_first (rad_block_gdn_q.h),
and LinearFP8 takes a row or column span (an int8 or block-fp8 linear refuses a span that cuts its scale groups).

- qwen35_fp8: opts in (Geom::tp_owned_ok); delta-net heads checked by bc_own_linear_heads and first heads from the
  spec; explicit vocabulary spans for token_embd and output. Refused under a split: a vocabulary-weighted head
  (output.k<B>, whose rows are whole classes of an even split).
- The DFlash2 drafter follows its target's split: KV heads and feed-forward rows in the target's proportions
  (Geom::own_kv_split / own_ff_split), query heads whole groups of its KV heads; a drafter that does not scale to
  whole heads and rows is refused. Its draft head is sharded like the target's vocabulary.
- rad_block_attn_gated_q.h / rad_block_mlp_q.h / rad_linear.h / rad_block_dflash2.h: the spans under
  Geom::tp_owned only. The blocks are shared by several plugins; only one that opted in can set tp_owned.

Source-pinned to radiance v1.17.0 (19d4e8fe), applied after rad0018.
"""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, *, guard: str, max_span: int | None = None) -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=max_span or max(6, before.count("\n") + 1),
        rationale="VTP14 N2: asymmetric tensor-parallel ownership, fp8 plugin",
    )


QWEN = FilePatch(path="arch/qwen35_fp8/qwen35_fp8.cpp", language="none", description="VTP14 N2 fp8 Qwen opt-in", edits=(
    _edit(
        "n2f-optin",
        "    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, \"bf16\", RAD_BF16));\n",
        "    /* BC_VTP14_N2F_OPTIN: this plugin declares --tp-ownership spans (rad0019). */\n"
        "    m.g.tp_owned_ok = true;\n"
        "    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, \"bf16\", RAD_BF16));\n",
        guard="BC_VTP14_N2F_OPTIN",
        max_span=2,
    ),
    _edit(
        "n2f-gdn-heads",
        "    int s;\n"
        "    if ((s = divide_or_fail(n_head_k_all, g.world, \"linear_num_key_heads\",   &gc.n_head_k)) < 0)\n"
        "        return s;\n"
        "    if ((s = divide_or_fail(n_head_v_all, g.world, \"linear_num_value_heads\", &gc.n_head_v)) < 0)\n"
        "        return s;",
        "    int s;\n"
        "    if (g.tp_owned) { /* BC_VTP14_N2F_GDN_HEADS: the delta net's uneven split (Config::k_first) */\n"
        "        if ((s = bc_own_linear_heads(g, n_head_k_all, n_head_v_all, \"qwen35\")) != RAD_OK) return s;\n"
        "        gc.n_head_k     = g.own_gdn_k;\n"
        "        gc.n_head_v     = g.own_gdn_v;\n"
        "        gc.k_first      = g.own_gdn_k_lo;\n"
        "        gc.v_first      = g.own_gdn_v_lo;\n"
        "        gc.n_head_k_all = n_head_k_all;\n"
        "        gc.n_head_v_all = n_head_v_all;\n"
        "    } else {\n"
        "        if ((s = divide_or_fail(n_head_k_all, g.world, \"linear_num_key_heads\",   &gc.n_head_k)) < 0)\n"
        "            return s;\n"
        "        if ((s = divide_or_fail(n_head_v_all, g.world, \"linear_num_value_heads\", &gc.n_head_v)) < 0)\n"
        "            return s;\n"
        "    }",
        guard="BC_VTP14_N2F_GDN_HEADS",
    ),
    _edit(
        "n2f-iq8r-group-ownership",
        "    /* ---- activation buffers. Every activation that feeds a GEMM has an fp8 copy: an E4M3 plane\n",
        "    /* BC_RUM06_TP_SCALE: the container's probed group, not its Hadamard width,\n"
        "     * must divide this rank's V and FFN shards (and their starting columns).\n"
        "     * Refuse the split before declaring activation buffers or linears. */\n"
        "    if (g.tp_owned && m.trunk_i8) {\n"
        "        const int64_t group = m.trunk_g8;\n"
        "        const int64_t v_width = gc.v_dim();\n"
        "        const int64_t v_start = gc.v_first * gc.head_v;\n"
        "        const int64_t ff_width = g.n_ff;\n"
        "        const int64_t ff_start = g.own_ff_lo;\n"
        "        if (group <= 0 || v_width % group || v_start % group ||\n"
        "            ff_width % group || ff_start % group) {\n"
        "            fprintf(stderr, \"radiance: qwen35: --tp-ownership rank %d: V shard %lld columns \"\n"
        "                            \"(start %lld), FFN shard %lld columns (start %lld) must be whole \"\n"
        "                            \"multiples of the container's int8 scale group %lld\\n\",\n"
        "                    g.rank, (long long)v_width, (long long)v_start, (long long)ff_width,\n"
        "                    (long long)ff_start, (long long)group);\n"
        "            return RAD_E_SHAPE;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    /* ---- activation buffers. Every activation that feeds a GEMM has an fp8 copy: an E4M3 plane\n",
        guard="BC_RUM06_TP_SCALE",
        max_span=2,
    ),
    _edit(
        "n2f-vocab",
        "    m.op_embed = rw(b, RAD_OP(b, \"embed_lookup\",",
        "    /* BC_VTP14_N2F_VOCAB: the vocabulary does not divide by three; this rank's rows are\n"
        "     * [vocab_off, vocab_off + n_vocab), whole 128-row blocks (vocab_per_rank). */\n"
        "    if (g.tp_owned) {\n"
        "        if (m.n_vcls || !m.w_lm_head) {\n"
        "            fprintf(stderr, \"radiance: qwen35: --tp-ownership reads a plain output.weight, not a \"\n"
        "                            \"vocabulary-weighted head\\n\");\n"
        "            return RAD_E_UNSUPPORTED;\n"
        "        }\n"
        "        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_tok, g.vocab_off, g.vocab_off + g.n_vocab));\n"
        "        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_lm_head, g.vocab_off, g.vocab_off + g.n_vocab));\n"
        "    }\n"
        "\n"
        "    m.op_embed = rw(b, RAD_OP(b, \"embed_lookup\",",
        guard="BC_VTP14_N2F_VOCAB",
        max_span=1,
    ),
))

ATTN = FilePatch(path="arch/common/rad_block_attn_gated_q.h", language="none", description="VTP14 N2 fp8 attention spans", edits=(
    _edit(
        "n2f-attn-spans",
        "    const bool    a_spanned  = g.attn_world != g.world;\n"
        "    const bool    kv_spanned = g.world > g.n_head_kv_all || a_spanned;\n"
        "    const int64_t kv_span_lo = kv_spanned ? g.kv_off : 0;\n"
        "    const int64_t kv_span_hi = kv_spanned ? g.kv_off + kv_dim : 0;\n"
        "    const int64_t qg_span_lo = a_spanned ? g.attn_rank * qg_dim : 0;\n"
        "    const int64_t qg_span_hi = a_spanned ? (g.attn_rank + 1) * qg_dim : 0;\n"
        "    const int64_t o_span_lo  = a_spanned ? g.attn_rank * q_dim : 0;\n"
        "    const int64_t o_span_hi  = a_spanned ? (g.attn_rank + 1) * q_dim : 0;\n",
        "    /* BC_VTP14_N2F_ATTN_SPANS: under --tp-ownership (Geom::tp_owned) every rank spans its own query\n"
        "     * heads [own_q_lo, +n_head) and KV heads [kv_off, +kv_dim). */\n"
        "    const bool    a_spanned  = g.attn_world != g.world || g.tp_owned;\n"
        "    const bool    kv_spanned = g.world > g.n_head_kv_all || a_spanned;\n"
        "    const int64_t q_first    = g.tp_owned ? g.own_q_lo : g.attn_rank * g.n_head;\n"
        "    const int64_t kv_span_lo = kv_spanned ? g.kv_off : 0;\n"
        "    const int64_t kv_span_hi = kv_spanned ? g.kv_off + kv_dim : 0;\n"
        "    const int64_t qg_span_lo = a_spanned ? q_first * 2 * g.head_dim : 0;\n"
        "    const int64_t qg_span_hi = a_spanned ? q_first * 2 * g.head_dim + qg_dim : 0;\n"
        "    const int64_t o_span_lo  = a_spanned ? q_first * g.head_dim : 0;\n"
        "    const int64_t o_span_hi  = a_spanned ? q_first * g.head_dim + q_dim : 0;\n",
        guard="BC_VTP14_N2F_ATTN_SPANS",
    ),
))

MLP = FilePatch(path="arch/common/rad_block_mlp_q.h", language="none", description="VTP14 N2 fp8 feed-forward spans", edits=(
    _edit(
        "n2f-mlp-gate-up",
        "                                 { src.gate, src.up }, w.h, w.gate_up, 0, { g.n_ff, g.n_ff }));\n",
        "                                 { src.gate, src.up }, w.h, w.gate_up, 0, { g.n_ff, g.n_ff },\n"
        "                                 /* BC_VTP14_N2F_MLP_GATE_UP: each of gate and up spans alike */\n"
        "                                 g.tp_owned ? g.own_ff_lo : 0, g.tp_owned ? g.own_ff_lo + g.n_ff : 0));\n",
        guard="BC_VTP14_N2F_MLP_GATE_UP",
        max_span=2,
    ),
    _edit(
        "n2f-mlp-down",
        "                              g.n_embd, g.n_ff, RAD_SHARD_COL, grp_layer(l),\n"
        "                              { src.down }, w.ffn, w.h.x));\n",
        "                              g.n_embd, g.n_ff, RAD_SHARD_COL, grp_layer(l),\n"
        "                              { src.down }, w.ffn, w.h.x, 0, {},\n"
        "                              /* BC_VTP14_N2F_MLP_DOWN */\n"
        "                              g.tp_owned ? g.own_ff_lo : 0, g.tp_owned ? g.own_ff_lo + g.n_ff : 0));\n",
        guard="BC_VTP14_N2F_MLP_DOWN",
        max_span=3,
    ),
))

LINEAR = FilePatch(path="arch/common/rad_linear.h", language="none", description="VTP14 N2 span_parts covers MXFP4 wref", edits=(
    _edit(
        "n2f-dense-span",
        "    /* Rows [lo, hi) of the stored block-fp8 weight `src_wn` (codes and scale plane; mapped by\n",
        "    /* BC_VTP14_N2F_DENSE_SPAN: this rank's uneven slice [lo, hi) of the split dimension (rows of each row\n"
        "     * part for RAD_SHARD_ROW, columns for RAD_SHARD_COL), applied to every plane: block fp8's scale\n"
        "     * blocks are 128 each way; MXFP4's scale and reference planes keep the rows and take K in 32s.\n"
        "     * Call after declare(). */\n"
        "    int span(RadBuilder* b, int shard, int64_t lo, int64_t hi) const {\n"
        "        if (shard != RAD_SHARD_ROW && shard != RAD_SHARD_COL) return RAD_E_INVAL;\n"
        "        const bool rows = shard == RAD_SHARD_ROW;\n"
        "        const int64_t div = w8h ? (rows ? 1 : g8) : mx ? (rows ? 1 : RAD_MX_GROUP) : RAD_SCALE_GROUP;\n"
        "        if (div <= 0 || lo < 0 || hi <= lo || lo % div || hi % div || ((mx || w8h) && rows && (lo % 16 || hi % 16))) {\n"
        "            fprintf(stderr, \"radiance: a span [%lld, %lld) cuts this weight's scale blocks\\n\",\n"
        "                    (long long)lo, (long long)hi);\n"
        "            return RAD_E_INVAL;\n"
        "        }\n"
        "        RAD_ARCH_TRY(rad_weight_shard_span(b, w, lo, hi));\n"
        "        /* Two-level int8 scales have logical [N,K] views, one-level scales [N,K/group]. */\n"
        "        if (s) RAD_ARCH_TRY(rad_weight_shard_span(b, s,\n"
        "            (w8h && (rows || w8h_s_full)) ? lo : lo / div,\n"
        "            (w8h && (rows || w8h_s_full)) ? hi : hi / div));\n"
        "        if (ref) RAD_ARCH_TRY(rad_weight_shard_span(b, ref, lo / div, hi / div));\n"
        "        return RAD_OK;\n"
        "    }\n"
        "    /* Rows [lo, hi) of the stored block-fp8 weight `src_wn` (codes and scale plane; mapped by\n",
        guard="BC_VTP14_N2F_DENSE_SPAN",
        max_span=2,
    ),
    _edit(
        "n2f-dense-scale-view-field",
        "    int64_t    g8 = RAD_SCALE_GROUP;\n"
        "    int64_t    w_rb = 0;\n",
        "    int64_t    g8 = RAD_SCALE_GROUP;\n"
        "    bool       w8h_s_full = false; /* BC_RUM06_DENSE_SCALE_VIEW: two-level [N,K] scale view. */\n"
        "    int64_t    w_rb = 0;\n",
        guard="BC_RUM06_DENSE_SCALE_VIEW",
    ),
    # v2.5.0 extracted the w8h view construction into decl_w8h_views (rad_linear.h:1428), which
    # computes the probe's value itself (`two`, :1442) and exports it through the new `two_out`
    # parameter (:1431). DenseQ's call site (declare_w8h, :2064) passed nullptr; it now passes &two,
    # and w8h_s_full (n2f-dense-scale-view-field) takes that value. The LinearQ call site (:1679)
    # already passes &two, so this mirrors it.
    _edit(
        "n2f-dense-scale-view-probe",
        "    return decl_w8h_views(b, wn, sn, enc, N, K, g8, false, access, shard, grp, rp,\n"
        "                          &w, &s, nullptr, &w_rb);\n",
        "    bool two = false;\n"
        "    RAD_ARCH_TRY(decl_w8h_views(b, wn, sn, enc, N, K, g8, false, access, shard, grp, rp,\n"
        "                                &w, &s, &two, &w_rb));\n"
        "    /* BC_RUM06_DENSE_SCALE_PROBE: span() (n2f-dense-span) slices the scale view at its full [N,K]\n"
        "     * extent exactly when it is two-level (scale2 or row-fp8, IQ8R included) -- the probe\n"
        "     * decl_w8h_views computes and exports through two_out. */\n"
        "    w8h_s_full = two;\n"
        "    return RAD_OK;\n",
        guard="BC_RUM06_DENSE_SCALE_PROBE",
        max_span=3,
    ),
    _edit(
        "n2f-span-parts-wref",
        "        RAD_ARCH_TRY(rad_weight_shard_span_parts(b, w, lo, hi, total, n));\n"
        "        if (!ws) return RAD_OK;\n",
        "        RAD_ARCH_TRY(rad_weight_shard_span_parts(b, w, lo, hi, total, n));\n"
        "        /* BC_VTP14_N2F_SPAN_PARTS_WREF: 2.3 LinearQ refuses MXFP4 before declaring a weight;\n"
        "         * it no longer has a reference plane. DenseQ retains the supported MXFP4 drafter\n"
        "         * reference view and the explicit span overload above. */\n"
        "        if (!ws) return RAD_OK;\n",
        guard="BC_VTP14_N2F_SPAN_PARTS_WREF",
        max_span=3,
    ),
))

_EVEN_DRAFT_GEOMETRY = """    RAD_ARCH_TRY(divide_or_fail(dg.n_head_all, dg.world, "draft num_attention_heads",
                                &dg.n_head));
    /* The target's kv_off is the target's; the drafter's is set here or zero. */
    dg.kv_off = 0;
    if (kv_repl_ok && dg.world > dg.n_head_kv_all && dg.world % dg.n_head_kv_all == 0) {
        dg.n_head_kv = 1;   /* world / n_head_kv_all ranks share each KV head */
        dg.kv_off    = (dg.rank / (dg.world / dg.n_head_kv_all)) * dg.head_dim;
    } else {
        RAD_ARCH_TRY(divide_or_fail(dg.n_head_kv_all, dg.world, "draft num_key_value_heads",
                                    &dg.n_head_kv));
    }
    RAD_ARCH_TRY(divide_or_fail(dg.n_ff_all,      dg.world, "draft intermediate_size",   &dg.n_ff));
"""


DRAFT_GEOM = FilePatch(path="arch/common/rad_arch.h", language="none", description="VTP14 N2 drafter ownership", edits=(
    _edit(
        "n2f-vocab-head-sharded",
        "inline bool vocab_head_sharded(const Geom& g) {\n"
        "    return g.world > 1 && g.n_vocab > 0 && (g.n_vocab % 16) == 0 &&\n",
        "inline bool vocab_head_sharded(const Geom& g) {\n"
        "    /* BC_VTP14_N2F_VOCAB_HEAD: under --tp-ownership the vocabulary is the ragged vocab_per_rank split\n"
        "     * (82816/82816/82688 on the 27B). The candidate merge reads (global id, value) pairs, which\n"
        "     * row_topk and logit_rerank form from vocab_off, so a contiguous split in whole 16-row tiles\n"
        "     * shards the draft head as well as an equal one; replicated, it loses the exact rerank. */\n"
        "    if (g.world > 1 && g.tp_owned)\n"
        "        return g.n_vocab > 0 && (g.n_vocab % 16) == 0 && (g.vocab_off % 16) == 0 &&\n"
        "               g.vocab_off == shard_begin(g.n_vocab_all, g.world, g.rank) &&\n"
        "               g.n_vocab == shard_extent(g.n_vocab_all, g.world, g.rank);\n"
        "    return g.world > 1 && g.n_vocab > 0 && (g.n_vocab % 16) == 0 &&\n",
        guard="BC_VTP14_N2F_VOCAB_HEAD",
        max_span=3,
    ),
    _edit(
        "n2f-drafter-geom",
        _EVEN_DRAFT_GEOMETRY,
        "    if (target.tp_owned) {\n"
        "        /* BC_VTP14_N2F_DRAFTER_GEOM: under --tp-ownership the drafter follows its target's split: its KV\n"
        "         * heads in the target's KV proportions (target.own_kv_split), its query heads whole groups of them,\n"
        "         * and its feed-forward rows in the target's proportions, so every rank's share of each all-reduce\n"
        "         * stays its own. A drafter whose widths do not scale to whole heads and rows is refused rather than\n"
        "         * split unevenly. */\n"
        "        const int W = dg.world, r = dg.rank;\n"
        "        int64_t kv[MAX_RANKS] = {}, ff[MAX_RANKS] = {};\n"
        "        bool ok = W == target.world && target.n_head_kv_all > 0 && target.n_ff_all > 0 &&\n"
        "                  dg.n_head_kv_all > 0 && dg.n_head_all % dg.n_head_kv_all == 0;\n"
        "        for (int i = 0; ok && i < W; ++i) {\n"
        "            const int64_t kvn = target.own_kv_split[i] * dg.n_head_kv_all;\n"
        "            const int64_t ffn = target.own_ff_split[i] * dg.n_ff_all;\n"
        "            ok = kvn % target.n_head_kv_all == 0 && ffn % target.n_ff_all == 0;\n"
        "            kv[i] = kvn / target.n_head_kv_all;\n"
        "            ff[i] = ffn / target.n_ff_all;\n"
        "            ok = ok && kv[i] > 0 && ff[i] > 0;\n"
        "        }\n"
        "        if (!ok) {\n"
        "            fprintf(stderr, \"radiance: --tp-ownership: the %s drafter (%lld/%lld heads, %lld FFN) does not \"\n"
        "                            \"split in its target's proportions into whole heads and rows\\n\", what,\n"
        "                    (long long)dg.n_head_all, (long long)dg.n_head_kv_all, (long long)dg.n_ff_all);\n"
        "            return RAD_E_UNSUPPORTED;\n"
        "        }\n"
        "        const int64_t grp = dg.n_head_all / dg.n_head_kv_all;\n"
        "        int64_t kv_lo = 0, ff_lo = 0;\n"
        "        for (int i = 0; i < r; ++i) {\n"
        "            kv_lo += kv[i];\n"
        "            ff_lo += ff[i];\n"
        "        }\n"
        "        dg.n_head    = kv[r] * grp;\n"
        "        dg.n_head_kv = kv[r];\n"
        "        dg.own_q_lo  = kv_lo * grp;\n"
        "        dg.own_kv_lo = kv_lo;\n"
        "        dg.kv_off    = dg.own_kv_lo * dg.head_dim;\n"
        "        dg.n_ff      = ff[r];\n"
        "        dg.own_ff_lo = ff_lo;\n"
        "    } else {\n" + "".join("    " + line for line in _EVEN_DRAFT_GEOMETRY.splitlines(keepends=True))
        + "    }\n",
        guard="BC_VTP14_N2F_DRAFTER_GEOM",
    ),
))

DFLASH = FilePatch(path="arch/common/rad_block_dflash2.h", language="none", description="VTP14 N2 drafter spans", edits=(
    # v2.5.0 moved the draft head into the DraftHeadQ2 struct (rad_draft_head.h:170): the validity
    # check the old edit anchored on is now the tail of dhead.declare_weights (:214/:229), and
    # rad_block_dflash2.h keeps only the call site, inside `if (!cfg.lili && !w_thead)`. The span goes
    # after that call, inside the same block as in the old code (where dhead.w_dh is declared), with
    # the members renamed w_dh/w_dhs -> dhead.w_dh/dhead.w_dhs. dh_shard stays in scope (:491).
    _edit(
        "n2f-dflash-head-span",
        "        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f(\"dflash.draft_head.scale\"),\n"
        "                                           head_rows(g), g.n_embd, dh_split, grp_model(),\n"
        "                                           true, false));\n"
        "    }\n",
        "        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f(\"dflash.draft_head.scale\"),\n"
        "                                           head_rows(g), g.n_embd, dh_split, grp_model(),\n"
        "                                           true, false));\n"
        "        /* BC_VTP14_N2F_DFLASH_HEAD_SPAN: BF16 has no scale plane. */\n"
        "        if (dh_shard && g.tp_owned) {\n"
        "            RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dh, g.vocab_off, g.vocab_off + g.n_vocab));\n"
        "            if (dhead.w_dhs)\n"
        "                RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dhs, g.vocab_off, g.vocab_off + g.n_vocab));\n"
        "        }\n"
        "    }\n",
        guard="BC_VTP14_N2F_DFLASH_HEAD_SPAN",
        max_span=5,
    ),
    _edit(
        "n2f-dflash-spans",
        "                                     { nm.ckpt(\"%s.layers.%d.mlp.down_proj.weight\", ck, i) }));\n",
        "                                     { nm.ckpt(\"%s.layers.%d.mlp.down_proj.weight\", ck, i) }));\n"
        "        /* BC_VTP14_N2F_DFLASH_SPANS: --tp-ownership (drafter_geom set this rank's first heads). */\n"
        "        if (g.tp_owned) {\n"
        "            const int64_t ql = g.own_q_lo * g.head_dim, kl = g.own_kv_lo * g.head_dim;\n"
        "            RAD_ARCH_TRY(w_q[i].span(b, RAD_SHARD_ROW, ql, ql + qd));\n"
        "            RAD_ARCH_TRY(w_k[i].span(b, RAD_SHARD_ROW, kl, kl + kvd));\n"
        "            RAD_ARCH_TRY(w_v[i].span(b, RAD_SHARD_ROW, kl, kl + kvd));\n"
        "            RAD_ARCH_TRY(w_o[i].span(b, RAD_SHARD_COL, ql, ql + qd));\n"
        "            RAD_ARCH_TRY(w_gu[i].span(b, RAD_SHARD_ROW, g.own_ff_lo, g.own_ff_lo + g.n_ff));\n"
        "            RAD_ARCH_TRY(w_dn[i].span(b, RAD_SHARD_COL, g.own_ff_lo, g.own_ff_lo + g.n_ff));\n"
        "        }\n",
        guard="BC_VTP14_N2F_DFLASH_SPANS",
        max_span=2,
    ),
))

PATCHES = (QWEN, ATTN, MLP, LINEAR, DRAFT_GEOM, DFLASH)
