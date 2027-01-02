"""Nano TP3. Limit the first runtime path to BF16 KV and exact wire."""

import re

from bigcherry.patcher import Edit, FilePatch


def edit(tag, old, new):
    # A dedicated marker makes insertion edits idempotent even when they retain the anchor.
    marker = "NCK06_" + tag.upper().replace("-", "_")
    return Edit(
        id="nck06-" + tag,
        anchor=re.escape(old),
        mode="replace",
        text="/* " + marker + " */ " + new,
        guard=re.escape("/* " + marker + " */"),
        expect_matches=1,
        max_span_lines=6,
        rationale="NCK06: span a Nano branch only under explicit ownership.",
    )


def plugin(path, *edits):
    return FilePatch(
        path="arch/mistrallarge5/" + path,
        language="none",
        description="Nano ownership",
        edits=edits,
    )


MAIN = plugin(
    "mistrallarge5.cpp",
    # Mixed TP2 must take the same unfused collectives on both ranks. A declared
    # RDNA4 operation need not have an implementation on the RDNA3 rank.
    edit("head-ar", "const bool can_ar_head = g.world == 2 &&",
         "const bool can_ar_head = !g.tp_owned && g.world == 2 &&"),
    edit(
        "header",
        '#include "rad_block_wide_resid.h"',
        '#include <rad_expert_split.h>\n#include "rad_block_wide_resid.h"',
    ),
    # Rate grouping must see exactly the windows declared for loading each rank.
    edit(
        "order-signature",
        "static int moe_order(RadBuilder* b, Model& m, int world) {",
        "static int moe_order(RadBuilder* b, Model& m, int world, const char* split) {",
    ),
    edit(
        "order-window",
        "RAD_ARCH_TRY(NemoChonkMoe::expert_window(m.s.moe, world, r, &c));",
        "RAD_ARCH_TRY(NemoChonkMoe::expert_window(m.s.moe, world, r, &c, split));",
    ),
    edit(
        "order-call",
        "RAD_ARCH_TRY(moe_order(b, m, world));",
        "RAD_ARCH_TRY(moe_order(b, m, world, ctx->expert_split));",
    ),
    edit(
        "vocab",
        "if (!m.token || !m.head) return RAD_E_INVAL;",
        """if (!m.token || !m.head) return RAD_E_INVAL;
    if (g.tp_owned) {
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.token, g.vocab_off, g.vocab_off + g.n_vocab));
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.head, g.vocab_off, g.vocab_off + g.n_vocab));
    }""",
    ),
    edit(
        "world",
        "if (world != 1 && world != 2 && world != 4 && world != 8) {",
        """const bool owned = (world == 2 || world == 3) && ctx->tp_ownership && *ctx->tp_ownership;
    if (owned && (!ctx->expert_split || !*ctx->expert_split ||
                  rad_kv_cache_dtype(ctx, RAD_BF16) != RAD_BF16)) {
        fprintf(stderr, "Nano TP3 requires expert-split, BF16 KV\\n");
        return RAD_E_UNSUPPORTED;
    }
    g.tp_owned_ok = g.nck_owned_ok = owned;
    if (!owned && world != 1 && world != 2 && world != 4 && world != 8) {""",
    ),
    # A local KV table cannot drive a branch that changes collective sizes.
    edit(
        "mtp-prune",
        "m.mtp_sdsa_cfg.prune_history = !m.mtp_calib && w.shortcut_moe && g.max_seqs > 1;",
        "m.mtp_sdsa_cfg.prune_history = !g.tp_owned && !m.mtp_calib && w.shortcut_moe && g.max_seqs > 1;",
    ),
    edit(
        "mtp-cache",
        "m.mtp_sdsa.step_kv_only(c, batch);",
        "if (!m.g.attn_zero) m.mtp_sdsa.step_kv_only(c, batch);",
    ),
    edit(
        "mtp-tail",
        "if (!m.mtp.w.calib && batch->draft_pass < 0 && batch->n_draft_out == 1",
        "if (!m.g.tp_owned && !m.mtp.w.calib && batch->draft_pass < 0 && batch->n_draft_out == 1",
    ),
    edit(
        "gdp",
        "m.gdp_cfg.n_head = s.gdp.n_head_all / world;",
        """m.gdp_cfg.n_head = owned ? g.own_gdn_k : s.gdp.n_head_all / world;
    if (owned && (g.own_gdn_k_all != s.gdp.n_head_all || g.own_shared_all != s.moe.shared_ff ||
                  g.kv_copied || g.n_head_all != 16 || g.n_head_kv_all != 1 ||
                  g.own_q_split[world - 1] != g.n_head_all || !g.wire_exact))
        return RAD_E_UNSUPPORTED;""",
    ),
    # Keep group handles aligned across ranks. Recurrent and convolution
    # groups require positive descriptors even on the non-consuming rank.
    edit(
        "state-placeholder",
        "st.n_head_kv = m.gdp_cfg.n_head;",
        "st.n_head_kv = m.gdp_cfg.n_head ? m.gdp_cfg.n_head : 1;",
    ),
    edit(
        "conv-placeholder",
        "cv.head_dim = m.gdp_cfg.conv_dim();",
        "cv.head_dim = m.gdp_cfg.n_head ? m.gdp_cfg.conv_dim() : 1;",
    ),
    edit(
        "gdp-empty-wire",
        "RAD_ARCH_TRY(GdpQ::buffers(",
        "if (!g.tp_owned || m.gdp_cfg.n_head) RAD_ARCH_TRY(GdpQ::buffers(",
    ),
    edit(
        "experts",
        "if (world > 1 && m.moe_cfg.n_expert * world != s.moe.experts)",
        """if (owned) {
        // Both local MXFP4 launchers require top_k <= n_expert. Refuse
        // the entire layout on every rank before peers enter a collective.
        for (int peer = 0; peer < world; ++peer) {
            bool given = false;
            int64_t count = 0, base = 0;
            if (!rad_expert_split(s.moe.experts, world, peer, 2, ctx->expert_split,
                                  &count, &base, &given) || !given || count < s.moe.top_k) {
                fprintf(stderr, "Nano TP3 requires even expert counts >= top_k (%lld) on every rank\\n",
                        (long long)s.moe.top_k);
                return RAD_E_INVAL;
            }
        }
        fprintf(stderr, "Nano rank %d q=%lld gdp=%lld@%lld dense=%lld@%lld shared=%lld@%lld experts=%lld@%lld\\n",
                g.rank, (long long)g.n_head, (long long)g.own_gdn_k, (long long)g.own_gdn_k_lo,
                (long long)g.n_ff, (long long)g.own_ff_lo, (long long)g.own_shared,
                (long long)g.own_shared_lo, (long long)m.moe_cfg.n_expert, (long long)m.moe_cfg.expert_base);
    }
        if (world > 1 && m.moe_cfg.n_expert * world != s.moe.experts)""",
    ),
    edit(
        "group",
        "g.i8_group = m.trunk_i8 ? m.trunk_g8 : 0;",
        """g.i8_group = m.trunk_i8 ? m.trunk_g8 : 0;
    if (owned && g.i8_group != 128) return RAD_E_UNSUPPORTED;""",
    ),
)

GDP = plugin(
    "rad_block_gdp.h",
    edit("gdp-fill", "rad_op     op_gate =", "rad_op zero = 0, op_gate ="),
    edit(
        "gdp-empty",
        "kv_conv = conv;",
        """kv_conv = conv;
    if (g.tp_owned && !cfg.n_head) {
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, state));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, conv));
        zero = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                  RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {}, {w.out});
        if (own_reduce) op_ar = decl_all_reduce(b, g, w.out);
        return zero && (!own_reduce || op_ar) ? RAD_OK : RAD_E_INVAL;
    }""",
    ),
    edit(
        "gdp-empty-step",
        "inline void GdpQ::step(RadCtx* c, const RadBatch* batch) const {",
        """inline void GdpQ::step(RadCtx* c, const RadBatch* batch) const {
    if (zero) {
        const int64_t T = batch->n_tok;
        RAD_ISSUE_N(c, zero, T, brows(w.out, T));
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
        return;
    }""",
    ),
    edit(
        "heads",
        "cfg.n_head_all != cfg.n_head * g.world",
        "(!g.tp_owned && cfg.n_head_all != cfg.n_head * g.world)",
    ),
    edit(
        "parts",
        'op_ab = rw(b, RAD_OP(b, "gemm_nt",',
        """if (g.tp_owned) {
        // q, three Householder k and v components, then one gate per value channel.
        const int64_t first = g.own_gdn_k_lo, total = cfg.n_head_all;
        const int64_t unit[] = {cfg.head_k, n*cfg.head_k, n*cfg.head_v, cfg.head_v};
        int64_t lo[4], hi[4], all[4];
        for (int i=0; i<4; ++i) {
            lo[i] = first*unit[i];
            hi[i] = (first+H)*unit[i];
            all[i] = total*unit[i];
        }
        RAD_ARCH_TRY(in.span_parts(b, lo, hi, all, 4));
        RAD_ARCH_TRY(rad_weight_shard_span_parts(b, w_conv, lo, hi, all, 3));
        const int64_t ab_lo[] = {first, first*n}, ab_hi[] = {first+H, (first+H)*n};
        const int64_t ab_all[] = {total, total*n};
        RAD_ARCH_TRY(rad_weight_shard_span_parts(b, w_ab, ab_lo, ab_hi, ab_all, 2));
        RAD_ARCH_TRY(rad_weight_shard_span(b, w_dt_bias, first, first+H));
        RAD_ARCH_TRY(rad_weight_shard_span(b, w_a_log, first, first+H));
        RAD_ARCH_TRY(rad_weight_shard_span(b, w_gain, lo[3], hi[3]));
    }
    op_ab = rw(b, RAD_OP(b, "gemm_nt",""",
    ),
    edit(
        "out",
        "{ s.wo }, w.o,\n                             w.out));",
        """{ s.wo }, w.o,
                             w.out, 0, {}, g.tp_owned ? g.own_gdn_v_lo * cfg.head_v : 0,
                             g.tp_owned ? (g.own_gdn_v_lo + H) * cfg.head_v : 0));""",
    ),
)

FFN = plugin(
    "rad_block_latent_moe.h",
    # The fused projection only writes the encoded pair. Helper-owned
    # layers also need the BF16 latent for publication before the gather.
    edit(
        "latent-publish",
        "if (!g.w_bf16 && fc1.i8 && fc1.i8_rot && !fc1.iqr && !fc1.op_q &&",
        """auto* remote = bc_moe_remote_of_build(b);
        const bool publish = bc_moe_remote_wanted_upto(remote, g.max_tok) &&
                             bc_moe_remote_layer_needed(remote, l);
        if (!publish && !g.w_bf16 && fc1.i8 && fc1.i8_rot && !fc1.iqr && !fc1.op_q &&""",
    ),
    edit(
        "divide",
        "return g.world > 1 && ff % g.world",
        "return g.tp_owned || (g.world > 1 && ff % g.world",
    ),
    edit("divide-end", "(ff / g.world) % grp == 0;", "(ff / g.world) % grp == 0);"),
    edit(
        "fill",
        "rad_op    op_up_relu2_i8g = 0;",
        """rad_op    op_up_relu2_i8g = 0, empty = 0;
""",
    ),
    edit(
        "rows",
        "n_ff = sharded ? width / g.world : width;",
        """const bool dense = width == g.n_ff_all;
        const int64_t lo = g.tp_owned ? (dense ? g.own_ff_lo : g.own_shared_lo) : 0;
        n_ff = g.tp_owned ? (dense ? g.n_ff : g.own_shared) : (sharded ? width / g.world : width);
        const int64_t hi = g.tp_owned ? lo + n_ff : 0;
        if (g.tp_owned && !n_ff) {
            empty = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                       RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {}, {out});
            return empty ? RAD_OK : RAD_E_INVAL;
        }""",
    ),
    edit("up", "{ src_up }, in, hup));", "{ src_up }, in, hup, 0, {}, lo, hi));"),
    edit("down", "{ src_down }, ff, out);", "{ src_down }, ff, out, 0, {}, lo, hi);"),
    edit(
        "zero-step",
        "if (op_up_relu2_i8g && T <= up_relu2_rows) {",
        """if (empty) {
            RAD_ISSUE_N(c, empty, T, brows(out, T));
            return;
        }
        if (op_up_relu2_i8g && T <= up_relu2_rows) {""",
    ),
    edit(
        "dense-wire",
        "const int64_t F = mistrallarge5_shard_mlp",
        """if (g.tp_owned && !g.n_ff) return RAD_OK;
        const int64_t F = g.tp_owned ? g.n_ff : mistrallarge5_shard_mlp""",
    ),
    edit(
        "empty-dense",
        "!w.out || !w.up || !w.ff.x)",
        "!w.out || ((!g.tp_owned || g.n_ff) && (!w.up || !w.ff.x)))",
    ),
    edit(
        "shared-wire",
        "const int64_t SF = mistrallarge5_shard_mlp",
        """const int64_t SF = g.tp_owned ? g.own_shared : mistrallarge5_shard_mlp""",
    ),
    edit("shared-empty", "w->sup = decl_b", "if (SF) w->sup = decl_b"),
    edit("shared-act", "w->sff.x = decl_b", "if (SF) w->sff.x = decl_b"),
    edit(
        "shared-check",
        "if (!w->sup || !w->sff.x || !w->sout",
        "if ((SF && (!w->sup || !w->sff.x)) || !w->sout",
    ),
    edit(
        "shared-buffers",
        "!w.sout || !w.sup ||\n            !w.sff.x ||",
        "!w.sout || ((!g.tp_owned || g.own_shared) && (!w.sup || !w.sff.x)) ||",
    ),
    edit(
        "shared-pair",
        "RAD_ARCH_TRY(w->sff.declare_pair",
        "if (SF) RAD_ARCH_TRY(w->sff.declare_pair",
    ),
)

SDSA = plugin(
    "rad_block_sdsa.h",
    edit(
        "wire",
        "g.world < 1 || heads_all % g.world)",
        "g.world < 1 || (!g.tp_owned && heads_all % g.world))",
    ),
    edit(
        "local",
        "const int64_t T = g.max_tok, q_dim = heads_all * kHeadDim, lq = q_dim / g.world;",
        """if (g.attn_zero) return RAD_OK;
        const int64_t T = g.max_tok, q_dim = heads_all * kHeadDim, lq = g.tp_owned ? q_dim : q_dim / g.world;""",
    ),
    edit("empty-op", "rad_op op_kv_store = 0,", "rad_op zero = 0, op_kv_store = 0,"),
    edit(
        "empty",
        "if (heads_all % g.world || g.attn_world != g.world || g.attn_zero) {",
        """if (g.tp_owned && g.attn_zero) {
            // Keep group and layer numbering identical on every rank, with no paged storage.
            if (!out_caches->core) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.dtype = RAD_BF16;
                d.n_head_kv = 1;
                d.head_dim = kHeadDim;
                out_caches->core = rad_decl_kv_group(b, nm.f("kv_sdsa_core"), &d);
                RAD_ARCH_TRY(rad_kv_group_zero(b, out_caches->core));
                d.dtype = RAD_U8;
                d.head_dim = kIdxBytes / 2;
                out_caches->index = rad_decl_kv_group(b, nm.f("kv_sdsa_index"), &d);
                RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->index));
                RAD_ARCH_TRY(rad_kv_group_zero(b, out_caches->index));
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->core));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->index));
            zero = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                      RAD_INT("n", kEmbd), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {}, {w.out});
            if (cfg.reduce_out) op_ar = decl_all_reduce(b, g, w.out);
            return zero && (!cfg.reduce_out || op_ar) ? RAD_OK : RAD_E_INVAL;
        }
        if (!g.tp_owned && (heads_all % g.world || g.attn_world != g.world || g.attn_zero)) {""",
    ),
    edit(
        "local-q",
        "local_q = q_dim / g.world;",
        "local_q = g.tp_owned ? q_dim : q_dim / g.world;",
    ),
    edit(
        "unique",
        "const bool rep = g.world > 1;",
        "const bool rep = !g.tp_owned && g.world > 1;",
    ),
    edit(
        "q-span",
        "(int64_t)g.rank * local_q, 0, 0",
        "g.tp_owned ? 0 : (int64_t)g.rank * local_q, 0, 0",
    ),
    edit(
        "heads-count",
        'RAD_INT("heads", heads_all / g.world)',
        'RAD_INT("heads", g.tp_owned ? heads_all : heads_all / g.world)',
    ),
    edit(
        "wo",
        '{ nm.ckpt("%s.wo.weight", ckpt) }, w.attn,\n                                w.out));',
        """{ nm.ckpt("%s.wo.weight", ckpt) }, w.attn,
                                w.out, 0, {}, 0, g.tp_owned ? local_q : 0));""",
    ),
    edit(
        "zero-issue",
        """void step(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;""",
        """void step(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        if (zero) {
            const int64_t rows = batch->n_tok;
            RAD_ISSUE_N(ctx, zero, rows, brows(w.out, rows));
            if (op_ar) RAD_ISSUE_N(ctx, op_ar, rows*kEmbd, brows(w.out, rows), RAD_NONE);
            return;
        }""",
    ),
)

# Zero ranks declare no store kernel from which the builder could infer the page size.
PAGES = FilePatch(
    path="core/build/rad_builder.cpp",
    language="none",
    description="Zero SDSA groups have no local consumer",
    edits=(
        edit(
            "page",
            "prog_.kv_groups[h].zero = true;",
            """prog_.kv_groups[h].zero = true;
    auto& group = prog_.kv_groups[h];
    if (group.name == "kv_sdsa_core" || group.name == "kv_sdsa_index")
        group.block_size = 16; // Sdsa::kKvBlock""",
        ),
    ),
)
MTP = plugin(
    "rad_block_ml5_mtp.h",
    edit("mtp-ar", "if (g.world != 2 || !g.wire_exact || (g.n_embd & 7) != 0) return false;",
         "if (g.tp_owned || g.world != 2 || !g.wire_exact || (g.n_embd & 7) != 0) return false;"),
    edit("mtp-i8", "if (g.world == 2 && rad_op_declared",
         "if (!g.tp_owned && g.world == 2 && rad_op_declared"),
    edit("mtp-bf16", "if (g.world == 2 && (E & 7) == 0 && rad_op_declared",
         "if (!g.tp_owned && g.world == 2 && (E & 7) == 0 && rad_op_declared"),
    edit(
        "draft-vocab",
        "dh_split, grp_layer(layer), false,\n                                                   true));",
        """dh_split, grp_layer(layer), false,\n                                                   true));
            if (g.tp_owned && dh_shard) {
                const auto end = g.vocab_off + g.n_vocab;
                RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dh, g.vocab_off, end));
                if (dhead.w_dhs)
                    RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dhs, g.vocab_off, end));
            }""",
    ),
)
# The common expert_tiered split charges the least card for the largest
# expert plane AND the only attention cache. Reprice actual rank footprints
# together. A partial change would invalidate the shared block table.
RESIDENT = FilePatch(
    path="core/engine_bringup.cpp",
    language="none",
    description="Nano symmetric mover spare slots",
    edits=(
        edit(
            "spares",
            "/* ---- uneven worlds: each rank's own prefill staging ring",
            """// The payload ceiling excludes the mover spares. Spend only whole MiB
        // of unused room, with the KV pool unchanged. A stated cache leaves
        // this room fixed, so exact helper ownership can size its reservation
        // from what fits beside the spares on the first measure.
        const bool nano_world = ranks_.size() <= 2 &&
            meta_.arch_id && std::string(meta_.arch_id) == "mistrallarge5";
        const bool stated_helper_world = ranks_.size() == 1 && cfg_.kv_cache_tokens > 0 &&
            bc_plan_memory_exact_helper_ownership();
        if ((nano_world || stated_helper_world) && cfg_.placement == "expert_tiered" &&
            !broker_ && cfg_.vram_claim <= 0 && cfg_.gpu_memory_mib <= 0 &&
            !cfg_.copyless_residents && !cfg_.weights_disk_tier && !cfg_.kv_streams &&
            vb.unusable >= 0) {
            const auto fit_mover_spares = [&]() {
                if (facts.size() != ranks_.size() || wfs.size() != ranks_.size() ||
                    rank_cfg_.size() != ranks_.size()) return;
                const int64_t available = (vb.weights + vb.kv + vb.unusable) / kMiB;
                std::vector<int64_t> want;
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    const auto& f = facts[i];
                    const auto& rc = rank_cfg_[i];
                    if (f.unified || !f.experts || f.experts != wfs[i].experts) return;
                    // The helper planner reserves payload units. Limit that reservation to
                    // what the rounded weights pool can hold beside mover spares, even
                    // when the tentative map has already consumed the unused room.
                    if (ranks_.size() == 1) {
                        const int64_t spare = expert_vram_floor(wfs[i], 0) - f.experts;
                        bc_plan_memory_helper_cap((available - rc.vram_kv_mib) * kMiB - f.statics - spare);
                    }
                    if (!vb.unusable) return;
                    const int64_t need = (f.statics + expert_vram_floor(wfs[i], 0) + kMiB - 1) / kMiB;
                    if (rc.vram_weights_mib >= need) {
                        want.push_back(rc.vram_weights_mib);
                        continue;
                    }
                    if (need > available - rc.vram_kv_mib) return;
                    want.push_back(need);
                }
                for (size_t i = 0; i < want.size(); ++i) {
                    auto& rc = rank_cfg_[i];
                    if (want[i] == rc.vram_weights_mib) continue;
                    RAD_INFO("expert spares: rank %zu weights %lld -> %lld MiB, KV unchanged", i,
                             (long long)rc.vram_weights_mib, (long long)want[i]);
                    rc.vram_weights_mib = want[i];
                }
            };
            fit_mover_spares();
        }
        /* ---- uneven worlds: each rank's own prefill staging ring""",
        ),
    ),
)

# Only libr3d-bc builds this header. Preserve the R9700 source path and
# the ordinary large-step, chained and non-Nano dispatches.
EXPERT_SCHEMA = FilePatch(
    path="abi/rad_op_schemas.h",
    language="none",
    description="Optional global expert count for fused up and sorted down projections",
    edits=(
        edit(
            "dot-schema",
            'static const RadParamSpec kRadSp_moe_relu2_fp8[] = { RAD_SP_I("M"),',
            'static const RadParamSpec kRadSp_moe_relu2_fp8[] = { RAD_SP_I("M"), RAD_SP_IO("experts_total"),',
        ),
        edit(
            "down-schema",
            'static const RadParamSpec kRadSp_150[] = { RAD_SP_I("M"),',
            'static const RadParamSpec kRadSp_150[] = { RAD_SP_I("M"), RAD_SP_IO("experts_total"),',
        ),
    ),
)

EXPERT_COUNT = FilePatch(
    path="arch/common/rad_block_moe_q.h",
    language="none",
    description="Supply the global count to fused up and complete sorted MXFP4 down projections",
    edits=(
        edit(
            "dot-total",
            'RAD_INT("out_group", 32), RAD_INT("ue8m0", 1) };\n            rad_op hr = decl_q("moe_gemm_q_relu2_fp8",',
            'RAD_INT("experts_total", c.n_expert_all), RAD_INT("out_group", 32), RAD_INT("ue8m0", 1) };\n            rad_op hr = decl_q("moe_gemm_q_relu2_fp8",',
        ),
        edit(
            "down-param",
            'bool no_zero_tail = false) {',
            'bool no_zero_tail = false, bool down_mx = false) {',
        ),
        edit(
            "down-total",
            'if (no_zero_tail) ps.push_back(RAD_INT("no_zero_tail", 1));',
            'if (no_zero_tail) ps.push_back(RAD_INT("no_zero_tail", 1));\n'
            '        if (down_mx) ps.push_back(RAD_INT("experts_total", c.n_expert_all));',
        ),
        edit(
            "down-mx",
            '(ep_no_tail || !is_last_co) && co.s[1].f == 8);',
            '(ep_no_tail || !is_last_co) && co.s[1].f == 8,\n'
            '                     cohorts.size() == 1 && co.base == 0 && co.len == c.n_expert &&\n'
            '                     dtype && !std::strcmp(dtype, "mxfp4a8"));',
        ),
    ),
)

DOT = FilePatch(
    path="libr4d/r4d_moe_mxfp4.hip",
    language="none",
    description="Nano gfx1100 small expert projections",
    edits=(
        edit(
            "dot-include",
            "int body(const RadArgs* a, RadStream stream) {",
            """
#ifdef BC_NCK_DOT
#include "bc_nck_dot.h"
#endif
int body(const RadArgs* a, RadStream stream) {""",
        ),
        edit(
            "dot-down",
            """const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    /* Decode steps of one or two token rows use a compact live-expert grid""",
            """const bool chain = r4d_geti_or(a, "chain", 0) != 0;
#ifdef BC_NCK_DOT
    if (!chain && m.ag32 && m.T <= nck_limits::small_routes && m.topk == nck_limits::top_k && m.parts == 1 &&
        m.sorted_a &&
        m.k[0] == 4096 && m.k[1] == 4096 && m.n[0] == 768 && m.n[1] == 768) {
        /* bc_nck_dot.h decides: the pair from 16 token rows on a NemoChonk XTX rank (NCK23 step 7). */
        if (nck_dot::use_pair(m.T, m.experts, r4d_geti_or(a, "experts_total", 0))) {
            return R4D_EMIT(stream, nck_dot::dot_decode_pair,
                            dim3(96 / nck_dot::down_outputs, m.T), dim3(256), 0,
                            (const uint8_t*)aq->data, (const float*)as->data,
                            w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                            (const int*)sorted->data, (const int*)off->data, y->data, m);
        }
        return R4D_EMIT(stream, (nck_dot::dot_decode<4096, 32, false>),
                        dim3(96, m.T), dim3(256), 0,
                        (const uint8_t*)aq->data, (const float*)as->data,
                        w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, y->data, nullptr, m);
    }
#endif
    /* Decode steps of one or two token rows use a compact live-expert grid""",
        ),
        edit(
            "dot-up",
            """const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const bool decode = m.T / m.topk <= 2;""",
            """const bool chain = r4d_geti_or(a, "chain", 0) != 0;
#ifdef BC_NCK_DOT
    if (!chain && m.ag32 && m.T <= nck_limits::small_routes && m.topk == nck_limits::top_k && m.parts == 1 &&
        !m.sorted_a && m.ue8m0 && m.out16 &&
        m.k[0] == 768 && m.k[1] == 768 && m.n[0] == 4096 && m.n[1] == 4096) {
        if (nck_dot::use_wide(m.T, m.experts, r4d_geti_or(a, "experts_total", 0))) {
            return R4D_EMIT(stream, (nck_dot::dot_decode_wide<768, 8>),
                            dim3(m.N / (32 * nck_dot::up_outputs), m.T), dim3(256), 0,
                            (const uint8_t*)aq->data, (const float*)as->data,
                            w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                            (const int*)sorted->data, (const int*)off->data, q->data, (float*)qs->data, m);
        }
        return R4D_EMIT(stream, (nck_dot::dot_decode<768, 8, true>),
                        dim3(128, m.T), dim3(256), 0,
                        (const uint8_t*)aq->data, (const float*)as->data,
                        w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, q->data, (float*)qs->data, m);
    }
#endif
    const bool decode = m.T / m.topk <= 2;""",
        ),
    ),
)

# NCK23 step 6: on large prompt batches the wave pairs whose 32 rows of a tile are empty skip the products.
# Only the NemoChonk down projection (4096 to 768) from 1792 token rows; all other calls keep today's code.
PRE = FilePatch(
    path="libr3d/r3d_moe_gemm_mxfp4a8.hip",
    language="none",
    description="Nano gfx1100 prompt down projection: skip empty half tiles",
    edits=(
        edit(
            "pre-min-rows",
            "constexpr long long kDecMaxRows = 48;",
            """constexpr long long kDecMaxRows = 48;
constexpr long long kSkipMinTokens = 1792;   // token rows (T is routes); a loss at 1024 and below, none at 1536""",
        ),
        edit(
            "pre-template",
            "__global__ __launch_bounds__(kPThreads) void moe_mx_pre_kernel(",
            """template <bool kSkipEmptyHalf>
__global__ __launch_bounds__(kPThreads) void moe_mx_pre_kernel(""",
        ),
        edit(
            "pre-skip-begin",
            "        /* ---- compute: per 32-wide group, 2 k steps x 2 x 2 tiles, then the fold */\n",
            """if (!kSkipEmptyHalf || wm * 32 < re - rs) {
        /* ---- compute: per 32-wide group, 2 k steps x 2 x 2 tiles, then the fold */
""",
        ),
        edit(
            "pre-skip-end",
            "        }\n        __syncthreads();\n    }\n    /* ---- store the tile's rows",
            """}
        }
        __syncthreads();
    }
    /* ---- store the tile's rows""",
        ),
        edit(
            "pre-launch",
            "        moe_mx_pre_kernel<<<pgrid, pblk, 0, (hipStream_t)s>>>(",
            """auto pre = c.K == 4096 && c.N == 768 && c.T >= kSkipMinTokens * c.top_k ? moe_mx_pre_kernel<true> : moe_mx_pre_kernel<false>;
        pre<<<pgrid, pblk, 0, (hipStream_t)s>>>(""",
        ),
    ),
)

LATENT = plugin(
    "rad_block_latent_moe.h",
    edit("latent-ar", "const bool fuse_ar_ln = !ln_bf16 && g.world == 2 &&",
         "const bool fuse_ar_ln = !g.tp_owned && !ln_bf16 && g.world == 2 &&"),
)
WIDE = plugin(
    "rad_block_wide_resid.h",
    edit("wide-ar", "if (g.world == 2)", "if (!g.tp_owned && g.world == 2)"),
)
PATCHES = (MAIN, GDP, FFN, SDSA, MTP, LATENT, WIDE, PAGES, RESIDENT, EXPERT_SCHEMA, EXPERT_COUNT, DOT, PRE)
