"""rad0028 (VTP31): every rank verifies the same DFlash2 draft.

Each rank runs the DFlash2 selector itself. Its candidates are merged identically on every rank, but its transition
scores (`hp`) come from the rank's own drafter state. Card architectures round differently, so on a near tie a rank of
another architecture can select another token. The ranks then verify different drafts, accept different counts, and
their contexts drift apart: the step mixes partial sums of different tokens, and the drifted rank's attention reads
past the host's block table into its -1 padding (a GPU memory fault). VTP31 measured this at TP3 on two gfx1100 and
one gfx1201 with the int8 (w8a8) model: rank 2 disagreed with rank 0 on 166 rows, rank 1 never.

With more than one rank and a chain proposal, the selected tokens are all-gathered after the selector (and the coupled
walk, which may replace them), and the engine reads its proposal from the gathered buffer, whose first slice is rank
0's. Every rank then verifies and accepts rank 0's draft. The gather moves the tokens' bytes; the tokens buffer gets
rows enough for whole 16-byte words. A tree proposal (whose parents the engine reads too) is left as it was.
Source-pinned to radiance v1.17.0 (19d4e8fe), after rad0027.

Draft re-anchor for Radiance v2.5.0 (e96d7d3f): v2.5.0 hoisted the DFlash2 drafter wiring out of qwen35_fp8.cpp into
the shared `declare_dflash2_from_meta` (rad_block_dflash2.h), which four archs call (qwen35_fp8, gemma3, gemma4_bf16,
museglimmer). The old patch was qwen35-local, so the two moved edits (rcd-buf, rcd-prop) gain the new per-arch gate
`Dflash2MetaOpts.rank_consistent_drafts` (edit rcd-opt, default false; the other archs' graphs and pinned hashes stay
untouched) and qwen35 sets it unconditionally in its wrapper (edit rcd-q35), as the old code did for every variant
(the BF16 variant is new in v2.5.0 and never resolves a tree, which the rcd-prop expression covers). rcd-op re-anchors
to the struct line that carries the rerank/selector ops the old line sat beside, and rcd-arch-pin to v2.5.0's
two-rank w8a8 DFlash2 pin; the RCD-added hash constant is 0x0ull here by necessity (graph_hash is computed at test
run; the test prints it) and is documented in NOTES.md. Everything else is unchanged.
"""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, *, guard: str, why: str = "") -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=max(2, before.count("\n") + 1),
        rationale=why or "VTP31: every rank verifies rank 0's block draft",
    )


BLOCK = FilePatch(path="arch/common/rad_block_dflash2.h", language="none", description="VTP31 rank-consistent drafts",
                  edits=(
    _edit(
        "rcd-wire",
        """        rad_buf tokens = 0; /* [max_seqs, steps] i32  the draft; the engine reads it by name */
""",
        """        rad_buf tokens = 0; /* [max_seqs, steps] i32  the draft; the engine reads it by name */
        /* BC_VTP31_RCD_WIRE (rad0028): [world * tok_rows, steps] i32, every rank's `tokens` (of
         * tok_rows rows) gathered; rank 0's first. Declared by the plugin when there are ranks to
         * agree; the engine then proposes from it. */
        rad_buf tokg = 0;
        int64_t tok_rows = 0;
""",
        guard="BC_VTP31_RCD_WIRE",
    ),
    _edit(
        "rcd-op",
        "    rad_op op_hp = 0, op_sel = 0;\n",
        """    rad_op op_hp = 0, op_sel = 0;
    rad_op op_tgather = 0;                  /* BC_VTP31_RCD_OP (rad0028): every rank's draft */
""",
        guard="BC_VTP31_RCD_OP",
        why="VTP31: the gather op sits beside the selector ops the old line (op_drerank, gone in "
            "v2.5.0) sat beside; the rerank/selector work this patch couples to",
    ),
    _edit(
        "rcd-decl",
        """    /* The reads beside the all-reduces, after every weight they read is declared. */
""",
        """    /* BC_VTP31_RCD_DECL (rad0028): the selected tokens, all-gathered after every op that writes
     * them, so every rank can verify rank 0's draft. */
    if (w.tokg && !cfg.tree) {
        if (g.world <= 1 || w.tok_rows <= 0 || (w.tok_rows * cfg.steps()) % 4) return RAD_E_INVAL;
        op_tgather = rw(b, RAD_OP(b, "all_gather",
                           RAD_PARAMS(RAD_INT("world_size", g.world),
                                      RAD_INT("numel", w.tok_rows * cfg.steps()),
                                      RAD_STR("dtype", "f32")),
                           RAD_NOWEIGHTS),
                       {w.tokens}, {w.tokg});
        if (!op_tgather) return RAD_E_INVAL;
    }

    /* The reads beside the all-reduces, after every weight they read is declared. */
""",
        guard="BC_VTP31_RCD_DECL",
    ),
    _edit(
        "rcd-issue",
        """                    RAD_B(w.couple_state));
}
""",
        """                    RAD_B(w.couple_state));
    if (op_tgather) RAD_ISSUE(c, op_tgather, RAD_B(w.tokens), RAD_B(w.tokg)); /* BC_VTP31_RCD_ISSUE (rad0028) */
}
""",
        guard="BC_VTP31_RCD_ISSUE",
    ),
    _edit(
        "rcd-opt",
        "    bool*       tree         = nullptr;  /* in/out: requested tree mode, updated to df->cfg.tree */\n",
        """    bool*       tree         = nullptr;  /* in/out: requested tree mode, updated to df->cfg.tree */
    bool        rank_consistent_drafts = false; /* BC_VTP31_RCD_ENABLE (rad0028): every rank verifies rank 0's block draft */
""",
        guard="BC_VTP31_RCD_ENABLE",
        why="VTP31: the drafter wiring is shared by four archs in v2.5.0; the flag keeps the gather on the "
            "qwen35 drafters the old qwen35-local code covered and leaves the others' graphs and pins alone",
    ),
    _edit(
        "rcd-buf",
        """    dw.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, nodes});
""",
        """    /* BC_VTP31_RCD_BUF (rad0028): with ranks to agree, the tokens buffer holds whole 16-byte
     * words for the gather, and every rank's copy lands in `dflash_tokens_ranks`.
     * Preserve native proposal width; a resolved tree does not issue or read the gather.
     * A tree request that falls back to an equal-width chain still needs the gather. */
    const bool rcd = o.rank_consistent_drafts && dg.world > 1 && nodes == dc.steps();
    int64_t tok_rows = dg.max_seqs;
    while (rcd && (tok_rows * dc.steps()) % 4) ++tok_rows;
    dw.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {tok_rows, nodes});
    if (rcd) {
        dw.tok_rows = tok_rows;
        dw.tokg = decl_b(b, nm.f("dflash_tokens_ranks"), RAD_I32,
                         {(int64_t)dg.world * tok_rows, nodes});
        if (!dw.tokg) return RAD_E_INVAL;
    }
""",
        guard="BC_VTP31_RCD_BUF",
        why="VTP31: moved from qwen35_fp8.cpp with the v2.5.0 drafter hoist; gated to the qwen35 drafters "
            "the old code covered",
    ),
    _edit(
        "rcd-prop",
        """    RAD_ARCH_TRY(dflash_decl_drafter(b, "dflash2", ctx->max_spec, dc.block, dw.tokens, nodes,
""",
        """    RAD_ARCH_TRY(dflash_decl_drafter(b, "dflash2", ctx->max_spec, dc.block,
                                     /* BC_VTP31_RCD_PROP (rad0028): rank 0's draft, all-gathered */
                                     (!(o.tree && *o.tree) && dw.tokg) ? dw.tokg : dw.tokens, nodes,
""",
        guard="BC_VTP31_RCD_PROP",
        why="VTP31: the proposal is a dflash_decl_drafter argument in v2.5.0 (was drf.proposal in "
            "qwen35_fp8.cpp); the resolved tree, written back to *o.tree above, leaves tree proposals as they were",
    ),
))

PLUGIN = FilePatch(path="arch/qwen35_fp8/qwen35_fp8.cpp", language="none", description="VTP31 rank-consistent drafts",
                   edits=(
    _edit(
        "rcd-q35",
        """    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, m.g, o, &m.df, &m.dfw, &m.kv_draft));
""",
        """    o.rank_consistent_drafts = true;  /* BC_VTP31_RCD_Q35 (rad0028): every rank verifies rank 0's block draft */
    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, m.g, o, &m.df, &m.dfw, &m.kv_draft));
""",
        guard="BC_VTP31_RCD_Q35",
        why="VTP31: set for every qwen35 variant, as the old qwen35-local code was active for every variant; "
            "v2.5.0's new BF16 variant never resolves a tree, which the rcd-prop expression already covers",
    ),
))

ARCH_TEST = FilePatch(path="tests/arch_test.cpp", language="none", description="VTP31 pinned graph with the draft gather",
                      edits=(
    _edit(
        "rcd-arch-pin",
        """            nullptr, 7, { "ar_rmsnorm_quant_fp8" }, 0x8a1ca0867e3046c7ull);
""",
        """            nullptr, 7, { "ar_rmsnorm_quant_fp8" }, 0x0ull); /* BC_VTP31_RCD_PIN (rad0028): set to the hash the arch test prints */
""",
        guard="BC_VTP31_RCD_PIN",
        why="VTP31 pin: the rank-0 draft gather adds ops to the two-rank DFlash2 graph, so upstream's pinned "
            "graph hash moves with it; the constant is 0x0ull in this draft because graph_hash (arch_fakes.h) "
            "runs at test time -- the failing check prints the value to record (see NOTES.md)",
    ),
))

PATCHES = (BLOCK, PLUGIN, ARCH_TEST)
