"""Use canonical, tile-aligned vocabulary spans for the tensor-parallel draft head."""
import re

from bigcherry.patcher import Edit, FilePatch


def replace(key, old, new, rationale):
    return Edit(
        id=f"rsc69-{key}",
        mode="replace",
        anchor=re.escape(old).replace(r"\ ", " "),
        text=new,
        guard=re.escape(new),
        expect_matches=1,
        max_span_lines=old.count("\n") + 1,
        rationale=rationale,
    )


VOCAB = FilePatch(
    path="arch/common/rad_arch.h",
    language="none",
    description="Draft-head sharding on canonical whole packed tiles",
    edits=(
        replace(
            "vocab-note",
            """ * Requires an even split in multiples of 16: the packed w2a8 layout is tile-major at 16 output
 * rows a block, so an unaligned share splits a block across ranks, and the candidate merge's
 * global ids are `rank * n_vocab + local`, true only for a contiguous equal split. */""",
            """ * The packed w2a8 layout stores 16 output rows per tile. Each rank must own one or more
 * whole tiles. The candidate merge carries global IDs derived from the vocabulary offset. */""",
            "Update the packed draft-head layout contract at its declaration.",
        ),
        Edit(
            id="rsc69-vocab-head",
            mode="replace",
            anchor=(
                r"^    if \(g\.world > 1 && g\.tp_owned\)\n"
                r"(?:[^\n]*\n){5}"
                r"           g\.vocab_off == \(int64_t\)g\.rank \* g\.n_vocab;\n\}"
            ),
            guard=re.escape("inline bool vocab_head_uneven(const Geom& g)"),
            expect_matches=1,
            max_span_lines=8,
            rationale="long-anchor: replace the paired old predicates with one rule for all ranks.",
            text="""    if (g.world <= 1 || g.rank < 0 || g.rank >= g.world || g.n_vocab_all <= 0)
        return false;
    constexpr int64_t rows_per_tile = 16;
    const int64_t stride = vocab_per_rank(g.n_vocab_all, g.world);
    const int64_t last = shard_extent(g.n_vocab_all, g.world, g.world - 1);
    // Decide whether the split can run collectively before validating the local span.
    if (stride % rows_per_tile || last <= 0 || last % rows_per_tile)
        return false;
    return g.vocab_off == shard_begin(g.n_vocab_all, g.world, g.rank) &&
           g.n_vocab == shard_extent(g.n_vocab_all, g.world, g.rank);
}
inline bool vocab_head_uneven(const Geom& g) {
    return g.world > 1 && g.n_vocab_all % g.world != 0;
}""",
        ),
    ),
)

DFLASH1 = FilePatch(
    path="arch/common/rad_block_dflash1.h",
    language="none",
    description="Bind the DFlash1 codes and scales to their vocabulary span",
    edits=(
        replace(
            "dflash1-span",
            """        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f("%s.draft_head.scale", pfx),
                                           head_rows(g), E, dh_split, grp_model()));
    } else if (is_f32 && !w_head && ck_head) {""",
            """        RAD_ARCH_TRY(dhead.declare_weights(b, dhn, nm.f("%s.draft_head.scale", pfx),
                                           head_rows(g), E, dh_split, grp_model()));
        if (sharded && vocab_head_uneven(g)) {
            const int64_t end = g.vocab_off + g.n_vocab;
            RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dh, g.vocab_off, end));
            RAD_ARCH_TRY(rad_weight_shard_span(b, dhead.w_dhs, g.vocab_off, end));
        }
    } else if (is_f32 && !w_head && ck_head) {""",
            "The Q2 branch has both views; its non-Q2 neighbor identifies the insertion site.",
        ),
        replace(
            "dflash1-even-gather",
            """    if (!op_dlogbf) return RAD_E_INVAL;
    if (sharded) {""",
            """    if (!op_dlogbf) return RAD_E_INVAL;
    if (sharded && !vocab_head_uneven(g)) {""",
            "Unequal shards use the existing fixed-size candidate-pair gather.",
        ),
        replace(
            "dflash1-even-gather-buffer",
            """            if (sharded)
                w.dlog_all = decl_b(b, nm.f("df_dlog_all"), RAD_BF16, {srows, g.n_vocab_all});""",
            """            if (sharded && !vocab_head_uneven(g))
                w.dlog_all = decl_b(b, nm.f("df_dlog_all"), RAD_BF16, {srows, g.n_vocab_all});""",
            "Allocate the gathered-logit buffer only for the even-width collective.",
        ),
        replace(
            "dspark-even-gather-buffer",
            """        if (sharded)
            dw.dlog_all = decl_b(b, nm.f("ds_dlog_all"), RAD_BF16, {sr, dg.n_vocab_all});""",
            """        if (sharded && !vocab_head_uneven(dg))
            dw.dlog_all = decl_b(b, nm.f("ds_dlog_all"), RAD_BF16, {sr, dg.n_vocab_all});""",
            "Match the gathered-logit buffer to the even-width collective in the metadata path.",
        ),
    ),
)

DFLASH2 = FilePatch(
    path="arch/common/rad_block_dflash2.h",
    language="none",
    description="Bind unequal DFlash2 vocabulary shards and report missing exact rescoring",
    edits=(
        replace(
            "dflash2-span",
            "        if (dh_shard && g.tp_owned) {",
            "        if (dh_shard && (g.tp_owned || vocab_head_uneven(g))) {",
            "Reuse the existing explicit codes and scale spans when the default equal split would be wrong.",
        ),
        replace(
            "dflash2-log",
            """    if (o.on_wire) RAD_ARCH_TRY(o.on_wire(b, dg, qr, sr, *df, dw, o.on_wire_ctx));
    dw.dlog    = decl_b""",
            """    if (o.on_wire) RAD_ARCH_TRY(o.on_wire(b, dg, qr, sr, *df, dw, o.on_wire_ctx));
    if (dg.rank == 0 && !dc.lili && !df->w_lm && !df->w_thead) {
        static const bool noted = [] {
            std::fprintf(stderr, "radiance: DFlash2 uses the coarse draft head without exact candidate rescoring\\n");
            return true;
        }();
        (void)noted;
    }
    dw.dlog    = decl_b""",
            "Report the selected draft-head mode once after the optional model wiring chooses the head.",
        ),
    ),
)

QWEN_MTP = FilePatch(
    path="arch/qwen4exp_fp8/rad_block_mtp_hc.h",
    language="none",
    description="Use the same packed vocabulary split for the MTP head",
    edits=(
        Edit(
            id="rsc69-mtp-hc-predicate",
            mode="replace",
            anchor=(
                r"^    static bool head_sharded\(const Geom& g\) \{\n"
                r"        if \(vocab_head_sharded\(g\)\) return true;\n"
                r"(?:[^\n]*\n){9}        return true;\n    \}"
            ),
            text="    static bool head_sharded(const Geom& g) { return vocab_head_sharded(g); }",
            guard=re.escape("    static bool head_sharded(const Geom& g) { return vocab_head_sharded(g); }"),
            expect_matches=1,
            max_span_lines=13,
            rationale="long-anchor: replace the complete model-specific exception with the shared eligibility predicate.",
        ),
        replace(
            "mtp-hc-span",
            """        if (dh_shard && g.world == 6) {
            /* TP6's ragged vocabulary shards: this rank's rows of the draft head. */""",
            """        if (dh_shard && (g.world == 6 || vocab_head_uneven(g))) {
            /* The codes and scales follow the same explicit vocabulary span. */""",
            "Preserve the existing six-rank spans and extend them to other unequal splits.",
        ),
    ),
)

MISTRAL_MTP = FilePatch(
    path="arch/mistrallarge5/rad_block_ml5_mtp.h",
    language="none",
    description="Bind unequal spans on the Mistral MTP Q2 head",
    edits=(
        replace(
            "mtp-ml5-span",
            "            if (g.tp_owned && dh_shard) {",
            "            if (dh_shard && (g.tp_owned || vocab_head_uneven(g))) {",
            "Keep the model's existing explicit Q2 spans and cover the newly eligible unequal split.",
        ),
    ),
)

REF_TEST = FilePatch(
    path="tests/bc_rad0153_draft_vocab_ref_test.inc",
    language="none",
    create=True,
    description="Compare tied candidate IDs across unequal vocabulary shards",
    edits=(
        Edit(
            id="rsc69-ragged-top-r-test",
            anchor=r"\A",
            mode="insert_after",
            guard=re.escape("TEST(row_topk_merge_matches_ties_across_unequal_shards)"),
            expect_matches=1,
            max_span_lines=1,
            rationale="The owned reference test exercises the reduction with three unequal candidate sources.",
            text="""TEST(row_topk_merge_matches_ties_across_unequal_shards) {
    constexpr int R = 4, N = 272, W = 3;
    const int widths[W] = {128, 128, 16};
    std::vector<float> row(N, -1.0f);
    for (int id : {17, 128, 130, 256, 271}) row[id] = 9.0f;
    T dense(RAD_F32, {1, N}); dense.f(row);
    T dense_ids(RAD_I32, {1, R}), dense_values(RAD_F32, {1, R});
    CHECK_OK(run("row_topk", A().t(dense).t(dense_ids).t(dense_values).tnull()
                 .i("M", 1).i("N", N).i("R", R).s("dtype", "f32")));
    T gathered(RAD_F32, {1, W * R * 2});
    int off = 0;
    for (int rank = 0; rank < W; ++rank) {
        T shard(RAD_F32, {1, widths[rank]});
        shard.f(std::vector<float>(row.begin() + off, row.begin() + off + widths[rank]));
        T ids(RAD_I32, {1, R}), values(RAD_F32, {1, R}), pairs(RAD_F32, {1, R * 2});
        CHECK_OK(run("row_topk", A().t(shard).t(ids).t(values).t(pairs)
                     .i("M", 1).i("N", widths[rank]).i("R", R).i("vocab_off", off).s("dtype", "f32")));
        std::memcpy((float*)gathered.t.data + rank * R * 2, pairs.t.data, R * 2 * sizeof(float));
        off += widths[rank];
    }
    CHECK_EQ(off, N);
    T merged_ids(RAD_I32, {1, R}), merged_values(RAD_F32, {1, R});
    CHECK_OK(run("row_topk_merge", A().t(gathered).t(merged_ids).t(merged_values)
                 .i("M", 1).i("R", R).i("world_size", W).s("dtype", "f32")));
    const int32_t expected[R] = {17, 128, 130, 256};
    for (int i = 0; i < R; ++i) {
        CHECK_EQ(dense_ids.iat(i), expected[i]);
        CHECK_EQ(merged_ids.iat(i), dense_ids.iat(i));
        CHECK_EQ(merged_values.at(i), dense_values.at(i));
    }
}
""",
        ),
    ),
)

REF_TEST_INCLUDE = FilePatch(
    path="tests/ref_test.cpp",
    language="none",
    description="Register the owned RSC69 reference test",
    edits=(
        Edit(
            id="rsc69-ref-test-include",
            anchor=r"\Z",
            mode="insert_after",
            guard=re.escape('#include "bc_rad0153_draft_vocab_ref_test.inc"'),
            expect_matches=1,
            max_span_lines=1,
            rationale="Append the owned test after the upstream test helpers.",
            text='\n#include "bc_rad0153_draft_vocab_ref_test.inc"\n',
        ),
    ),
)

PATCHES = [VOCAB, DFLASH1, DFLASH2, QWEN_MTP, MISTRAL_MTP, REF_TEST, REF_TEST_INCLUDE]
