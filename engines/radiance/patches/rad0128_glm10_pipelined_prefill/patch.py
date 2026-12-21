"""GLM10: two-piece Muse Glimmer prefill, including the embedding collective.

The serial trunk and the encoder/drafter dispatch remain intact. The pipeline
uses the existing configuration, exact collectives, NormQuant::step_plain and
the upstream two-lane schedule. Payloads are package-owned source fragments;
all upstream changes are fail-closed anchored edits.
"""
from __future__ import annotations

import re
from pathlib import Path

from bigcherry.patcher import Edit, FilePatch

PACKAGE = Path(__file__).resolve().parent


def _edit(edit_id: str, before: str, after: str) -> Edit:
    return Edit(
        id=edit_id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(after),
        expect_matches=1,
        max_span_lines=max(2, before.count("\n") + 1),
        rationale="GLM10: replace the complete anchored construct; upstream drift fails closed",
    )


_STATE = r"""
    /* BC_GLM10: two-piece prefill state; pinned integers are immutable for pass replay. */
    bool pipe_on = false, pipe_noted = false, pipe_serial_noted = false;
    int64_t pipe_min_rows = 0;
    rad_op op_embed_ar_ov = 0;
    rad_buf b_pipe_cu = 0, b_pipe_used[2] = {};
    rad_op op_pipe_used[2] = {};
    int32_t* pipe_tbl = nullptr;
"""

_DECLARE = r"""
    /* BC_GLM10: the existing pipeline options select the rotated-int8 trunk.
     * Calibration keeps the serial graph. Only an exact wire can preserve the
     * serial reduction when its message is split into pieces. */
    {
        m.pipe_min_rows = ctx->pipelined_prefill_min_rows > 0
                            ? ctx->pipelined_prefill_min_rows : kPipeMinRows;
        const bool want = ctx->pipelined_prefill == BC_PIPE_OFF ? false
                        : ctx->pipelined_prefill == BC_PIPE_ON ? g.world >= 2
                        : (g.world == 2 || (g.world == 3 && g.tp_owned));
        m.pipe_on = want && g.wire_exact && g.n_layer > 0 &&
                    g.max_tok >= m.pipe_min_rows && m.rotated_i8 && m.a_h.q8_fed &&
                    !m.calib.on && rad_op_declared(b, "kv_len_trim");
    }
    if (m.pipe_on) {
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.cq()));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.cs()));
        m.op_embed_ar_ov = decl_all_reduce_overlap(b, g, m.b_x, 1);
        m.b_pipe_cu = decl_b(b, nm.f("pipe_cu"), RAD_I32, {g.max_seqs + 2});
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_pipe_cu));
        for (int i = 0; i < 2; ++i) {
            m.b_pipe_used[i] = decl_b(b, nm.f("pipe_used_%d", i), RAD_I32, {g.max_seqs});
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_pipe_used[i]));
            m.op_pipe_used[i] = rw(b, RAD_OP(b, "kv_len_trim",
                                        RAD_PARAMS(RAD_RANGE("trim", 1, g.max_tok),
                                                   RAD_INT("max_seqs", g.max_seqs)),
                                        RAD_NOWEIGHTS),
                                   {}, {m.b_pipe_used[i]});
        }
    }
"""

_DISPATCH = r"""
    {   /* BC_GLM10_DISPATCH */
        PipeStep s{};
        bool failed = false;
        if (pipe_ready(c, batch, m, &s, &failed)) {
            step_pipelined(c, batch, m, s);
            return;
        }
        if (failed) return;
    }
"""

PLUGIN = FilePatch(
    path="arch/museglimmer/museglimmer.cpp",
    language="none",
    description="GLM10: declare and dispatch the Muse Glimmer prefill pipeline",
    edits=(
        _edit(
            "glm10-layer",
            "    int cs_in = -1, cs_o = -1, cs_mlp = -1, cs_down = -1;\n",
            "    int cs_in = -1, cs_o = -1, cs_mlp = -1, cs_down = -1;\n"
            "    rad_op op_ar_ov = 0, op_far_ov = 0; /* BC_GLM10_LAYER */\n",
        ),
        _edit(
            "glm10-state",
            "    int       cs_head = -1;\n",
            "    int       cs_head = -1;\n" + _STATE,
        ),
        _edit(
            "glm10-defaults",
            "static Model g_model[MAX_SLOTS];\n",
            "/* BC_GLM10_DEFAULTS: qwen35's existing floor and compute bands. */\n"
            "static const int64_t kPipeMinRows = 1024;\n"
            "static int64_t pipe_rows(int64_t T) { return ((T + 1) / 2 + 63) / 64 * 64; }\n\n"
            "static Model g_model[MAX_SLOTS];\n",
        ),
        _edit(
            "glm10-free",
            "    Model& m = g_model[rad_build_slot(ctx)];\n    m = Model{};\n",
            "    Model& m = g_model[rad_build_slot(ctx)];\n"
            "    if (m.pipe_tbl) rad_dev_free(m.pipe_tbl, RAD_MEM_HOST_PINNED); /* BC_GLM10_FREE */\n"
            "    m = Model{};\n",
        ),
        _edit(
            "glm10-packed-gqa",
            r"""    if (packed && (ctx->kv_layout != RAD_KVQ_B16I8 || g.head_dim != 128 || g.gqa() != 16)) {   /* only gqa-16 rows exist */
        fprintf(stderr, "radiance: museglimmer: the packed cache is bf16_i8 at head_dim 128 with 16 queries a KV head on each rank\n");
""",
            r"""    if (packed && (ctx->kv_layout != RAD_KVQ_B16I8 || g.head_dim != 128 ||
                   (g.gqa() != 8 && g.gqa() != 16))) { /* BC_GLM10_PACKED_GQA */
        fprintf(stderr, "radiance: museglimmer: the packed cache is bf16_i8 at head_dim 128 with 8 or 16 queries a KV head on each rank\n");
""",
        ),
        _edit(
            "glm10-window-begin",
            "                    {}, {m.b_x});\n    if (g.world > 1)\n",
            "                    {}, {m.b_x});\n"
            "    RAD_ARCH_TRY(rad_lane1_window_begin(b)); /* BC_GLM10_WINDOW_BEGIN */\n"
            "    if (g.world > 1)\n",
        ),
        _edit(
            "glm10-declare",
            "        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);\n",
            "        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);\n" + _DECLARE,
        ),
        _edit(
            "glm10-attn-reduce",
            "            lay.op_ar = decl_all_reduce(b, g, m.b_h);\n",
            "            lay.op_ar = decl_all_reduce(b, g, m.b_h);\n"
            "        if (m.pipe_on)\n"
            "            lay.op_ar_ov = decl_all_reduce_overlap(b, g, m.b_h, 1); /* BC_GLM10_ATTN_AR */\n",
        ),
        _edit(
            "glm10-ffn-reduce",
            "            lay.op_far = decl_all_reduce(b, g, m.b_h);\n",
            "            lay.op_far = decl_all_reduce(b, g, m.b_h);\n"
            "        if (m.pipe_on)\n"
            "            lay.op_far_ov = decl_all_reduce_overlap(b, g, m.b_h, 1); /* BC_GLM10_FFN_AR */\n",
        ),
        _edit(
            "glm10-window-end",
            '    m.op_gather = rw(b, RAD_OP(b, "gather_rows",\n',
            "    RAD_ARCH_TRY(rad_lane1_window_end(b)); /* BC_GLM10_WINDOW_END */\n\n"
            '    m.op_gather = rw(b, RAD_OP(b, "gather_rows",\n',
        ),
        _edit(
            "glm10-include",
            "static void step(RadCtx* c, const RadBatch* batch) {\n",
            '#include "rad_museglimmer_pipeline.h" /* BC_GLM10_PIPELINE */\n\n'
            "static void step(RadCtx* c, const RadBatch* batch) {\n",
        ),
        _edit(
            "glm10-dispatch",
            "\n    RAD_ISSUE(c, m.op_embed,\n",
            "\n" + _DISPATCH + "\n    RAD_ISSUE(c, m.op_embed,\n",
        ),
    ),
)

PIPELINE = FilePatch(
    path="arch/museglimmer/rad_museglimmer_pipeline.h",
    language="none",
    description="GLM10: the two-piece prefill implementation",
    create=True,
    edits=(
        Edit(
            id="glm10-pipeline-file",
            anchor=r"\A",
            mode="replace",
            text=(PACKAGE / "pipeline.h").read_text(encoding="utf-8"),
            guard="BC_GLM10_PIPELINE_IMPLEMENTATION",
            expect_matches=1,
            max_span_lines=1,
            rationale="GLM10: create the package-owned implementation; refuse an upstream collision",
        ),
    ),
)

TESTS = FilePatch(
    path="tests/museglimmer_test.cpp",
    language="none",
    description="GLM10: pipeline scheduling and cache bindings on arch fakes",
    edits=(
        _edit(
            "glm10-tests",
            "RAD_TEST_MAIN()",
            (PACKAGE / "pipeline_test.inc").read_text(encoding="utf-8")
            + "\nRAD_TEST_MAIN()",
        ),
    ),
)

PATCHES = (PIPELINE, PLUGIN, TESTS)
