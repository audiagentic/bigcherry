"""Score the sparse-attention table in windows, so that it costs 256 rows and not a whole step (RSC48)."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, before, after, guard):
    return Edit(id=key, mode="replace", anchor=re.escape(before), text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale="long-anchor: the shortest whole lines unique in the file around the changed rule, "
                          "so an upstream change to it is seen")


STEP = FilePatch(path="arch/qwen4exp_fp8/qwen4exp_fp8.cpp", language="none",
    description='a score table of 256 rows, its window bounds, and no recording of a wide history pass', edits=(
    edit('qsa-windows-step-1',
         '    int32_t*  pipe_cu_h = nullptr;\n'
         '    bool      pipe_cu_tried = false;\n'
         '\n'
         '    std::vector<Layer> layers;\n',
         '    int32_t*  pipe_cu_h = nullptr;\n'
         '    bool      pipe_cu_tried = false;\n'
         "    /* The window bounds of the indexer's score plane (qsa_bounds): pair r = {0, r ? r : plane_rows}, copied each step\n"
         '     * that needs windows from the pinned table into a transient of its own, so a recorded pass can replay the copy. */\n'
         '    rad_buf   b_qsa_cu = 0;\n'
         '    int32_t*  qsa_cu_h = nullptr;\n'
         '    bool      qsa_cu_tried = false;\n'
         '\n'
         '    std::vector<Layer> layers;\n',
         "    /* The window bounds of the indexer's score plane (qsa_bounds): pair r = {0, r ? r : plane_rows}, copied each step"),
    edit('qsa-windows-step-2',
         "     * pin. The copy is read only by a step's memcpys, and no step runs across a declare. */\n"
         '    if (m.pipe_cu_h) rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);\n'
         '    m = Model{};\n'
         '    m.nm = Names(ctx->scope ? ctx->scope : "");\n',
         "     * pin. The copy is read only by a step's memcpys, and no step runs across a declare. */\n"
         '    if (m.pipe_cu_h) rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);\n'
         '    if (m.qsa_cu_h) rad_dev_free(m.qsa_cu_h, RAD_MEM_HOST_PINNED);\n'
         '    m = Model{};\n'
         '    m.nm = Names(ctx->scope ? ctx->scope : "");\n',
         '    if (m.qsa_cu_h) rad_dev_free(m.qsa_cu_h, RAD_MEM_HOST_PINNED);'),
    edit('qsa-windows-step-3',
         '                                 : decl_b(b, nm.f("qsa_bpos"), RAD_I32, { wk });\n'
         '        m.qsaw.nc    = decl_b(b, nm.f("qsa_nc"),    RAD_I32, { g.max_seqs });\n'
         '        /* A pass tall under a span whose shared steps fit in a pass (RadBuildCtx::\n'
         '         * max_mixed_tok): a wider step is one sequence and scores and selects in windows of a\n'
         '         * pass (QsaIndexer::step, with the bounds in b_pipe_cu). The plane is the largest buffer\n'
         '         * the span would otherwise grow, max_ctx / ratio floats a query row (512 MiB more at 4096\n'
         '         * rows and 256K of context). */\n'
         '        const int64_t qsa_rows = (m.span_on && ctx->max_mixed_tok <= m.piece_rows)\n'
         '                                     ? m.piece_rows : g.max_tok;\n'
         '        m.qsacfg.plane_rows = qsa_rows < g.max_tok ? qsa_rows : 0;\n'
         '        /* One row per query, not per sequence (arch/common/rad_qsa.h). The score plane is the\n'
         '         * only buffer whose size is the product of two deployment bounds, so an oversized one is\n',
         '                                 : decl_b(b, nm.f("qsa_bpos"), RAD_I32, { wk });\n'
         '        m.qsaw.nc    = decl_b(b, nm.f("qsa_nc"),    RAD_I32, { g.max_seqs });\n'
         '        /* A window of rows tall, never fewer than a full decode step (replies and verification stay one launch): a wider\n'
         '         * step is scored and selected in windows that do not cross sequences (QsaIndexer::step, with the bounds in\n'
         '         * b_qsa_cu). The plane costs max_ctx / ratio floats a row, 1 MiB a row at 1M tokens of context. */\n'
         '        constexpr int64_t kQsaWindow = 256;\n'
         '        const int64_t dec_rows = ((int64_t)g.max_seqs * (1 + g.max_spec) + 3) / 4 * 4;\n'
         '        const int64_t qsa_rows = std::min<int64_t>(std::max(kQsaWindow, dec_rows), g.max_tok);\n'
         '        m.qsacfg.plane_rows = qsa_rows < g.max_tok ? qsa_rows : 0;\n'
         '        /* Declared at every size of the work buffer, so that all declares hold the same buffers. */\n'
         '        m.b_qsa_cu = decl_b(b, nm.f("qsa_cu"), RAD_I32, {2 * qsa_rows});\n'
         '        if (!m.b_qsa_cu) return RAD_E_INVAL;\n'
         '        /* One row per query, not per sequence (arch/common/rad_qsa.h). The score plane is the\n'
         '         * only buffer whose size is the product of two deployment bounds, so an oversized one is\n',
         '        /* A window of rows tall, never fewer than a full decode step (replies and verification stay one launch): a wider'),
    edit('qsa-windows-step-4',
         '}\n'
         '\n'
         "/* The DFlash2 taps of target layer `li`: called once layer li + 1's HC read has left its normed\n"
         " * block input in `a_x.x`, it copies those rows into the tap's column slice (Model::op_tap). */\n",
         '}\n'
         '\n'
         "/* The indexer's window bounds for this step (QsaIndexer::step): null where the step fits the score plane and is one\n"
         ' * launch with its own cu_seqlens, or where the copy could not be made (step() then fails the step). */\n'
         'static const int32_t* qsa_bounds(RadCtx* c, const RadBatch* batch, Model& m) {\n'
         '    const int64_t pr = m.qsacfg.plane_rows;\n'
         '    if (!pr || !m.b_qsa_cu || batch->n_tok <= pr) return nullptr;\n'
         '    if (!m.qsa_cu_tried) {\n'
         '        m.qsa_cu_tried = true;\n'
         '        m.qsa_cu_h = (int32_t*)rad_dev_alloc((size_t)(2 * pr) * sizeof(int32_t), RAD_MEM_HOST_PINNED);\n'
         '        if (m.qsa_cu_h) {\n'
         '            for (int64_t r = 0; r < pr; ++r) {\n'
         '                m.qsa_cu_h[2 * r + 0] = 0;\n'
         '                m.qsa_cu_h[2 * r + 1] = (int32_t)(r > 0 ? r : pr);\n'
         '            }\n'
         '        } else if (m.g.rank == 0) {\n'
         '            fprintf(stderr, "radiance: qwen4exp: no pinned host memory for the score windows; a step wider than "\n'
         '                            "the score plane cannot run\\n");\n'
         '        }\n'
         '    }\n'
         '    int32_t* d = (int32_t*)rad_buf_ptr(c, m.b_qsa_cu);\n'
         '    if (!m.qsa_cu_h || !d ||\n'
         '        rad_memcpy_async(d, m.qsa_cu_h, (size_t)(2 * pr) * sizeof(int32_t), rad_stream(c)) != RAD_OK)\n'
         '        return nullptr;\n'
         '    return d;\n'
         '}\n'
         '\n'
         "/* The DFlash2 taps of target layer `li`: called once layer li + 1's HC read has left its normed\n"
         " * block input in `a_x.x`, it copies those rows into the tap's column slice (Model::op_tap). */\n",
         "/* The indexer's window bounds for this step (QsaIndexer::step): null where the step fits the score plane and is one"),
    edit('qsa-windows-step-5',
         '}\n'
         '\n'
         'static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* pcu) {\n'
         '    const Geom& g = m.g;\n'
         '    const int64_t T = batch->n_tok, R = m.piece_rows;\n',
         '}\n'
         '\n'
         'static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* pcu, const int32_t* qcu) {\n'
         '    const Geom& g = m.g;\n'
         '    const int64_t T = batch->n_tok, R = m.piece_rows;\n',
         'static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* pcu, const int32_t* qcu) {'),
    edit('qsa-windows-step-6',
         '        pc.rows = R; pc.done = mix_ar_piece; pc.u = &ms; pc.cu = gcu;\n'
         '        if (l.full) {\n'
         '            l.qsa.step(c, l.attn.w.h, batch, pcu, l.attn.qsa_use(batch), qsa_first);\n'
         '            if (l.qsa.on()) qsa_first = false;\n'
         '            l.attn.step(c, batch, false, &pc);\n',
         '        pc.rows = R; pc.done = mix_ar_piece; pc.u = &ms; pc.cu = gcu;\n'
         '        if (l.full) {\n'
         '            l.qsa.step(c, l.attn.w.h, batch, qcu, l.attn.qsa_use(batch), qsa_first);\n'
         '            if (l.qsa.on()) qsa_first = false;\n'
         '            l.attn.step(c, batch, false, &pc);\n',
         '            l.qsa.step(c, l.attn.w.h, batch, qcu, l.attn.qsa_use(batch), qsa_first);'),
    edit('qsa-windows-step-7',
         '/* The trunk one stream at a time over the whole step: every step a span of 1 makes, and every\n'
         " * other where step_pipelined's conditions do not hold. */\n"
         'static void step_serial(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* pcu) {\n'
         '    const Geom& g = m.g;\n'
         '    const int64_t T = batch->n_tok;\n',
         '/* The trunk one stream at a time over the whole step: every step a span of 1 makes, and every\n'
         " * other where step_pipelined's conditions do not hold. */\n"
         'static void step_serial(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* qcu) {\n'
         '    const Geom& g = m.g;\n'
         '    const int64_t T = batch->n_tok;\n',
         'static void step_serial(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* qcu) {'),
    edit('qsa-windows-step-8',
         '                sd.flush();\n'
         '            } else {\n'
         '                l.qsa.step(c, l.attn.w.h, batch, pcu, use, qsa_first);\n'
         '                l.attn.step(c, batch);\n'
         '            }\n',
         '                sd.flush();\n'
         '            } else {\n'
         '                l.qsa.step(c, l.attn.w.h, batch, qcu, use, qsa_first);\n'
         '                l.attn.step(c, batch);\n'
         '            }\n',
         '                l.qsa.step(c, l.attn.w.h, batch, qcu, use, qsa_first);'),
    edit('qsa-windows-step-9',
         '         * hashed ahead of the head, fetched once the whole pass is issued (PleLayer::hint_ids). */\n'
         '        if (m.ple_layer >= 0) m.ple.hint_ids(c, batch);\n'
         '        m.mtp.qsa_win_cu = pipe_bounds(c, batch, m);\n'
         '        m.mtp.step(c, batch);\n'
         '        if (m.ple_layer >= 0) m.ple.hint_fetch(c, batch);\n'
         '        return;\n'
         '    }\n'
         '\n'
         '    const int32_t* pcu = pipe_bounds(c, batch, m);\n'
         '    const bool pid_serial =\n'
         '        m.cvec_has_pid && (batch->phase != RAD_PHASE_PREFILL || batch->n_tok_decode > 0 ||\n'
         '                           (batch->control_vector & 3) != 0);\n'
         '    if (pipelined(m, T) && !pid_serial) step_pipelined(c, batch, m, pcu);\n'
         '    else                                step_serial(c, batch, m, pcu);\n'
         '\n'
         '    /* On a trunk step, output_hc is row-independent and nothing after it reads `a_x.x` unless a\n',
         '         * hashed ahead of the head, fetched once the whole pass is issued (PleLayer::hint_ids). */\n'
         '        if (m.ple_layer >= 0) m.ple.hint_ids(c, batch);\n'
         '        m.mtp.qsa_win_cu = qsa_bounds(c, batch, m);\n'
         '        m.mtp.step(c, batch);\n'
         '        if (m.ple_layer >= 0) m.ple.hint_fetch(c, batch);\n'
         '        return;\n'
         '    }\n'
         '\n'
         '    const int32_t* pcu = pipe_bounds(c, batch, m);\n'
         '    const int32_t* qcu = qsa_bounds(c, batch, m);\n'
         '    const bool pid_serial =\n'
         '        m.cvec_has_pid && (batch->phase != RAD_PHASE_PREFILL || batch->n_tok_decode > 0 ||\n'
         '                           (batch->control_vector & 3) != 0);\n'
         '    if (pipelined(m, T) && !pid_serial) step_pipelined(c, batch, m, pcu, qcu);\n'
         '    else                                step_serial(c, batch, m, qcu);\n'
         '\n'
         '    /* On a trunk step, output_hc is row-independent and nothing after it reads `a_x.x` unless a\n',
         '        m.mtp.qsa_win_cu = qsa_bounds(c, batch, m);'),
    edit('qsa-windows-step-10',
         "     * step's keyed context bound (RadArgs::kv_used_max_h), never the live maximum, so the core's\n"
         '     * key holds its geometry. */\n'
         '    if (batch->phase == RAD_PHASE_DECODE) return 1 | sel;\n'
         '    /* Mixed batches split the query rows into decode and prefill subsets before attention, which\n',
         "     * step's keyed context bound (RadArgs::kv_used_max_h), never the live maximum, so the core's\n"
         '     * key holds its geometry. */\n'
         "    /* A drafter's history pass is marked decode but can hold several sequences and more rows than the score plane: its\n"
         "     * windows follow each sequence's bounds, which the core keys only for prompt and mixed steps, so it is not recorded. */\n"
         '    if (batch->phase == RAD_PHASE_DECODE && batch->n_seq > 1 && m.qsacfg.plane_rows > 0 &&\n'
         '        batch->n_tok > m.qsacfg.plane_rows) return 0;\n'
         '    if (batch->phase == RAD_PHASE_DECODE) return 1 | sel;\n'
         '    /* Mixed batches split the query rows into decode and prefill subsets before attention, which\n',
         "    /* A drafter's history pass is marked decode but can hold several sequences and more rows than the score plane: its"),
))


MTP = FilePatch(path="arch/qwen4exp_fp8/rad_block_mtp_hc.h", language="none",
    description='comment: where the window bounds come from', edits=(
    edit('qsa-windows-mtp-1',
         '    AttnGatedQ attn{};\n'
         '    QsaIndexer   qsa{};\n'
         "    /* The indexer's window bounds for a pass wider than its score plane (QsaIndexer::step), set by\n"
         '     * the caller before step(); null where no pass is. */\n'
         '    const int32_t* qsa_win_cu = nullptr;\n',
         '    AttnGatedQ attn{};\n'
         '    QsaIndexer   qsa{};\n'
         "    /* The indexer's window bounds for a pass wider than its score plane (qsa_bounds, QsaIndexer::step), set by\n"
         '     * the caller before step(); null where no pass is. */\n'
         '    const int32_t* qsa_win_cu = nullptr;\n',
         "    /* The indexer's window bounds for a pass wider than its score plane (qsa_bounds, QsaIndexer::step), set by"),
))


QSA = FilePatch(path="arch/qwen4exp_fp8/rad_qsa.h", language="none",
    description='a wider step is scored and selected in windows that do not cross sequences', edits=(
    edit('qsa-windows-qsa-1',
         '         * not depend on it. */\n'
         '        bool        emit_sel   = true;\n'
         '        /* The rows the score plane was declared with, 0 for max_tok. Fewer only where a step\n'
         '         * wider than them is one sequence (RadBuildCtx::max_mixed_tok); such a step scores and\n'
         '         * selects in windows of this many rows (step()). */\n'
         '        int64_t     plane_rows = 0;\n'
         '    };\n',
         '         * not depend on it. */\n'
         '        bool        emit_sel   = true;\n'
         '        /* The rows the score plane was declared with, 0 for max_tok. A step wider than them scores\n'
         '         * and selects in windows of this many rows, sequence by sequence (step()). */\n'
         '        int64_t     plane_rows = 0;\n'
         '    };\n',
         '        /* The rows the score plane was declared with, 0 for max_tok. A step wider than them scores'),
    edit('qsa-windows-qsa-2',
         '         *\n'
         '         * `score` is the largest: max_tok * max_ctx/ratio floats, 134 MB at a 2048-token chunk\n'
         '         * and 64K context, one buffer for the whole model. A step of one sequence is tiled on the\n'
         '         * query axis when it is wider than the plane (Config::plane_rows): a window of it is a\n'
         '         * sequence of its own rows. A step of several is not: that would need a per-token\n'
         '         * sequence id operand (from qsa_work), since `cu` is absolute over the batch. */\n'
         '        rad_buf score = 0;   /* [max_tok, max_blocks] f32 */\n'
         '        rad_buf sel   = 0;   /* [max_tok, topk + 1]   i32 */\n',
         '         *\n'
         '         * `score` is the largest: max_tok * max_ctx/ratio floats, 134 MB at a 2048-token chunk\n'
         '         * and 64K context, one buffer for the whole model. A step wider than the plane\n'
         '         * (Config::plane_rows) is tiled on the query axis, sequence by sequence: a window of one is\n'
         '         * a sequence of its own rows. */\n'
         '        rad_buf score = 0;   /* [max_tok, max_blocks] f32 */\n'
         '        rad_buf sel   = 0;   /* [max_tok, topk + 1]   i32 */\n',
         '         * and 64K context, one buffer for the whole model. A step wider than the plane'),
    edit('qsa-windows-qsa-3',
         '    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& cfg,\n'
         '                const Wire& wire, const ActQ& in, rad_kvgroup* bk);\n'
         '    /* `win_cu`, device: {0, plane_rows}, the one sequence of a window of a step wider than the\n'
         '     * score plane (Config::plane_rows); null where no step is.\n'
         '     *\n'
         "     * `use` is what the layer's attention reads of the selection this step (QsaUse, rad_arch.h;\n",
         '    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& cfg,\n'
         '                const Wire& wire, const ActQ& in, rad_kvgroup* bk);\n'
         '    /* `win_cu`, device: plane_rows pairs, pair n = {0, n} and pair 0 = {0, plane_rows}, the bounds\n'
         '     * of a window of a step wider than the score plane; null where the step is not.\n'
         '     *\n'
         "     * `use` is what the layer's attention reads of the selection this step (QsaUse, rad_arch.h;\n",
         '    /* `win_cu`, device: plane_rows pairs, pair n = {0, n} and pair 0 = {0, plane_rows}, the bounds'),
    edit('qsa-windows-qsa-4',
         '    if (live < 1) live = 1;\n'
         '\n'
         '    /* A step wider than the score plane is one sequence (Config::plane_rows), scored and selected\n'
         "     * in windows of the plane's rows from the front, the last one ending at the step's end and\n"
         '     * overlapping the one before. A window is handed as a sequence of its own rows (`win_cu` =\n'
         '     * {0, rows}). Every operand a query row reads is its own (query, position, selection) and the\n'
         "     * block table and complete-block count are the step's, so each row is scored and selected as\n"
         '     * in one pass over the step, and a row two windows share is written twice with the same\n'
         '     * bytes. */\n'
         '    const int64_t PR = c.plane_rows > 0 ? c.plane_rows : T;\n'
         '    if (T > PR) {\n'
         '        if (S != 1 || !win_cu) {\n'
         '            rad_step_fail(c_, "qsa: a step wider than the score plane must be one sequence with "\n'
         '                              "its window bounds (RadBuildCtx::max_mixed_tok)");\n'
         '            return;\n'
         '        }\n'
         '        for (int64_t w0 = 0; w0 < T; w0 += PR) {\n'
         '            const int64_t wn = T - w0 < PR ? T - w0 : PR;\n'
         '            const int32_t* wcu = wn == PR ? win_cu : (win_cu + 3);\n'
         '            const int64_t reach_w =\n'
         '                (int64_t)batch->max_ctx_len + w0 + wn + batch->n_spec + c.ratio;\n'
         '            int64_t live_w = reach_w / c.ratio + 1;\n'
         '            if (live_w > live) live_w = live;\n'
         '            if (live_w < 1) live_w = 1;\n'
         '            RAD_ISSUE_N(c_, op_score, wn,\n'
         '                        brow_slice(w.q, w0, wn, qw), kv_cache(kv_bk, layer),\n'
         '                        praw2(bkb->block_table, RAD_I32, S, bkb->block_table_pitch),\n'
         '                        praw(wcu, RAD_I32, 2), brows(w.nc, S),\n'
         '                        bcol_at(w.score, 0, c.max_blocks, 0, live_w, wn),\n'
         '                        praw(batch->positions + w0, RAD_I32, wn));\n'
         '            RAD_ISSUE_N(c_, op_select, wn,\n'
         '                        bcol_at(w.score, 0, c.max_blocks, 0, live_w, wn),\n'
         '                        praw2(atb->block_table, RAD_I32, S, atb->block_table_pitch),\n'
         '                        brows(w.nc, S), praw(batch->positions + w0, RAD_I32, wn),\n'
         '                        praw(wcu, RAD_I32, 2),\n'
         '                        brow_slice(w.sel, w0, wn, c.topk + 1), brow_slice(w.nsel, w0, wn, 1),\n'
         '                        brow_slice(w.sequ, w0, wn, 1));\n'
         '        }\n'
         '        return;\n',
         '    if (live < 1) live = 1;\n'
         '\n'
         "    /* A step wider than the score plane (Config::plane_rows) is scored and selected in windows of the plane's rows.\n"
         "     * The decode sequences at its front are one launch with the step's cu_seqlens; every other sequence is cut on its\n"
         '     * own, from its first row, and a window is handed as a sequence of its own rows (`win_cu` pair n = {0, n}; pair 0 =\n'
         "     * a full window). No window crosses a sequence, so its block tables and block count are that sequence's. Every\n"
         '     * operand a query row reads is its own (query, position, selection), so each row is scored and selected as in one\n'
         '     * launch over the step. */\n'
         '    const int64_t PR = c.plane_rows > 0 ? c.plane_rows : T;\n'
         '    if (T > PR) {\n'
         '        const int32_t* h = batch->cu_seqlens_h;\n'
         "        /* A drafter's pass has no decode block of its own: the planner leaves both counts 0, and its sequences are\n"
         '         * cut one by one. */\n'
         '        const int64_t DS = batch->n_seq_decode, DT = batch->draft_pass ? 0 : batch->n_tok_decode;\n'
         '        if (!win_cu || (S > 1 && !h)) {\n'
         '            rad_step_fail(c_, "qsa: a step wider than the score plane needs its window bounds and the sequences\' "\n'
         '                              "bounds (cu_seqlens_h)");\n'
         '            return;\n'
         '        }\n'
         '        if (DT > PR) {\n'
         '            rad_step_fail(c_, "qsa: the decode rows exceed the score table");\n'
         '            return;\n'
         '        }\n'
         '        /* seq0, nseq: the sequences of the launch; r0, n: its rows; past: the rows of the sequence up to its end */\n'
         '        auto issue = [&](int64_t seq0, int64_t nseq, const int32_t* cu, int64_t r0, int64_t n, int64_t past) {\n'
         '            const int64_t reach_w = (int64_t)batch->max_ctx_len + past + batch->n_spec + c.ratio;\n'
         '            const int64_t lw = std::max<int64_t>(1, std::min<int64_t>(reach_w / c.ratio + 1, live));\n'
         '            RAD_ISSUE_N(c_, op_score, n,\n'
         '                        brow_slice(w.q, r0, n, qw), kv_cache(kv_bk, layer),\n'
         '                        praw2(bkb->block_table + seq0 * bkb->block_table_pitch, RAD_I32, nseq, bkb->block_table_pitch),\n'
         '                        praw(cu, RAD_I32, nseq + 1), brow_slice(w.nc, seq0, nseq, 1),\n'
         '                        bcol_at(w.score, 0, c.max_blocks, 0, lw, n),\n'
         '                        praw(batch->positions + r0, RAD_I32, n));\n'
         '            RAD_ISSUE_N(c_, op_select, n,\n'
         '                        bcol_at(w.score, 0, c.max_blocks, 0, lw, n),\n'
         '                        praw2(atb->block_table + seq0 * atb->block_table_pitch, RAD_I32, nseq, atb->block_table_pitch),\n'
         '                        brow_slice(w.nc, seq0, nseq, 1), praw(batch->positions + r0, RAD_I32, n),\n'
         '                        praw(cu, RAD_I32, nseq + 1),\n'
         '                        brow_slice(w.sel, r0, n, c.topk + 1), brow_slice(w.nsel, r0, n, 1),\n'
         '                        brow_slice(w.sequ, r0, n, 1));\n'
         '        };\n'
         '        if (DT > 0) issue(0, DS, batch->cu_seqlens, 0, DT, DT);\n'
         '        for (int64_t sq = DT > 0 ? DS : 0; sq < S; ++sq) {\n'
         '            const int64_t a = S == 1 ? 0 : h[sq], e = S == 1 ? T : h[sq + 1];\n'
         '            for (int64_t w0 = a; w0 < e; w0 += PR) {\n'
         '                const int64_t n = std::min<int64_t>(PR, e - w0);\n'
         '                issue(sq, 1, win_cu + 2 * (n % PR), w0, n, w0 - a + n);\n'
         '            }\n'
         '        }\n'
         '        return;\n',
         "    /* A step wider than the score plane (Config::plane_rows) is scored and selected in windows of the plane's rows."),
))


DOC = FilePatch(path="docs/QSA.md", language="none",
    description='the score plane rule', edits=(
    edit('qsa-windows-doc-1',
         '\n'
         "**The score plane is the one buffer whose size is a product of the deployment's bounds** — a row\n"
         'of `max_ctx / ratio` floats a query, 512 MiB at a 2048-row step and 256K of context. Under\n'
         '`prefill-span`, where every step that mixes sequences fits in a MoE pass\n'
         '(`RadBuildCtx::max_mixed_tok`), it is declared a pass tall instead of `max-num-batched-tokens`\n'
         "rows: a wider step is one sequence, scored and selected in windows of the plane's rows, each handed\n"
         'as a sequence of its own rows. Every operand a query row reads is its own (query, position,\n'
         'selection), so a row is scored and selected exactly as in one pass, and a row two windows share is\n'
         'written twice with the same bytes.\n'
         '\n'
         '**The caller bounds the history.** Both ops size their grid from the declared width (the live count\n',
         '\n'
         "**The score plane is the one buffer whose size is a product of the deployment's bounds** — a row\n"
         'of `max_ctx / ratio` floats a query, 1 MiB a row at 1M tokens of context. It is declared 256 rows\n'
         'tall, or as tall as a full decode step where that is more, never taller than\n'
         "`max-num-batched-tokens`. A wider step is scored and selected in windows of the plane's rows: the\n"
         'decode sequences in one launch, every other sequence cut on its own, each window handed as a\n'
         'sequence of its own rows, so no window crosses a sequence. Every operand a query row reads is its\n'
         'own (query, position, selection), so a row is scored and selected exactly as in one launch. A\n'
         "drafter's history pass that holds several sequences and more rows than the plane is not recorded\n"
         '(`pass_key`), since its windows follow bounds the recording key does not hold.\n'
         '\n'
         '**The caller bounds the history.** Both ops size their grid from the declared width (the live count\n',
         'of `max_ctx / ratio` floats a query, 1 MiB a row at 1M tokens of context. It is declared 256 rows'),
))


FAKES = FilePatch(path="tests/arch_fakes.h", language="none",
    description='the test batch carries the host copy of the sequence bounds, as the core does', edits=(
    edit('qsa-windows-fakes-1',
         '    b.positions = k->pos.data();\n'
         '    b.cu_seqlens = k->cu.data();\n'
         '    b.n_out = (int64_t)k->out.size();\n'
         '    b.out_ids = k->out.data();\n',
         '    b.positions = k->pos.data();\n'
         '    b.cu_seqlens = k->cu.data();\n'
         '    b.cu_seqlens_h = k->cu.data();    /* the host copy, as the core fills it (rad0025) */\n'
         '    b.n_out = (int64_t)k->out.size();\n'
         '    b.out_ids = k->out.data();\n',
         '    b.cu_seqlens_h = k->cu.data();    /* the host copy, as the core fills it (rad0025) */'),
))


TESTS = FilePatch(path="tests/arch_test.cpp", language="none",
    description='windows select what one launch selects; new pinned graph hashes', edits=(
    edit('qsa-windows-tests-1',
         '        }\n'
         '    }\n'
         '    CHECK_EQ(selects, 4);      /* two full layers, two windows each */\n'
         '    CHECK_EQ(stores, 2);\n'
         '    CHECK_EQ(resolves, attn);  /* one resolve per attention launch, never two */\n',
         '        }\n'
         '    }\n'
         '    CHECK_EQ(selects, 2 * (int)((4096 + PR - 1) / PR));      /* two full layers, one select a window */\n'
         '    CHECK_EQ(stores, 2);\n'
         '    CHECK_EQ(resolves, attn);  /* one resolve per attention launch, never two */\n',
         '    CHECK_EQ(selects, 2 * (int)((4096 + PR - 1) / PR));      /* two full layers, one select a window */'),
    edit('qsa-windows-tests-2',
         '            const int64_t max_tok = m.g.max_tok;\n'
         '            const int64_t max_work = m.qsacfg.max_work;\n'
         '            /* The score plane: a pass tall where a wider step is one sequence, max_tok rows\n'
         '             * otherwise. */\n'
         '            if (const RecBuf* sc = find_b(full, "qsa_score")) {\n'
         '                const int64_t want = mixed ? 2048 : c.max_tok;\n'
         '                CHECK_EQ(sc->d.shape[0], want);\n'
         '                CHECK_EQ(m.qsacfg.plane_rows, want < c.max_tok ? want : 0);\n',
         '            const int64_t max_tok = m.g.max_tok;\n'
         '            const int64_t max_work = m.qsacfg.max_work;\n'
         '            /* The score plane: a window tall (256 rows, more than the 32 of a full decode step here), whatever the\n'
         '             * step, never taller than max_tok. */\n'
         '            if (const RecBuf* sc = find_b(full, "qsa_score")) {\n'
         '                const int64_t want = std::min<int64_t>(256, c.max_tok);\n'
         '                CHECK_EQ(sc->d.shape[0], want);\n'
         '                CHECK_EQ(m.qsacfg.plane_rows, want < c.max_tok ? want : 0);\n',
         '            /* The score plane: a window tall (256 rows, more than the 32 of a full decode step here), whatever the'),
    edit('qsa-windows-tests-3',
         '        add("qwen4exp_fp8", [this](RadBuilder* b) {\n'
         '                auto c = q4_ctx(0, 1); return qwen4exp_fp8::declare(b, &q4, &c); },\n'
         '            qwen4exp_fp8::step, 3, {}, 0xcfe5f702e43d4da3ull);\n'
         '        add("qwen4exp_fp8, two ranks", [this](RadBuilder* b) {\n'
         '                auto c = q4_ctx(0, 2); return qwen4exp_fp8::declare(b, &q4, &c); },\n'
         '            nullptr, 3, {}, 0xc1f25108eef0f2a8ull);\n'
         "        /* The cache dtype stated rather than left to the plugin's default. The streamed store and\n"
         '         * the prologue that folds it are declared only where the vocabulary has them, and both are\n',
         '        add("qwen4exp_fp8", [this](RadBuilder* b) {\n'
         '                auto c = q4_ctx(0, 1); return qwen4exp_fp8::declare(b, &q4, &c); },\n'
         '            qwen4exp_fp8::step, 3, {}, 0x4f9cee84487859e7ull);\n'
         '        add("qwen4exp_fp8, two ranks", [this](RadBuilder* b) {\n'
         '                auto c = q4_ctx(0, 2); return qwen4exp_fp8::declare(b, &q4, &c); },\n'
         '            nullptr, 3, {}, 0x2d6804380af17cf3ull);\n'
         "        /* The cache dtype stated rather than left to the plugin's default. The streamed store and\n"
         '         * the prologue that folds it are declared only where the vocabulary has them, and both are\n',
         '            qwen4exp_fp8::step, 3, {}, 0x4f9cee84487859e7ull);'),
    edit('qsa-windows-tests-4',
         '                c.kv_dtype = RAD_BF16;\n'
         '                return qwen4exp_fp8::declare(b, &q4, &c); },\n'
         '            qwen4exp_fp8::step, 3, {}, 0xcfe5f702e43d4da3ull);\n'
         '        add("lfm2_bf16", [this, sc](RadBuilder* b) {\n'
         '                auto c = sc(1, 0); return lfm2_bf16::declare(b, &lfm, &c); },\n',
         '                c.kv_dtype = RAD_BF16;\n'
         '                return qwen4exp_fp8::declare(b, &q4, &c); },\n'
         '            qwen4exp_fp8::step, 3, {}, 0x4f9cee84487859e7ull);\n'
         '        add("lfm2_bf16", [this, sc](RadBuilder* b) {\n'
         '                auto c = sc(1, 0); return lfm2_bf16::declare(b, &lfm, &c); },\n',
         '                c.kv_dtype = RAD_BF16;\n                return qwen4exp_fp8::declare(b, &q4, &c); },\n            qwen4exp_fp8::step, 3, {}, 0x4f9cee84487859e7ull);\n        add("lfm2_bf16", [this, sc](RadBuilder* b) {\n                auto c = sc(1, 0); return lfm2_bf16::declare(b, &lfm, &c); },'),
    edit('qsa-windows-tests-5',
         '         * the shared down projection in front of the routed one. Prefill and mixed steps, past\n'
         '         * the bound, issue everything a layer in declared order. */\n'
         '        { "qwen4exp_fp8", 1, 0, 0x1dc2617972b972feull, 0xc515480735e8a524ull },\n'
         '        { "qwen4exp_fp8", 2, 0, 0x223cb587b99c132eull, 0x25470164d045bfcfull },\n'
         '        { "qwen4exp_fp8", 2, 1, 0x735a6486c34d7a49ull, 0xec89a1346ef851ddull },\n'
         '        { "qwen4exp_fp8", 4, 0, 0x43004452ad3c96f8ull, 0x379c83c44a62e6fdull },\n'
         '        { "qwen4exp_fp8", 4, 3, 0x8bdbfe05967c20deull, 0x8df7000d41d64dc5ull },\n'
         '        { "qwen35_fp8", 1, 0, 0x0f08ba5027cba71aull, 0xa7ec3cf6252cd441ull },\n'
         '        { "qwen35_fp8", 2, 1, 0xe7780f241685a18bull, 0 }, /* BC_VTP31_MX1_UNPINNED (rad0027): no steps hash */\n',
         '         * the shared down projection in front of the routed one. Prefill and mixed steps, past\n'
         '         * the bound, issue everything a layer in declared order. */\n'
         '        { "qwen4exp_fp8", 1, 0, 0x4dcf4465036fd6feull, 0x6c2c84328de61633ull },\n'
         '        { "qwen4exp_fp8", 2, 0, 0x3e1d00d0ede5d378ull, 0xcf0563f375dc00e3ull },\n'
         '        { "qwen4exp_fp8", 2, 1, 0x2707264ed35f3417ull, 0x72e5b186a4bce719ull },\n'
         '        { "qwen4exp_fp8", 4, 0, 0x248d5add5c197ec6ull, 0x79a7eebfed17b4eeull },\n'
         '        { "qwen4exp_fp8", 4, 3, 0xb3cf6ebbb5c88a78ull, 0x0c81652ba173516aull },\n'
         '        { "qwen35_fp8", 1, 0, 0x0f08ba5027cba71aull, 0xa7ec3cf6252cd441ull },\n'
         '        { "qwen35_fp8", 2, 1, 0xe7780f241685a18bull, 0 }, /* BC_VTP31_MX1_UNPINNED (rad0027): no steps hash */\n',
         '        { "qwen4exp_fp8", 1, 0, 0x4dcf4465036fd6feull, 0x6c2c84328de61633ull },'),
    edit('qsa-windows-tests-6',
         '            CHECK(m.span_on);\n'
         '            CHECK_EQ(m.pipe_on, world > 2);\n'
         '            CHECK_EQ(m.qsacfg.plane_rows, 2048);\n'
         '            const auto pf = kit(b, {}, { 4096 }, 4096);\n'
         '            const auto his = history_pass(b, *pf);\n',
         '            CHECK(m.span_on);\n'
         '            CHECK_EQ(m.pipe_on, world > 2);\n'
         '            CHECK_EQ(m.qsacfg.plane_rows, 256);\n'
         '            const auto pf = kit(b, {}, { 4096 }, 4096);\n'
         '            const auto his = history_pass(b, *pf);\n',
         '            CHECK_EQ(m.qsacfg.plane_rows, 256);'),
    edit('qsa-windows-tests-7',
         '                    if (rb.name == "moe_sorted") r.sorted = rb.d.shape[0];\n'
         '                CHECK(m.span_on);\n'
         '                CHECK_EQ(m.qsacfg.plane_rows, 2048);\n'
         '                const auto pf = kit(b, {}, { 4096 }, 4096);\n'
         '                const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, world);\n',
         '                    if (rb.name == "moe_sorted") r.sorted = rb.d.shape[0];\n'
         '                CHECK(m.span_on);\n'
         '                CHECK_EQ(m.qsacfg.plane_rows, 256);\n'
         '                const auto pf = kit(b, {}, { 4096 }, 4096);\n'
         '                const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, world);\n',
         '                CHECK_EQ(m.qsacfg.plane_rows, 256);'),
    edit('qsa-windows-tests-8',
         '            CHECK_EQ(count_issued_op(b, *v[0], "cast"), 2);\n'
         '        }\n'
         '    }\n'
         '}\n',
         '            CHECK_EQ(count_issued_op(b, *v[0], "cast"), 2);\n'
         '        }\n'
         '    }\n'
         '}\n'
         '\n'
         '/* ---------------------------------------------------------------- the score table in windows (RSC48)\n'
         ' *\n'
         ' * Every launch the step issues for qsa_score and qsa_select is run by the reference kernels on host arrays, once with\n'
         " * the plane's windows and once as one launch over the step: sel, nsel and sequ must be equal byte for byte. */\n"
         'namespace {\n'
         '\n'
         'struct QsaRef {\n'
         '    int (*count)() = nullptr;\n'
         '    const RadKernelInfo* (*at)(int) = nullptr;\n'
         '    const RadKernelInfo* score = nullptr;\n'
         '    const RadKernelInfo* select = nullptr;\n'
         '    QsaRef() {\n'
         '        const char* home = std::getenv("RADIANCE_HOME");\n'
         '        void* h = home ? dlopen((std::string(home) + "/kernels/libref.so").c_str(), RTLD_NOW | RTLD_LOCAL) : nullptr;\n'
         '        if (!h) return;\n'
         '        count = (int (*)())dlsym(h, "rad_kernel_count");\n'
         '        at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");\n'
         '        for (int i = 0; count && at && i < count(); ++i) {\n'
         '            if (std::string(at(i)->name) == "ref_qsa_score") score = at(i);\n'
         '            if (std::string(at(i)->name) == "ref_qsa_select") select = at(i);\n'
         '        }\n'
         '    }\n'
         '};\n'
         '\n'
         'struct QsaOut {\n'
         '    std::vector<int32_t> sel, nsel, sequ;\n'
         '    int scores = 0;\n'
         '    bool touched_past_plane = false, failed = false, wrong_width = false;\n'
         '};\n'
         '\n'
         "/* `fault`: 1 nc from sequence 0, 2 the select table offset by the score table's pitch, 3 the column bound counted from\n"
         ' * the step. Each must change the outcome, or the comparison proves nothing. */\n'
         'QsaOut run_qsa(const QsaRef& ref, const RadBuilder& b, RadCtx& ctx, Kit& k, bool whole, int fault) {\n'
         '    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];\n'
         '    const int64_t T = k.b.n_tok, topk1 = m.qsacfg.topk + 1, blocks = m.qsacfg.max_blocks;\n'
         '    const int64_t hd = m.qsacfg.head_dim, heads = m.qsacfg.heads, PR = m.qsacfg.plane_rows;\n'
         '    const int64_t pages = (int64_t)k.table.size();\n'
         '    std::vector<float> q((size_t)(T * heads * hd)), keys((size_t)(pages * hd)), score((size_t)(T * blocks), -7.0f);\n'
         '    uint32_t seed = 1;\n'
         '    auto rnd = [&] { seed = seed * 1103515245u + 12345u; return (float)((seed >> 8) % 2001) / 1000.0f - 1.0f; };\n'
         '    for (float& v : q) v = rnd();\n'
         '    for (float& v : keys) v = rnd();\n'
         '    std::vector<int32_t> nc((size_t)k.b.n_seq);\n'
         '    for (int64_t s = 0; s < k.b.n_seq; ++s) nc[(size_t)s] = (k.ctxl[(size_t)s] + k.qlen[(size_t)s]) / (int32_t)m.qsacfg.ratio;\n'
         '    std::vector<int32_t> win((size_t)(2 * PR));\n'
         '    for (int64_t r = 0; r < PR; ++r) win[(size_t)(2 * r + 1)] = (int32_t)(r ? r : PR);\n'
         '    const int32_t* dcu = (const int32_t*)rad_buf_ptr(&ctx, m.b_qsa_cu);\n'
         '    QsaOut out;\n'
         '    out.sel.assign((size_t)(T * topk1), -5);\n'
         '    out.nsel.assign((size_t)T, -5);\n'
         '    out.sequ.assign((size_t)T, -5);\n'
         '    auto tensor = [](void* data, uint32_t dtype, int64_t rows, int64_t cols, int64_t pitch) {\n'
         '        RadTensor t{};\n'
         '        t.data = data; t.dtype = dtype; t.rank = cols ? 2u : 1u;\n'
         '        t.shape[0] = rows; t.stride[0] = cols ? pitch : 1;\n'
         '        if (cols) { t.shape[1] = cols; t.stride[1] = 1; }\n'
         '        return t;\n'
         '    };\n'
         '    auto raw = [&](const RadOperand& o) -> void* {\n'
         '        const int32_t* p = (const int32_t*)o.raw;\n'
         '        if (dcu && p >= dcu && p < dcu + 2 * PR) return win.data() + (p - dcu);\n'
         '        return o.raw;\n'
         '    };\n'
         '    for (const RecIssue& is : ctx.issues) {\n'
         '        const RecOp* op = b.op_of(is.op);\n'
         '        if (!op || (op->op != "qsa_score" && op->op != "qsa_select")) continue;\n'
         '        const bool sc = op->op == "qsa_score";\n'
         '        const int64_t n = is.n;\n'
         '        std::vector<RadTensor> t;\n'
         '        if (sc) {\n'
         '            ++out.scores;\n'
         '            const RadOperand &oq = is.opd[0], &obt = is.opd[2], &ocu = is.opd[3], &onc = is.opd[4], &os = is.opd[5];\n'
         '            const int64_t lw = os.cols;\n'
         '            if (!whole) {\n'
         "                /* The column bound counts the rows of the launch's sequence up to its end, not of the step\n"
         '                 * (fault 3 expects the latter, and has to disagree). */\n'
         '                const int64_t r0 = oq.offset / (heads * hd), seq0 = onc.offset;\n'
         '                const bool front = r0 < k.b.n_tok_decode && !k.b.draft_pass;\n'
         '                const int64_t past = front ? k.b.n_tok_decode : r0 + n - (fault == 3 ? 0 : k.cu[(size_t)seq0]);\n'
         '                const int64_t reach = (int64_t)k.b.max_ctx_len + k.b.n_tok + k.b.n_spec + m.qsacfg.ratio;\n'
         '                const int64_t live = std::max<int64_t>(1, std::min<int64_t>(reach / m.qsacfg.ratio + 1, blocks));\n'
         '                const int64_t want = std::min<int64_t>(\n'
         '                    ((int64_t)k.b.max_ctx_len + past + k.b.n_spec + m.qsacfg.ratio) / m.qsacfg.ratio + 1, live);\n'
         '                if (lw != std::max<int64_t>(1, want)) out.wrong_width = true;\n'
         '            }\n'
         '            t.push_back(tensor(q.data() + oq.offset, RAD_F32, n, heads * hd, heads * hd));\n'
         '            t.push_back(tensor(keys.data(), RAD_F32, pages, hd, hd));\n'
         '            t.push_back(tensor(raw(obt), RAD_I32, obt.rows, obt.cols, obt.cols));\n'
         '            t.push_back(tensor(raw(ocu), RAD_I32, ocu.rows, 0, 0));\n'
         '            t.push_back(tensor(nc.data() + (fault == 1 ? 0 : onc.offset), RAD_I32, onc.rows ? onc.rows : k.b.n_seq, 0, 0));\n'
         '            t.push_back(tensor(score.data() + os.offset, RAD_F32, n, lw, blocks));\n'
         '        } else {\n'
         '            const RadOperand &os = is.opd[0], &obt = is.opd[1], &onc = is.opd[2], &opos = is.opd[3], &ocu = is.opd[4];\n'
         '            const RadOperand &osel = is.opd[5], &onsel = is.opd[6], &osequ = is.opd[7];\n'
         '            int32_t* bt = (int32_t*)raw(obt);\n'
         '            if (fault == 2 && !whole) bt += (bt - (int32_t*)k.kv[0].block_table) > 0 ? 1 : 0;\n'
         '            t.push_back(tensor(score.data() + os.offset, RAD_F32, n, os.cols, blocks));\n'
         '            t.push_back(tensor(bt, RAD_I32, obt.rows, obt.cols, obt.cols));\n'
         '            t.push_back(tensor(nc.data() + (fault == 1 ? 0 : onc.offset), RAD_I32, onc.rows ? onc.rows : k.b.n_seq, 0, 0));\n'
         '            t.push_back(tensor(raw(opos), RAD_I32, n, 0, 0));\n'
         '            t.push_back(tensor(raw(ocu), RAD_I32, ocu.rows, 0, 0));\n'
         '            t.push_back(tensor(out.sel.data() + osel.offset, RAD_I32, n, topk1, topk1));\n'
         '            t.push_back(tensor(out.nsel.data() + onsel.offset, RAD_I32, n, 0, 0));\n'
         '            t.push_back(tensor(out.sequ.data() + osequ.offset, RAD_I32, n, 0, 0));\n'
         '        }\n'
         '        RadParam p[4]{};\n'
         '        const char* keysc[4] = { "n", "heads", "topk", "ratio" };\n'
         '        const long long vals[4] = { hd, heads, m.qsacfg.topk, m.qsacfg.ratio };\n'
         '        for (int i = 0; i < 4; ++i) { p[i].key = keysc[i]; p[i].kind = RAD_P_INT; p[i].ival = vals[i]; }\n'
         '        RadArgs a{};\n'
         '        a.t = t.data(); a.n_t = (int)t.size(); a.p = p; a.n_p = 4; a.world_size = 1;\n'
         '        if ((sc ? ref.score : ref.select)->launch(&a, nullptr) != RAD_OK) out.failed = true;\n'
         '    }\n'
         '    if (!whole)\n'
         '        for (size_t i = (size_t)(PR * blocks); i < score.size(); ++i)\n'
         '            if (score[i] != -7.0f) { out.touched_past_plane = true; break; }\n'
         '    return out;\n'
         '}\n'
         '\n'
         '/* One step of `dq` decode sequences and `pq` prompt chunks with `ctx` tokens of history, windowed or whole. */\n'
         'QsaOut qsa_step(const QsaRef& ref, const std::vector<int>& dq, const std::vector<int>& pq, int32_t history,\n'
         '                int phase, bool whole, int fault) {\n'
         '    RadModelMeta meta = qwen4exp_meta();\n'
         '    RadBuildCtx c = build_ctx(0, 1);\n'
         '    c.max_tok = 4096; c.max_mixed_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 16384;\n'
         '    RadBuilder b;\n'
         '    CHECK_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);\n'
         '    qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];\n'
         '    auto k = kit(b, dq, pq, history);\n'
         '    /* Block tables of their own width for every group, so a wrong table or offset reads other pages. */\n'
         '    const int64_t blocks = m.qsacfg.max_blocks;\n'
         '    std::vector<std::vector<int32_t>> tables(k->kv.size());\n'
         '    int64_t widest = 0;\n'
         '    for (size_t g = 0; g < k->kv.size(); ++g) {\n'
         '        const int64_t pitch = blocks + 1 + (int64_t)g;\n'
         '        tables[g].resize((size_t)(k->b.n_seq * pitch));\n'
         '        for (size_t i = 0; i < tables[g].size(); ++i) tables[g][i] = (int32_t)((i * 7 + g) % (tables[g].size()));\n'
         '        k->kv[g].block_table = tables[g].data();\n'
         '        k->kv[g].block_table_pitch = pitch;\n'
         '        k->kv[g].max_blocks = pitch;\n'
         '        widest = std::max<int64_t>(widest, (int64_t)tables[g].size());\n'
         '    }\n'
         '    k->table.assign((size_t)widest, 0);        /* run_qsa sizes the key pool by it */\n'
         '    k->b.cu_seqlens_h = k->cu.data();\n'
         '    for (int64_t s = 0; s < k->b.n_seq; ++s) k->used[(size_t)s] = k->ctxl[(size_t)s] + k->qlen[(size_t)s];\n'
         '    if (phase >= 0) { k->b.phase = phase; k->b.n_seq_decode = 0; k->b.n_tok_decode = 0; }\n'
         '    if (whole)\n'
         '        for (auto& layer : m.layers) if (layer.full) layer.qsa.c.plane_rows = 0;\n'
         '    RadCtx ctx = step_qwen4exp(b, &k->b);\n'
         '    CHECK(ctx.step_fail.empty());\n'
         '    return run_qsa(ref, b, ctx, *k, whole, fault);\n'
         '}\n'
         '\n'
         '}  /* namespace */\n'
         '\n'
         'TEST(qsa_windows_select_what_one_launch_selects) {\n'
         '    const QsaRef ref;\n'
         '    if (!ref.score || !ref.select) ARTIFACT_MISSING("libref.so under $RADIANCE_HOME/kernels");\n'
         '    struct Case { std::vector<int> dq, pq; int32_t history; int phase; };\n'
         '    const std::vector<Case> cases = {\n'
         '        { {}, { 2048 }, 0, -1 },                  /* one sequence */\n'
         '        { {}, { 256 + 1 }, 6001, -1 },            /* T = W + 1 */\n'
         '        { { 4, 4 }, { 3, 512 - 3, 256 + 5 }, 6001, -1 },  /* mixed; cached blocks above the exact bound */\n'
         "        { {}, { 130, 255, 40 }, 3000, RAD_PHASE_DECODE },   /* a drafter's history pass */\n"
         '    };\n'
         '    for (const Case& cs : cases) {\n'
         '        const QsaOut a = qsa_step(ref, cs.dq, cs.pq, cs.history, cs.phase, false, 0);\n'
         '        const QsaOut w = qsa_step(ref, cs.dq, cs.pq, cs.history, cs.phase, true, 0);\n'
         '        CHECK(!a.failed);\n'
         '        CHECK(!w.failed);\n'
         '        CHECK(a.scores > w.scores);\n'
         '        CHECK(!a.touched_past_plane);\n'
         '        CHECK(!a.wrong_width);\n'
         '        CHECK(a.sel == w.sel);\n'
         '        CHECK(a.nsel == w.nsel);\n'
         '        CHECK(a.sequ == w.sequ);\n'
         '    }\n'
         "    /* A step exactly the plane's height is one launch: no window, and the bounds are never built or copied. */\n"
         '    const QsaOut one = qsa_step(ref, {}, { 256 }, 6001, -1, false, 0);\n'
         '    CHECK(!qwen4exp_fp8::g_model[0].qsa_cu_tried);\n'
         '    const QsaOut one_whole = qsa_step(ref, {}, { 256 }, 6001, -1, true, 0);\n'
         '    CHECK(!one.failed);\n'
         '    CHECK_EQ(one.scores, one_whole.scores);\n'
         '    CHECK(one.sel == one_whole.sel);\n'
         '    CHECK(one.nsel == one_whole.nsel);\n'
         '    CHECK(one.sequ == one_whole.sequ);\n'
         '    /* Each deliberate fault is seen on the mixed case. */\n'
         '    const Case& mixed = cases[2];\n'
         '    const QsaOut w = qsa_step(ref, mixed.dq, mixed.pq, mixed.history, mixed.phase, true, 0);\n'
         '    for (int fault = 1; fault <= 3; ++fault) {\n'
         '        const QsaOut a = qsa_step(ref, mixed.dq, mixed.pq, mixed.history, mixed.phase, false, fault);\n'
         '        CHECK(a.failed || a.wrong_width || a.sel != w.sel || a.nsel != w.nsel || a.sequ != w.sequ);\n'
         '    }\n'
         '}\n'
         '\n'
         '/* The window bounds are declared whatever the step, so that every arena level declares the same buffers. */\n'
         'TEST(qsa_window_bounds_are_declared_at_every_arena_level) {\n'
         '    RadModelMeta meta = qwen4exp_meta();\n'
         '    for (int64_t max_tok : { 64, 256, 512, 2048, 4096 }) {\n'
         '        RadBuildCtx c = build_ctx(0, 1);\n'
         '        c.max_tok = max_tok; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 16384;\n'
         '        RadBuilder b;\n'
         '        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);\n'
         '        CHECK(find_b(b, "qsa_cu") != nullptr);\n'
         '    }\n'
         '}\n'
         '\n'
         'TEST(qsa_history_pass_wider_than_the_plane_is_not_recorded) {\n'
         '    RadModelMeta meta = qwen4exp_meta();\n'
         '    RadBuildCtx c = build_ctx(0, 1);\n'
         '    c.max_tok = 4096; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 16384;\n'
         '    RadBuilder b;\n'
         '    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);\n'
         '    const int64_t PR = qwen4exp_fp8::g_model[0].qsacfg.plane_rows;\n'
         '    REQUIRE_EQ(PR, 256);\n'
         '    auto key = [&](const std::vector<int>& dq) {\n'
         '        auto k = kit(b, dq, {});\n'
         '        RadCtx ctx{};\n'
         '        ctx.b = &b;\n'
         '        ctx.batch = &k->b;\n'
         '        return qwen4exp_fp8::pass_key(&ctx, &k->b, nullptr);\n'
         '    };\n'
         '    CHECK_EQ(key({ 200, 100 }), 0ull);     /* two sequences, more rows than the plane */\n'
         '    CHECK_EQ(key({ 100, 200 }), 0ull);\n'
         '    CHECK(key({ 4, 4 }) != 0);             /* a plain decode or verify step keeps its key */\n'
         '    CHECK(key({ 300 }) != 0);\n'
         '}\n',
         '/* ---------------------------------------------------------------- the score table in windows (RSC48)'),
))


PATCHES = (STEP, MTP, QSA, DOC, FAKES, TESTS,)
