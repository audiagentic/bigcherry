"""Stage one private Nano prefill experiment in a new directory.

This is limited to the pinned exact-wire, resident, no-helper TP3 lab setup.
Never install the generated plugin. Compare off and on with the same plugin.
"""

import argparse
import shutil
from pathlib import Path


def gdp(edit):
    f = "mistrallarge5.cpp"
    h = "rad_block_gdp.h"
    edit(
        f,
        "    bool    dual_lane = false;",
        """    bool    dual_lane = false;
    int64_t pipe_min = 0;
    bool pipe_seen = false;""",
    )
    edit(
        f,
        "    if (m.dual_lane) {",
        """    if (owned && !m.want_mtp && !ctx->tp_wire_lossy && !fuse_ar_wres &&
        ctx->pipelined_prefill == BC_PIPE_ON) {
        m.pipe_min = ctx->pipelined_prefill_min_rows > 0 ? ctx->pipelined_prefill_min_rows : 256;
        for (rad_buf cb : {m.y, m.gdp_wire.o.x, m.gdp_wire.o.cq(), m.gdp_wire.o.cs()})
            if (cb) RAD_ARCH_TRY(rad_buf_concurrent(b, cb));
    }
    if (m.dual_lane) {""",
    )
    edit(
        f,
        "    m.enter.step(c, m.embd, m.S, T);",
        r"""    m.enter.step(c, m.embd, m.S, T);
    // Exact 3-rank AR switches after 524288 elements. Keep both slices above it.
    const int64_t half = ((T + 127) / 128) * 64;
    const int64_t cut = m.pipe_min && T >= m.pipe_min && batch->phase == RAD_PHASE_PREFILL &&
        T <= 4096 && T - half > 64 && (T - half) * E > 524288 ? half : 0;
    if (cut && !m.pipe_seen) {
        fprintf(stderr, "NCK14 GDP rank=%d rows=%lld cut=%lld\n",
                m.g.rank,(long long)T,(long long)cut);
        m.pipe_seen = true;
    }""",
    )
    edit(f, "l.gdp.step(c, batch);", "l.gdp.step(c, batch, cut);")
    edit(
        h,
        "void step(RadCtx* c, const RadBatch* batch) const;",
        "void step(RadCtx* c, const RadBatch* batch, int64_t cut = 0) const;",
    )
    edit(
        h,
        "inline void GdpQ::step(RadCtx* c, const RadBatch* batch) const {",
        """inline void GdpQ::step(RadCtx* c, const RadBatch* batch, int64_t cut) const {
    auto reduce_piece = [&](int64_t start, int64_t n) {
        RAD_ISSUE_N(c, op_ar, n * g.n_embd, brow_slice(w.out, start, n, g.n_embd), RAD_NONE);
    };""",
    )
    edit(
        h,
        "        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);",
        """        if (op_ar && cut) {
            reduce_piece(0, cut);
            reduce_piece(cut, T - cut);
        } else if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);""",
    )
    edit(
        h,
        "    out.step(c, w.o, w.out, T);",
        """    if (cut && op_ar) {
        out.step(c, w.o, w.out, T, 0, cut);
        if (rad_lane_join(c, 0, 1) < 0 || rad_lane(c, 1) < 0) {
            rad_step_fail(c, "GDP lane fork failed");
            return;
        }
        out.step(c, w.o, w.out, T, cut, T - cut);
        if (rad_lane(c, 0) < 0) {
            rad_step_fail(c, "GDP lane switch failed");
            return;
        }
        reduce_piece(0, cut);
        if (rad_lane_join(c, 1, 0) < 0) {
            rad_step_fail(c, "GDP lane join failed");
            return;
        }
        reduce_piece(cut, T - cut);
        return;
    }
    out.step(c, w.o, w.out, T);""",
    )


def shared(edit):
    f = "mistrallarge5.cpp"
    h = "rad_block_latent_moe.h"
    edit(
        f,
        "    bool    dual_lane = false;",
        """    bool    dual_lane = false;
    int64_t pipe_min = 0;""",
    )
    edit(
        f,
        "    if (m.dual_lane) {",
        """    if (owned && !m.want_mtp && !ctx->tp_wire_lossy && !fuse_ar_wres &&
        ctx->pipelined_prefill == BC_PIPE_ON) {
        m.pipe_min = ctx->pipelined_prefill_min_rows > 0 ? ctx->pipelined_prefill_min_rows : 256;
        const auto& w = m.moe_wire;
        for (rad_buf cb : {m.act.x, m.act.cq(), m.act.cs(), w.sup, w.sout,
                           w.sff.x, w.sff.cq(), w.sff.cs()})
            if (cb) RAD_ARCH_TRY(rad_buf_concurrent(b,cb));
    }
    if (m.dual_lane) {""",
    )
    edit(
        f,
        "else                 l.moe.step(c, batch);",
        """else l.moe.step(c, batch, m.pipe_min && T >= m.pipe_min &&
                                      batch->phase == RAD_PHASE_PREFILL);""",
    )
    edit(
        h,
        "void step(RadCtx* c, const RadBatch* batch) const { step_impl(c, batch, batch->n_tok); }",
        """void step(RadCtx* c, const RadBatch* batch, bool pipe=false) const {
        step_impl(c, batch, batch->n_tok, pipe);
    }""",
    )
    edit(
        h,
        "void step_routed_compute(RadCtx* c, const RadBatch* batch, int64_t T) const {",
        """void step_routed_compute(RadCtx* c, const RadBatch* batch, int64_t T, bool defer=false) const {""",
    )
    edit(
        h,
        "        if (batch) moe.step(c, batch);",
        """        if (defer) {
            moe.vl_mask_ = batch->vl_mask;
            moe.pass(c,T,0,T,false);
        } else if (batch) moe.step(c, batch);""",
    )
    edit(
        h,
        """    void step_impl(RadCtx* c, const RadBatch* batch, int64_t T) const {
        step_routed_compute(c, batch, T);
        step_routed_ar_norm(c, T);
        step_routed_finish(c, T);
        step_shared(c, T);""",
        r"""    void step_impl(RadCtx* c, const RadBatch* batch, int64_t T, bool pipe=false) const {
        // Keep checkpoint splitting and multi-pass heat reporting on the regular path.
        const bool fork = pipe && batch && !batch->ckpt_cut && T <= moe.c.rows &&
                          !moe.op_add && moe.issues_ar(T,T);
        step_routed_compute(c, batch, T, fork);
        if (fork) {
            static thread_local bool seen=false;
            if (!seen) {
                fprintf(stderr,"NCK14 shared rank=%d rows=%lld\n",g.rank,(long long)T);
                seen=true;
            }
            if (rad_lane_join(c,0,1)<0 || rad_lane(c,1)<0) {
                rad_step_fail(c,"shared lane fork failed");
                return;
            }
            step_shared(c,T);
            if (rad_lane(c,0)<0) {
                rad_step_fail(c,"shared lane switch failed");
                return;
            }
            moe.issue_ar(c,0,T,false);
            moe.route_report(c);
        }
        step_routed_ar_norm(c, T);
        step_routed_finish(c, T);
        if (fork) {
            if (rad_lane_join(c,1,0)<0) {
                rad_step_fail(c,"shared lane join failed");
                return;
            }
        } else step_shared(c, T);""",
    )


def stage(source, out, mode):
    edits = {"gdp": gdp, "shared": shared}[mode]
    out.mkdir()
    model = out / "mistrallarge5"
    shutil.copytree(source / "arch/mistrallarge5", model)

    def edit(filename, old, new):
        path = model / filename
        text = path.read_text()
        if text.count(old) != 1:
            raise ValueError(f"expected unique {old!r} in {path}")
        path.write_text(text.replace(old, new))

    edits(edit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=("gdp", "shared"))
    args = parser.parse_args()
    stage(args.source, args.out, args.mode)
