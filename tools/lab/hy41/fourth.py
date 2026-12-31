"""Add a fourth expert-only device to the private 168/172/172 architecture."""
import argparse
from pathlib import Path

from adapt import once


def inject(out, rows=8):
    if rows not in (8, 24, 1024):
        raise ValueError("fourth device needs 8, 24 or 1024 rows")
    # Force the same shape as the three-device baseline. The scheduler writes
    # aggregate held KV to the plugin words for every rank on every replay.
    h = out / "hyv4flash_moe.h"
    if "s.rank == 0 ? 168 : 172" not in h.read_text():
        raise ValueError("expected the 168/172/172 split")
    h.write_text(once(h.read_text(), "#include <arch/rad_block_moe_q.h>", '#include "hy_moe_q.h"'))
    cpp = out / "hyv4flash.cpp"
    anchor = "    const bool dfly = s.dfly_layers > 0 && rad_ctx_draft_head(ctx);"
    cpp.write_text(once(cpp.read_text(), anchor, "    RAD_ARCH_TRY(rad_declare_plugin_words(b, 41));\n" + anchor))
    code = (out / "arch/rad_block_moe_q.h").read_text()
    anchor = "    rad_op op_router = 0,"
    code = once(code, anchor, """    rad_op cold_send = 0, cold_join = 0;
    mutable const int32_t* cold_kv = nullptr;
    // Small prompt steps still have the activation loan. The resident
    // experiment leaves those steps on the TP owners.
    bool local_prompt = false;
    bool use_fourth(int64_t n) const {
        return n <= HY41_LIMIT && (!local_prompt || n <= 8 || n > 256);
    }
""" + anchor)
    anchor = "    /* The gather last,"
    code = once(code, anchor, """    if (cold_join && use_fourth(rows))
        RAD_ISSUE_N(c_, cold_join, rows, brows(w.edn, rows * k),
                    brows(gather_inv ? w.inv : w.sorted, rows * k), brow_slice(w.ew, r0, rows, k));
""" + anchor)
    anchor = "        gather_inv = !form;"
    code = once(code, anchor, anchor + """
        if ((!g.rank || std::getenv("HY41_FOURTH_SPREAD")) && op_gather) {
            if (g.world != 3 || c.n_expert != (g.rank ? 172 : 168) || c.top_k != 16 || g.n_embd != 1536 ||
                !op_scatter || !gin_q || !gin_s || l < 1 || l > 41) return RAD_E_INVAL;
            local_prompt = HY41_LIMIT == 1024 && std::getenv("HY41_PIN_OWNER") != nullptr;
            cold_send = rw(b, RAD_OP(b, "hy41_send",
                RAD_PARAMS(RAD_RANGE("M",1,HY41_LIMIT), RAD_INT("block_id",l),RAD_INT("owner",g.rank)), RAD_NOWEIGHTS),
                {w.ids,gin_q,gin_s,w.ew}, {w.ids});
            cold_join = rw(b, RAD_OP(b, "hy41_join",
                RAD_PARAMS(RAD_RANGE("M",1,HY41_LIMIT), RAD_INT("block_id",l),RAD_INT("owner",g.rank),
                           RAD_INT("inverse",int(gather_inv))), RAD_NOWEIGHTS),
                {w.edn,grd[2],w.ew}, {w.edn,grd[2],w.ew});
            if (!cold_send || !cold_join) return RAD_E_INVAL;
        }""")
    anchor = "    bc_remote.after_route("
    code = once(code, anchor, """    if (cold_send && use_fourth(rows)) {
        RAD_ISSUE_N(c_, cold_send, rows, brow_slice(w.ids, r0, rows, k),
                    brow_slice(gin_q, r0, rows, 1536), brow_slice(gin_s, r0, rows, 12),
                    praw(cold_kv, RAD_I32, 1), brow_slice(w.ew, r0, rows, k));
        if (scatter_inv)
            RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids,r0,rows,k),
                        brows(w.sorted,rows*k), brows(w.eoff,ne+1), ecnt, brows(w.inv,rows*k));
        else
            RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids,r0,rows,k),
                        brows(w.sorted,rows*k), brows(w.eoff,ne+1), ecnt);
    }
""" + anchor)
    anchor = "inline void MoeQ::step(RadCtx* c_, const RadBatch* batch, bool ext_scatter) const {"
    code = once(code, anchor, anchor + """
    if (cold_send) {
        if (batch->n_plugin_words < 2 || !batch->plugin_words || !batch->plugin_words_h ||
            batch->plugin_words_h[1] != 0x48593431) {
            rad_step_fail(c_, "HY01 needs live KV pressure");
            return;
        }
        cold_kv = batch->plugin_words;
    }""")
    (out / "hy_moe_q.h").write_text(code.replace("HY41_LIMIT", str(rows)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--rows", type=int, choices=(8, 24, 1024), default=8)
    args = cli.parse_args()
    inject(args.out, args.rows)
