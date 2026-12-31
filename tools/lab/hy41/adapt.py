"""Build-time injection of overlapping expert ranges into a private Hy4.1 lab tree."""

import argparse
from pathlib import Path


def once(code, key, value, count=1):
    if code.count(key) != count:
        raise ValueError(f"Hy4.1 anchor moved: {key}")
    return code.replace(key, value)


def adapt(out, cut, occupancy=False):
    if not 0 <= cut <= 1048576:
        raise ValueError("invalid switch position")
    h = out / "hyv4flash_moe.h"
    src = h.read_text()
    src = once(src, "(s.rank ? 168 + 172 * (s.rank-1) : 0)", "hyroute::base(s.rank)", 2)
    src = once(src, "s.rank == 0 ? 168 : 172", "hyroute::count(s.rank)")
    src = once(
        src,
        "#include <arch/rad_block_moe_q.h>",
        '#include "route.h"\n#include "hy_moe_q.h"',
    )
    code = (out / "arch/rad_block_moe_q.h").read_text()
    code = once(
        code,
        "    rad_op op_router = 0,",
        """    rad_op owner_filter = 0;
    mutable const int32_t* owner_positions = nullptr;
    rad_op op_router = 0,""",
    )
    anchor = "    /* topk and scatter in one launch."
    code = once(
        code,
        anchor,
        """    if (!op_scatter || c.top_k != 16 || c.n_expert_all != 512 || g.world != 3)
        return RAD_E_INVAL;
    owner_filter = rw(b, RAD_OP(b, "hy41_owner",
        RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("owner_rank", g.rank),
                   RAD_INT("switch_at", HY_CUT)), RAD_NOWEIGHTS), {w.ids}, {w.ids});
    if (!owner_filter) return RAD_E_INVAL;

""".replace("HY_CUT", str(cut))
        + anchor,
    )
    anchor = "    bc_remote.after_route("
    code = once(
        code,
        anchor,
        """    RAD_ISSUE_N(c_, owner_filter, rows, brow_slice(w.ids, r0, rows, k),
                praw(owner_positions + r0, RAD_I32, rows));
    if (scatter_inv)
        RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt, brows(w.inv, rows*k));
    else
        RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
"""
        + anchor,
    )
    anchor = "inline void MoeQ::step(RadCtx* c_, const RadBatch* batch, bool ext_scatter) const {"
    code = once(code, anchor, anchor + "\n    owner_positions = batch->positions;")
    # The unfused path can scatter once, after the ownership filter.
    start = code.index(
        "        if (scatter_inv)", code.index("/* topk + scatter fused, or the pair.")
    )
    end = code.index("    }\n\n    /* The rotated quantisation", start)
    code = code[:start] + code[end:]
    if occupancy:
        cpp = out / "hyv4flash.cpp"
        anchor = "    const bool dfly = s.dfly_layers > 0 && rad_ctx_draft_head(ctx);"
        cpp.write_text(
            once(
                cpp.read_text(),
                anchor,
                "    RAD_ARCH_TRY(rad_declare_plugin_words(b, 41));\n" + anchor,
            )
        )
        code = once(
            code,
            "    owner_positions = batch->positions;",
            """    if (batch->n_plugin_words < 2 || !batch->plugin_words || !batch->plugin_words_h ||
        batch->plugin_words_h[1] != 0x48593431) {
        rad_step_fail(c_, "HY01 needs a batch with held KV usage");
        return;
    }
    owner_positions = batch->plugin_words;""",
        )
        code = once(
            code,
            "praw(owner_positions + r0, RAD_I32, rows)",
            "praw(owner_positions, RAD_I32, 1)",
        )
    (out / "hy_moe_q.h").write_text(code)
    (out / "route.h").write_bytes(Path(__file__).with_name("route.h").read_bytes())
    h.write_text(src)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("cut", type=int)
    cli.add_argument("--occupancy", action="store_true")
    args = cli.parse_args()
    adapt(args.out, args.cut, args.occupancy)
