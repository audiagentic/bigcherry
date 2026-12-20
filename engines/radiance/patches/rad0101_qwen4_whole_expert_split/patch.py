"""Experimental native whole-expert split for Qwen4; default unchanged."""
import re

from bigcherry.patcher import Edit, FilePatch

SOURCE = "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"
INCLUDE = "#include <arch/rad_block_moe_q.h>"
PROBE = """        mc.probed_expert = whole_ep ? ep_first
                         : (g.world > 1 && mc.n_expert % g.world == 0)
                               ? (int64_t)g.rank * (mc.n_expert / g.world) : 0;"""
EP = """        if (g.world > 1 && (mc.calib || mc.expert_bf16)) {
            int s;
            int64_t per = 0;
            if ((s = divide_or_fail(mc.n_expert_all, g.world, "expert_count", &per)) < 0) return s;
            mc.n_ff_exp    = g.n_ff_all;
            mc.n_expert    = per;
            mc.expert_base = (int64_t)g.rank * per;"""
NOTE = """                     mc.calib ? "calibration (each expert's Hessian is over its whole width)"
                              : "bf16 experts", g.rank,"""

PROBE_NEW = r"""        // Lab candidate: the existing explicit expert-split list opts into whole experts.
        // No list preserves the native width-sharded path. Bound the probe to this rank's run.
        const bool explicit_ep = ctx->expert_split && *ctx->expert_split;
        int64_t ep_count = 0, ep_base = 0;
        if (explicit_ep) {
            bool given = false;
            if (g.world < 2 || mc.calib ||
                !rad_expert_split(mc.n_expert, g.world, g.rank, 2, ctx->expert_split,
                                  &ep_count, &ep_base, &given) || !given ||
                ep_count <= kMaxProtected) {
                fprintf(stderr, "radiance: qwen4exp: invalid experimental whole-expert split '%s'\n",
                        ctx->expert_split);
                return RAD_E_INVAL;
            }
        }
        mc.probed_expert = explicit_ep ? ep_base
                         : whole_ep ? ep_first
                         : (g.world > 1 && mc.n_expert % g.world == 0)
                               ? (int64_t)g.rank * (mc.n_expert / g.world) : 0;"""
EP_NEW = r"""        if (explicit_ep && !mc.expert_i8 && !mc.expert_iqr) {
            fprintf(stderr, "radiance: qwen4exp: experimental expert-split requires IQ8R or IQR weights\n");
            return RAD_E_UNSUPPORTED;
        }
        if (explicit_ep) {
            const auto* remote = bc_moe_remote_of_build(b);
            if (bc_moe_remote_wanted_upto(remote, g.max_tok) &&
                (g.world != 2 || !mc.expert_i8 ||
                 bc_moe_remote_shadow(remote) || bc_moe_remote_mask_only(remote))) {
                fprintf(stderr, "radiance: qwen4exp: experimental EP hand-off requires normal IQ8R TP2\n");
                return RAD_E_UNSUPPORTED;
            }
        }
        if (g.world > 1 && (mc.calib || mc.expert_bf16 || explicit_ep)) {
            int64_t per = ep_count;
            int64_t base = ep_base;
            if (!explicit_ep) {
                const int s = divide_or_fail(mc.n_expert_all, g.world, "expert_count", &per);
                if (s < 0) return s;
                base = (int64_t)g.rank * per;
            }
            mc.n_ff_exp    = g.n_ff_all;
            mc.n_expert    = per;
            mc.expert_base = base;"""
NOTE_NEW = """                     explicit_ep ? "experimental whole experts" :
                     mc.calib ? "calibration (each expert's Hessian is over its whole width)"
                              : "bf16 experts", g.rank,"""


EDITS = (
    ("expert-split-include", INCLUDE, INCLUDE + "\n#include <arch/rad_expert_split.h>"),
    ("expert-split-probe", PROBE, PROBE_NEW),
    ("expert-split-declare", EP, EP_NEW),
    ("expert-split-note", NOTE, NOTE_NEW),
)

PATCHES = (
    FilePatch(path=SOURCE, language="none",
              description="Use existing expert-split ABI for Qwen4 whole routed experts", edits=tuple(
        Edit(id=name, anchor=re.escape(old), mode="replace", text=new,
             guard=re.escape(new), expect_matches=1, max_span_lines=old.count("\n") + 1,
             rationale="Exact pinned declaration anchor; preserve default width split, refuse unsupported EP layouts.")
        for name, old, new in EDITS
    )),
)
