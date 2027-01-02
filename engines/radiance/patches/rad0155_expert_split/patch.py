"""`expert-split` gives every rank whole experts, also for quantised experts that are sliced by default."""
import re

from bigcherry.patcher import Edit, FilePatch

BLOCK = "arch/common/rad_block_moe_q.h"
QWEN = "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"
HY = "arch/hyv4flash/hyv4flash.cpp"
HY_COMMON = "arch/hyv4flash/hyv4flash_common.h"
HY_MOE = "arch/hyv4flash/hyv4flash_moe.h"
ENGINE = "core/engine_bringup.cpp"

# The decision every architecture shares. Without a list it changes nothing.
SHARED = """#include "bc_moe_remote_block.h"
#include <rad_expert_split.h>"""
SHARED_ANCHOR = '#include "bc_moe_remote_block.h"'
RULE_ANCHOR = """#include <string>
#include <vector>
"""
RULE = RULE_ANCHOR + r"""
/* BC_ENG29_SPLIT: a stated `expert-split` gives each rank whole experts in every weight format.
 * *given is false without a list, and the architecture keeps its own division. */
inline int bc_whole_experts(const RadBuildCtx* ctx, const char* arch, int64_t n_all, int world,
                            int rank, bool calib, int64_t* n, int64_t* base, bool* given) {
    *given = ctx->expert_split && *ctx->expert_split;
    if (!*given) return RAD_OK;
    bool listed = false;
    const char* why = world < 2 ? "it needs at least two ranks"
        : calib ? "a calibration run divides the experts itself"
        : rad_expert_split(n_all, world, rank, 2, ctx->expert_split, n, base, &listed) && listed
            ? nullptr : "it is not one even count a rank summing to the model's experts";
    if (!why) return RAD_OK;
    fprintf(stderr, "radiance: %s: --expert-split '%s': %s (%lld experts, %d ranks)\n", arch,
            ctx->expert_split, why, (long long)n_all, world);
    return RAD_E_INVAL;
}
"""

# The Qwen4 edits replace the text of rad0101, which stays required until this package is promoted.
QWEN_PROBE = r"""        // Lab candidate: the existing explicit expert-split list opts into whole experts.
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
QWEN_PROBE_NEW = r"""        bool explicit_ep = false;
        int64_t ep_count = 0, ep_base = 0;
        RAD_ARCH_TRY(bc_whole_experts(ctx, "qwen4exp", mc.n_expert, g.world, g.rank, mc.calib != 0,
                                      &ep_count, &ep_base, &explicit_ep));
        if (explicit_ep && ep_count <= kMaxProtected) {
            fprintf(stderr, "radiance: qwen4exp: --expert-split '%s': a rank needs more than %lld experts\n",
                    ctx->expert_split, (long long)kMaxProtected);
            return RAD_E_INVAL;
        }
        mc.probed_expert = explicit_ep ? ep_base
                         : whole_ep ? ep_first
                         : (g.world > 1 && mc.n_expert % g.world == 0)
                               ? (int64_t)g.rank * (mc.n_expert / g.world) : 0;"""
QWEN_EP = r"""        if (explicit_ep && !mc.expert_i8 && !mc.expert_iqr) {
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
QWEN_EP_NEW = r"""        if (explicit_ep) {
            const auto* remote = bc_moe_remote_of_build(b);
            if (bc_moe_remote_wanted_upto(remote, g.max_tok) &&
                (g.world != 2 || !mc.expert_i8 ||
                 bc_moe_remote_shadow(remote) || bc_moe_remote_mask_only(remote))) {
                fprintf(stderr, "radiance: qwen4exp: --expert-split beside helper cards needs IQ8R experts and two ranks\n");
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
QWEN_NOTE = r"""                     explicit_ep ? "experimental whole experts" :
                     mc.calib ? "calibration (each expert's Hessian is over its whole width)"
                              : "bf16 experts", g.rank,"""
QWEN_NOTE_NEW = """                     explicit_ep ? "expert-split" :
                     mc.calib ? "calibration (each expert's Hessian is over its whole width)"
                              : "bf16 experts", g.rank,"""

HY_FIELDS = "    bool experts_whole = true;"
HY_FIELDS_NEW = HY_FIELDS + """
    bool split_given = false;               /* BC_ENG29_SPLIT: expert-split states the experts */
    int64_t split_n = 0, split_base = 0;    /* this rank's count and first expert */"""
HY_CALL = "    RAD_ARCH_TRY(split_ranks(s, ctx->world_size ? ctx->world_size : 1, ctx->rank));"
HY_CALL_NEW = HY_CALL + """
    RAD_ARCH_TRY(bc_whole_experts(ctx, "hyv4flash", s.n_expert, s.world, s.rank,
                                  calib_dir() != nullptr, &s.split_n, &s.split_base, &s.split_given));"""
HY_PROBE = "        c.probed_expert = (int64_t)s.rank * (s.n_expert / s.world);"
HY_PROBE_NEW = """        c.probed_expert = s.split_given ? s.split_base : (int64_t)s.rank * (s.n_expert / s.world);"""
HY_PLACE = "        if (s.world <= 1) return RAD_OK;\n        if (whole) {"
HY_PLACE_NEW = """        if (s.world <= 1) return RAD_OK;
        if (s.split_given) {
            s.n_expert_r = s.split_n;
            s.expert_base = s.split_base;
            return RAD_OK;
        }
        if (whole) {"""

COUNT = "                if (ok && given) f.expert_count = ne;"
COUNT_NEW = COUNT + """
                /* BC_ENG29_SPLIT: an architecture that did not take the list must not start as if
                 * it had. Helper cards change what a rank declares, so their start is not judged; neither is
                 * one without a single count (mapped experts, or layers that differ). */
                if (ok && given && !cfg_.expert_helpers && wf.owned_per_layer > 0 && wf.owned_per_layer != ne) {
                    RAD_ERR("expert-split '%s': rank %d declares %lld experts a layer, not %lld; this "
                            "model's architecture does not support the list", cfg_.expert_split.c_str(),
                            r->index, (long long)wf.owned_per_layer, (long long)ne);
                    return RAD_E_UNSUPPORTED;
                }"""

EDITS = {
    BLOCK: (("include", SHARED_ANCHOR, SHARED), ("rule", RULE_ANCHOR, RULE)),
    QWEN: (("probe", QWEN_PROBE, QWEN_PROBE_NEW), ("declare", QWEN_EP, QWEN_EP_NEW),
           ("note", QWEN_NOTE, QWEN_NOTE_NEW)),
    HY_COMMON: (("fields", HY_FIELDS, HY_FIELDS_NEW),),
    HY: (("call", HY_CALL, HY_CALL_NEW),),
    HY_MOE: (("probe", HY_PROBE, HY_PROBE_NEW), ("place", HY_PLACE, HY_PLACE_NEW)),
    ENGINE: (("check", COUNT, COUNT_NEW),),
}

PATCHES = tuple(
    FilePatch(path=path, language="none", description="Whole experts from a stated expert-split", edits=tuple(
        Edit(id=f"expert-split-{name}", anchor=re.escape(old), mode="replace", text=new, guard=re.escape(new),
             expect_matches=1, max_span_lines=old.count("\n") + 1,
             rationale="Exact anchor in the pinned source. Without a list the declaration is unchanged.")
        for name, old, new in edits
    ))
    for path, edits in EDITS.items()
)
