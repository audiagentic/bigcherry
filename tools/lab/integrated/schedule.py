"""Generate a local expert schedule for the composed MoeQ graph.

Each TP rank keeps its own routed weights and sorted route buffers. The
shared FFN may use lane 1 between route completion and the local gather.
No mailbox, extra model allocation or host wait is needed.
"""


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"MoeQ schedule anchor drift: {old}")
    return source.replace(old, new)


def schedule(source, mode):
    if mode == "native":
        return source
    if mode not in ("parallel", "early", "down"):
        raise ValueError(mode)
    if mode == "parallel":
        # The block already marks shared outputs concurrent. Protect shared
        # inputs too, including both forms of the normalised activation.
        mark = "        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sgu));"
        source = once(source, mark, mark + """
        for (auto input : {w.h.x, w.h.q, w.h.s, w.h.q8, w.h.s8})
            if (input) RAD_ARCH_TRY(rad_buf_concurrent(b, input));""")
    anchor = "    const bool shared = op_sgate != 0;"
    code = """
    // Only complete small passes. Pipelined pieces already own lane 1.
    const bool local = shared && own_ar && !beside && !ct_posted &&
        !sh_first && !split_on && r0 == 0 && rows == T && T <= 8;
    if (local) {
        if (layer == 0) {
            static std::atomic<unsigned> seen{0};
            if (!(seen.fetch_or(1u << g.rank) & (1u << g.rank)))
                std::fprintf(stderr, "ENG33 MODE rank=%d experts=%lld first=%lld gu=%u dn=%u\\n",
                    g.rank, (long long)c.n_expert, (long long)c.expert_base,
                    unsigned(w_gu[0]), unsigned(w_dn[0]));
        }
        BEGIN_SIDE
        shared_up(c_, T, r0, rows,
                  (rfused && router_fused_gate) || (sfused && sigmoid_scatter_gate));
        if (!(op_sh_gated && rows <= sh_gated_rows))
            gq_sh.step(c_, w.sgu, T, r0, rows);
        DOWN
        END_SIDE
    }
"""
    parallel = mode == 'parallel'
    code = code.replace("MODE", mode).replace("BEGIN_SIDE", """
        if (rad_lane(c_, 1) < 0 || rad_lane_join(c_, 0, 1) < 0) {
            rad_lane(c_, 0);
            rad_step_fail(c_, "expert schedule: shared lane unavailable");
            return;
        }""" if parallel else "")
    code = code.replace("END_SIDE", """
        if (rad_lane(c_, 0) < 0) {
            rad_step_fail(c_, "expert schedule: cannot restore routed lane");
            return;
        }""" if parallel else "")
    code = code.replace("DOWN", "" if mode == "down" else
                        "sh_down.step(c_, w.sff, w.sout, T, r0, rows);")
    start = source.index(anchor, source.index("inline void MoeQ::pass_experts("))
    at = source.index("    const int first_local", start)
    source = source[:at] + code + source[at:]
    source = once(source, "if (shared && !sh_first)", "if (shared && !local && !sh_first)")
    source = once(source, "if (shared && !(op_sh_gated", "if (shared && !local && !(op_sh_gated")
    if mode != "down":
        source = once(source, "if (sh_dn_first)", "if (!local && sh_dn_first)")
        source = once(source, "if (shared && !sh_dn_first)", "if (shared && !local && !sh_dn_first)")
    if parallel:
        end = "    /* The calibration tap reads the GEMMs"
        source = once(source, end, """
    if (local && rad_lane_join(c_, 1, 0) < 0) {
        rad_step_fail(c_, "expert schedule: shared result unavailable");
        return;
    }
""" + end)
    return source
