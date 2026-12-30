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
    if mode == "inline":
        # Keep native interleaving and queue ordering. Only table ownership
        # changes relative to the split-phase control.
        return own_tables(source)
    if mode not in ("parallel", "early", "down", "routed"):
        raise ValueError(mode)
    if mode in ("parallel", "routed"):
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
    parallel = mode in ("parallel", "routed")
    begin = """
        if (rad_lane(c_, 1) < 0 || rad_lane_join(c_, 0, 1) < 0) {
            rad_lane(c_, 0);
            rad_step_fail(c_, "expert schedule: second lane unavailable");
            return;
        }"""
    if mode == "routed":
        # Record the route barrier before either consumer runs.
        begin += """
        if (rad_lane(c_, 0) < 0) {
            rad_step_fail(c_, "expert schedule: dense lane unavailable");
            return;
        }"""
    routed_lane = int(mode == "routed")
    switch = f"""
        if (rad_lane(c_, {routed_lane}) < 0) {{
            rad_step_fail(c_, "expert schedule: cannot select routed lane");
            return;
        }}"""
    code = code.replace("MODE", mode).replace("BEGIN_SIDE", begin if parallel else "")
    code = code.replace("END_SIDE", switch if parallel else "")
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
        restore = "rad_lane(c_, 0) < 0 || " if routed_lane else ""
        source = once(source, end, f"""
    if (local && ({restore}rad_lane_join(c_, 1, 0) < 0)) {{
        rad_step_fail(c_, "expert schedule: second lane result unavailable");
        return;
    }}
""" + end)
    if mode == "routed":
        source = own_tables(source)
    return source


def own_tables(source):
    """Give the executor the four handle tables after graph construction.

    The resident bytes and promotion state stay with the engine allocator.
    Only graph-local handles move. Wide and split passes borrow the same
    tables and keep their original execution order.
    """
    fields = "    std::vector<rad_weight> w_gu, w_gus, w_dn, w_dns;"
    source = once(source, fields, fields + """
    struct ExpertTables {
        std::vector<rad_weight> gu, gus, dn, dns;
    } routed_tables;""")
    end = "        xp.count_at = xp_count_at.data();\n    }\n    return RAD_OK;"
    source = once(source, end, """        xp.count_at = xp_count_at.data();
    }
    if (!c.expert_i8 || !ne || w_gu.size() != (size_t)ne || w_dn.size() != (size_t)ne ||
        w_gus.size() != (size_t)ne || w_dns.size() != (size_t)ne || !routed_tables.gu.empty())
        return RAD_E_UNSUPPORTED;
    for (size_t i = 0; i < w_gu.size(); ++i)
        if (!w_gu[i] || !w_dn[i] || !w_gus[i] || !w_dns[i]) return RAD_E_INVAL;
    routed_tables.gu.swap(w_gu);
    routed_tables.gus.swap(w_gus);
    routed_tables.dn.swap(w_dn);
    routed_tables.dns.swap(w_dns);
    if (layer == 0)
        std::fprintf(stderr, "ENG33 tables rank=%d owned=%zu previous=%zu\\n",
                     g.rank, routed_tables.gu.size(), w_gu.size());
    return RAD_OK;""")
    anchor = "inline void MoeQ::pass_experts("
    at = source.index("{", source.index(anchor)) + 1
    return source[:at] + """
    const auto& w_gu = routed_tables.gu;
    const auto& w_gus = routed_tables.gus;
    const auto& w_dn = routed_tables.dn;
    const auto& w_dns = routed_tables.dns;
""" + source[at:]
