"""Supply the global expert count only for unsliced sorted MXFP4 down calls."""

import re

from bigcherry.patcher import Edit, FilePatch


def edit(tag, old, new):
    # A dedicated marker makes insertion edits idempotent even when they retain the anchor.
    marker = "NCK26_" + tag.upper().replace("-", "_")
    return Edit(
        id="nck26-" + tag,
        anchor=re.escape(old),
        mode="replace",
        text="/* " + marker + " */ " + new,
        guard=re.escape("/* " + marker + " */"),
        expect_matches=1,
        max_span_lines=6,
    )


EXPERT_SCHEMA = FilePatch(
    path="abi/rad_op_schemas.h",
    language="none",
    description="Optional global expert count for the sorted down projection",
    edits=(
        edit(
            "down-schema",
            'static const RadParamSpec kRadSp_150[] = { RAD_SP_I("M"),',
            'static const RadParamSpec kRadSp_150[] = { RAD_SP_I("M"), RAD_SP_IO("experts_total"),',
        ),
    ),
)

EXPERT_COUNT = FilePatch(
    path="arch/common/rad_block_moe_q.h",
    language="none",
    description="Give the sorted down projection its global expert count",
    edits=(
        edit(
            "down-param",
            'bool no_zero_tail = false) {',
            'bool no_zero_tail = false, bool down_mx = false) {',
        ),
        edit(
            "down-total",
            'if (no_zero_tail) ps.push_back(RAD_INT("no_zero_tail", 1));',
            'if (no_zero_tail) ps.push_back(RAD_INT("no_zero_tail", 1));\n'
            '        if (down_mx) ps.push_back(RAD_INT("experts_total", c.n_expert_all));',
        ),
        edit(
            "down-mx",
            '(ep_no_tail || !is_last_co) && co.s[1].f == 8);',
            '(ep_no_tail || !is_last_co) && co.s[1].f == 8,\n'
            '                     cohorts.size() == 1 && co.base == 0 && co.len == c.n_expert &&\n'
            '                     dtype && !std::strcmp(dtype, "mxfp4a8"));',
        ),
    ),
)

PATCHES = (EXPERT_SCHEMA, EXPERT_COUNT)
