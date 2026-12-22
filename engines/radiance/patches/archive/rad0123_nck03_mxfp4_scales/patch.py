"""NCK03: match the activation group in the gfx1100 grouped MXFP4 GEMM."""

import re

from bigcherry.patcher import Edit, FilePatch


def change(name: str, before: str, after: str) -> Edit:
    return Edit(
        id="nck03-" + name,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(after),
        expect_matches=1,
        max_span_lines=2,
        rationale="Use the declared MXFP4 activation layout and exact E8M0 decoding.",
    )


PATCHES = (
    FilePatch(
        path="libr3d/r3d_moe_gemm_mxfp4a8.hip",
        language="none",
        description="Read one activation scale per declared group, including 32-wide groups.",
        edits=(
            change(
                "doc",
                "one f32 scale per (row, 128 of K)",
                "one f32 scale per (row, 32 or 128 of K)",
            ),
            change("zero", "0x00200000u", "0x00400000u"),
            change(
                "arg",
                "int top_k, int a_sorted)",
                "int top_k, int a_sorted, bool per32)",
            ),
            change(
                "column",
                "// Fold the g32-group's scales: the weight E8M0 (per 32) and the activation f32 (per 128).",
                "const int scale_col = per32 ? b * 4 + g32 : b;",
            ),
            change(
                "fold", "rs, re, as_ld, b, lane);", "rs, re, as_ld, scale_col, lane);"
            ),
            change(
                "validate",
                "    R3dMoeTabs tw;",
                """    const long long a_group = r3d_geti_or(a, "a_group", kGroup);
    if (a_group != 32 && a_group != kGroup) return R3D_NO(RAD_E_UNSUPPORTED);
    const long long rows = c.a_sorted ? c.T : (c.T + c.top_k - 1) / c.top_k;
    if (c.a_scale->rank != 2 || c.a_scale->shape[0] < rows ||
        c.a_scale->shape[1] < c.K / a_group) return R3D_NO(RAD_E_SHAPE);
    if (c.a_scale->stride[1] != 1 || c.a_scale->stride[0] < c.K / a_group)
        return R3D_NO(RAD_E_STRIDE);
    R3dMoeTabs tw;""",
            ),
            change(
                "launch",
                "(int)c.top_k, c.a_sorted);",
                "(int)c.top_k, c.a_sorted, a_group == 32);",
            ),
        ),
    ),
)
