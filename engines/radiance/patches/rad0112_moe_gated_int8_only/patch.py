"""MoeQ: the fused gate_up form of the expert step is for int8 experts only.

Radiance 2.10 declares `moe_gemm_q_gated` whenever the cohort's activation dtype is `i8a8h`. IQR experts are served with that
activation dtype too, the op's one row reads int8 codes, and the declaration is required, so an IQR model (engine or helper)
fails to declare instead of taking the unfused form. The CPU tail in the same block already tests the format number.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="arch/common/rad_block_moe_q.h",
        description="Fuse gate_up only for format 10 (int8 codes).",
        edits=(
            Edit(
                id="moe-gated-int8-only",
                anchor=r"^    if \(cohorts\.size\(\) == 1 && cohorts\[0\]\.len >= 2 && ncls == 2 && !c\.cyclic6 && prot\.empty\(\) && gu == 2 &&$",
                mode="insert_after",
                text="""
        cohorts[0].s[0].f == 10 && cohorts[0].s[1].f == 10 &&   /* BigCherry rad0112: int8 codes, not IQR */""",
                guard=r"BigCherry rad0112",
                expect_matches=1,
                rationale="Anchored on the first line of the fusion condition; a drift fails closed.",
            ),
        ),
    ),
)
