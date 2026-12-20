"""MTP head pre-FC norm per sub-stream, as 2.9.0 computed it."""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="arch/qwen4exp_fp8/rad_block_mtp_hc.h",
        description="Group the MTP head's pre-FC norm per sub-stream again.",
        edits=(
            Edit(
                id="mtp-grouped-norm",
                anchor=r"^    ngroup = 1;$",
                mode="replace",
                text="    ngroup = hc.hc;",
                guard=r"^    ngroup = hc\.hc;$",
                expect_matches=1,
                rationale="Anchored on the exact upstream line; a drift fails closed.",
            ),
        ),
    ),
)
