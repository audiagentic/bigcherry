"""The sparse-attention scoring op selects the tuned library row, as in 2.9.0.

2.11.0 adds a generic fallback row for it that matches up to eight heads and is ordered ahead of the tuned library,
so on gfx11 the slower fallback wins selection and the cost grows with context depth.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="libgeneric/gen_rows.cpp",
        description="Make the generic qsa_score row match no head count.",
        edits=(
            Edit(
                id="qsa-score-generic-off",
                anchor=r'C_GE\("heads", 1\), C_LE\("heads", 8\),\n\s*C_GE\("blocks", 1\), C_IN\("dtype", "bf16"\),',
                mode="replace",
                text='C_GE("heads", 1), C_LE("heads", 0),\n    C_GE("blocks", 1), C_IN("dtype", "bf16"),',
                guard=r'C_LE\("heads", 0\),\n\s*C_GE\("blocks", 1\)',
                expect_matches=1,
                rationale="Exact constraint lines of the generic qsa_score row; a drift fails closed.",
            ),
        ),
    ),
)
