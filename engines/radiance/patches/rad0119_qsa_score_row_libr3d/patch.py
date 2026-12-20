"""The sparse-attention scoring op selects the tuned library row, as in 2.9.0.

2.11.0 adds a generic fallback row for it that matches up to eight heads and is ordered ahead of the tuned library,
so on gfx11 the slower fallback wins selection and the cost grows with context depth.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="libgeneric/gen_rows.cpp",
        description="Add a head-count bound of zero to the generic qsa_score row so it matches nothing.",
        edits=(
            Edit(
                id="qsa-score-generic-off",
                anchor=r"^static const RadConstraint cQsaScoreBf16\[\] = \{$",
                mode="replace",
                text='static const RadConstraint cQsaScoreBf16[] = {\n    C_LE("heads", 0),',
                guard=r"cQsaScoreBf16\[\] = \{\n\s*C_LE\(\s*,\s*0\),",
                expect_matches=1,
                rationale="Exact constraint lines of the generic qsa_score row; a drift fails closed.",
            ),
        ),
    ),
)
