"""A prompt-processing pass credits expert heat, as it did before 2.11.0.

2.11.0 passes the pass's prefill flag to the heat engine, which then skips credit and decay. With experts streamed from host
memory a long prompt then cannot warm the experts it uses, and reads about as many bytes again.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="core/engine.cpp",
        description="Credit expert heat on prompt-processing passes.",
        edits=(
            Edit(
                id="heat-credit-prefill",
                anchor=r"^        r\.heat\.observe\(hr\.layer, hr\.h, n_ex, reps > 1 \? \(float\)reps : 1\.0f, pf\);$",
                mode="replace",
                text="        r.heat.observe(hr.layer, hr.h, n_ex, reps > 1 ? (float)reps : 1.0f, false);",
                guard=r"reps > 1 \? \(float\)reps : 1\.0f, false\);",
                expect_matches=1,
                rationale="Anchored on the exact upstream line; a drift fails closed.",
            ),
        ),
    ),
)
