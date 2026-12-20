"""MoE down projection: the routed-row thresholds of 2.9.0 for splitting into column tiles.

2.11.0 splits from 24 rows, which at two ranks halves the workgroups of a few-token pass.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the exact upstream line; a drift fails closed."


def _line(name, old, new):
    return Edit(id="moe-down-" + name.lower(), anchor=rf"^constexpr long long kMoeDownDec{name}Rows = {old};$",
                mode="replace", text=f"constexpr long long kMoeDownDec{name}Rows = {new};",
                guard=rf"kMoeDownDec{name}Rows = {new};", expect_matches=1, rationale=RATIONALE)


PATCHES = (
    FilePatch(
        path="libr4d/r4d_moe.hip",
        description="Restore the MoE down-projection tile thresholds.",
        edits=(_line("G2", 24, 200), _line("G4", 120, 480)),
    ),
)
