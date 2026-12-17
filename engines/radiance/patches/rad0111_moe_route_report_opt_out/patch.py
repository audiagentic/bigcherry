"""MoeQ: an opt-out of the end-of-pass routing report.

Every MoeQ step ends in rad_route_report, and the core then flushes the pass's reported rows to a pinned host bank with a recorded
copy and an event on the compute stream. A block whose caller keeps its own per-expert counts and has no heat engine reading the
bank still pays that copy at the end of every step, and the core's own note says a copy into host memory waits for the link writes in
flight. `report_routes` (default on: unchanged behaviour) lets such a caller skip the report.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the config field and the report entry of MoeQ; a drift fails closed."

PATCHES = (
    FilePatch(
        path="arch/common/rad_block_moe_q.h",
        description="The flag and its use in the report.",
        edits=(
            Edit(
                id="route-report-flag",
                anchor=r"^\s*int\s+ext_router\s*=\s*0;$",
                mode="insert_after",
                text="""
        /* Hand each step's routing to the core's report (rad_route_report) and its end-of-pass flush to the host bank. Off for a caller
         * that keeps its own counts and has no heat engine reading the bank: the flush is a recorded copy and an event every step. */
        int     report_routes = 1;""",
                guard=r"int\s+report_routes\s*=\s*1;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="route-report-skip",
                anchor=r"^inline void MoeQ::route_report\(RadCtx\* c_\) const \{$",
                mode="insert_after",
                text="""
    if (!c.report_routes) return;""",
                guard=r"if\s*\(!c\.report_routes\)\s*return;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
        ),
    ),
)
