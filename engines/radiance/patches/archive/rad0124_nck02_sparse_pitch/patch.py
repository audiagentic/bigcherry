"""Account for BatchBuilder::size_set's guard block in sparse score storage."""
import re

from bigcherry.patcher import Edit, FilePatch

BOUND = "((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;"
PATCHES = (
    FilePatch(
        path="arch/mistrallarge5/rad_block_sdsa.h",
        description="Keep the score allocation and runtime pitch check on the same padded extent.",
        language="none",
        edits=(
            Edit(
                id="nck02-score-columns",
                anchor=re.escape("    static int64_t plane_rows(const Geom& g) {\n        const int64_t c = " + BOUND),
                mode="replace",
                text="""    // BatchBuilder::size_set pads a full attention table with one guard block.
    static int64_t score_columns(const Geom& g) {
        return ((g.max_ctx + kKvBlock - 1) / kKvBlock + 1) * kKvBlock;
    }
    static int64_t plane_rows(const Geom& g) {
        const int64_t c = score_columns(g);""",
                guard=re.escape("const int64_t c = score_columns(g);"),
                expect_matches=1,
                max_span_lines=3,
                rationale="Retain the scratch byte budget with the scheduler's extra block.",
            ),
            Edit(
                id="nck02-score-stride",
                anchor=re.escape("*cols = " + BOUND),
                mode="replace",
                text="*cols = score_columns(g);",
                guard=re.escape("*cols = score_columns(g);"),
                expect_matches=1,
                max_span_lines=2,
                rationale="Use the padded width for both allocation and pitch validation.",
            ),
        ),
    ),
)
