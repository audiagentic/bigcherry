"""Expose the existing shorter DFlash2 block for Qwen4 expert models."""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="arch/qwen4exp_fp8/qwen4exp_fp8.cpp",
        language="none",
        description="Declare the alternate DFlash2 block for load-based scheduling",
        edits=(
            Edit(
                id="rsc69-dflash2-short-block",
                anchor=r"^    o\.allow_couple = true;$",
                text="\n    o.short_block = true;",
                guard=r"^    o\.short_block = true;$",
                expect_matches=1,
                max_span_lines=1,
                rationale="Use the shared block declaration and leave the threshold to the scheduler.",
            ),
        ),
    ),

    FilePatch(
        path="tests/bc_rad0154_short_block.inc",
        language="none",
        create=True,
        description="Verify long and short passes in the Qwen4 recording builder",
        edits=(
            Edit(
                id="rsc69-short-pass-test",
                anchor=r"\A",
                mode="insert_after",
                guard=r"TEST\(qwen4exp_d2_long_and_short_passes\)",
                expect_matches=1,
                max_span_lines=1,
                rationale="Run both pass shapes on every rank, including the return to a long block.",
                text="""TEST(qwen4exp_d2_long_and_short_passes) {
    for (int world : {2, 3}) for (int rank = 0; rank < world; ++rank) {
        auto mk = with_dflash2(q4_small());
        auto meta = *mk.meta();
        meta.n_embd = 2048;
        RadBuilder b;
        declare_qwen4exp(b, meta, rank, world, 64, 4, 7, 200000);
        REQUIRE_EQ(b.drafter.block, 8);
        REQUIRE_EQ(b.drafter_short, 4);
        for (int block : {8, 4, 8}) {
            auto verify = kit(b, {block, block}, {});
            auto context = context_pass(b, *verify);
            auto query = query_pass(b, 2, block, block - 1);
            auto steps = run_passes(b, qwen4exp_fp8::step, {verify.get(), context.get(), query.get()}, rank, world);
            CHECK_PASSES(b, steps);
            CHECK(steps[2]->step_fail.empty());
            auto sel = issues_of(b, *steps[2], "dflash_select");
            REQUIRE(!sel.empty());
            CHECK_EQ(pint(b.op_of(sel.front()->op), "steps"), block - 1);
            CHECK_EQ(pint(b.op_of(sel.front()->op), "anchor_stride"), block);
        }
    }
}
""",
            ),
        ),
    ),
    FilePatch(
        path="tests/arch_test.cpp",
        language="none",
        description="Register the RSC69 block test",
        edits=(
            Edit(
                id="rsc69-short-pass-include",
                anchor=r"\Z",
                mode="insert_after",
                guard=r'#include "bc_rad0154_short_block\.inc"',
                expect_matches=1,
                max_span_lines=1,
                rationale="Register the test after the architecture helpers.",
                text='\n#include "bc_rad0154_short_block.inc"\n',
            ),
        ),
    ),
)
