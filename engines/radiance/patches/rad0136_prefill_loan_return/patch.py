"""Do not take the KV loan back for a whole prompt at admission (RUM76)."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, before, after, guard):
    return Edit(id="loan-return-" + key, mode="replace", anchor=re.escape(before), text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale="long-anchor: the whole admission block, so an upstream change to when or how much it takes back is seen")


SCHEDULER = FilePatch(path="core/sched/scheduler.cpp", language="none",
                      description="a lone long prompt takes lent KV memory back as it grows", edits=(
    edit("admission",
         "    /* Pre-reclaim the KV loan once at admission for a lone multi-chunk prefill so later chunks do\n"
         "     * not repeatedly drain the in-flight pipeline via mover.reclaim(). */\n"
         "    if (running_.empty() && r.n_computed + want < target && kv_->can_ever_fit(target))\n"
         "        (void)kv_->prereclaim(r.id, target);\n",
         "    /* BC_RUM76: a lone long prompt takes lent KV memory back chunk by chunk, as it grows. Taking it for the\n"
         "     * whole prompt here kept the lent experts off the card for the whole prefill (4 x the staged copies). */\n",
         "BC_RUM76: a lone long prompt takes lent KV memory back chunk by chunk"),
))

FAKES = FilePatch(path="tests/sched_fakes.h", language="none", description="the fake KV manager counts admission reclaims", edits=(
    edit("fake",
         "struct FakeKV : IKVManager {\n",
         "struct FakeKV : IKVManager {\n"
         "    int prereclaims = 0;   /* BC_RUM76 */\n"
         "    int prereclaim(uint64_t, int64_t) override { ++prereclaims; return RAD_OK; }\n",
         "int prereclaims = 0;   /* BC_RUM76 */"),
))

TESTS = FilePatch(path="tests/sched_test.cpp", language="none", description="no whole-prompt reclaim at admission", edits=(
    edit("test",
         "TEST(a_lone_spanned_prefill_takes_its_tail_snapshot_inside_its_last_chunk) {\n",
         "/* BC_RUM76: a lone prompt of several chunks asks for no KV beyond its chunks. */\n"
         "TEST(a_lone_long_prompt_takes_no_reclaim_for_the_whole_prompt_at_admission) {\n"
         "    Fixture f;\n"
         "    f.build(4096, 64, 512, 4096);\n"
         "    CHECK_OK(f.start());\n"
         "    const uint64_t id = f.submit(2000, 4);\n"
         "    for (int i = 0; i < 64 && f.sch.step(); ++i) f.commit_plain();\n"
         "    CHECK(f.sch.find(id) == nullptr || f.sch.find(id)->n_computed > 512);\n"
         "    CHECK_EQ(f.kv.prereclaims, 0);\n"
         "}\n\n"
         "TEST(a_lone_spanned_prefill_takes_its_tail_snapshot_inside_its_last_chunk) {\n",
         "a_lone_long_prompt_takes_no_reclaim_for_the_whole_prompt_at_admission"),
))

PATCHES = (SCHEDULER, FAKES, TESTS)
