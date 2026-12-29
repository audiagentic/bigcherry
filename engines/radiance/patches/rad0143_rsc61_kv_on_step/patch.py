"""RSC61 fix 2: where a further queue slows the expert prefetch, the KV tiers copy on the step's own stream."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, before, after, guard):
    return Edit(id="rsc61-onstep-" + key, mode="replace", anchor=re.escape(before), text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale="long-anchor: the whole block, so an upstream change to it is seen")


HEADER = FilePatch(path="core/runtime/tierexec.h", language="none", description="copies on the step's stream", edits=(
    edit("use",
         "    std::string report() const { return report_; }\n",
         """    std::string report() const { return report_; }

    /* BC_RSC61: whether the tiers copy on the step's stream: only with the tiers on, no engine handing KV to another
     * (its thread may not use that stream), and every rank's mover on the compute stream with its expert prefetch
     * open. A rank is {mover shares the compute stream, prefetch open}; over several ranks no prefetch opens. */
    static bool on_step_stream(bool tiers, bool handoff, const std::vector<std::pair<bool, bool>>& ranks) {
        if (!tiers || handoff || ranks.empty()) return false;
        for (const auto& r : ranks)
            if (!r.first || !r.second) return false;
        return true;
    }
    /* Copies go on `compute`, which device_init() takes and does not own: for a card where a further queue slows
     * the prefetch. Before the first copy; false when a stream is already chosen. close() before the stream dies. */
    bool use_compute_stream(RadStream compute) {
        if (!enabled_ || !entry_bytes_ || shared_ || stream_ || own_stream_ || !compute) return false;
        shared_ = compute;
        on_compute_ = true;
        return true;
    }
    bool on_compute_stream() const { return on_compute_; }
    /* The entries of one copy made beside a step: one batch on the step's stream, where the next step waits for it. A
     * flush, a save and an export wait anyway and keep the whole `max_copy`. */
    static int64_t beside_batch(int64_t max_copy, int max_batch, bool on_step) {
        return on_step ? std::min<int64_t>(max_copy, max_batch) : max_copy;
    }
    /* What one batch of staging holds. */
    int     max_batch() const { return max_batch_; }
    int64_t batch_bytes() const { return (int64_t)max_batch_ * entry_bytes_; }
""", "static bool on_step_stream("),
    edit("member",
         "    bool      own_stream_ = false;\n",
         "    bool      own_stream_ = false;\n    bool      on_compute_ = false;   /* BC_RSC61: shared_ is the step's stream */\n",
         "bool      on_compute_ = false;"),
))

EXEC = FilePatch(path="core/runtime/tierexec.cpp", language="none", description="no event on the same stream", edits=(
    edit("order",
         """    } else {
        TIER_TRY(rad_event_record(ev_compute_, compute), "ordering the copy after the step");
""",
         """    } else if (compute != stream_) {   /* BC_RSC61: on the step's own stream, stream order is enough */
        TIER_TRY(rad_event_record(ev_compute_, compute), "ordering the copy after the step");
""", "BC_RSC61: on the step's own stream"),
    edit("restore",
         "        (compute && rad_event_wait(compute, ev_restore_) != RAD_OK)) {\n",
         "        (compute && compute != stream_ && rad_event_wait(compute, ev_restore_) != RAD_OK)) {   /* BC_RSC61: no wait on itself */\n",
         "BC_RSC61: no wait on itself"),
    edit("close",
         "    stream_ = nullptr; shared_ = nullptr; own_stream_ = false;\n",
         "    stream_ = nullptr; shared_ = nullptr; own_stream_ = false;\n    on_compute_ = false;   /* BC_RSC61 */\n",
         "on_compute_ = false;   /* BC_RSC61 */"),
    edit("comment",
         """     * and a fourth hardware queue costs about 13 ms per decode step. Never the step's own
     * stream, or a copy out would become a dependency of the next token. */
""",
         """     * and a fourth hardware queue costs about 13 ms per decode step. The step's own stream only by
     * use_compute_stream() (BC_RSC61), where the next step then waits for a copy. */
""", "use_compute_stream() (BC_RSC61)"),
))

BRINGUP = FilePatch(path="core/engine_bringup.cpp", language="none", description="choose the stream after the prefetch opens", edits=(
    edit("choose",
         "    /* The CPU tail (core/runtime/cputail.h): off unless RADIANCE_CPU_TAIL=1, and under\n",
         """    /* BC_RSC61: with the prefetch's queue open, a queue for the tiers' copies beside it slows the decode step (the
     * two together, not either alone). The copies then go on the step's stream, one batch a pass. */
    {
        std::vector<std::pair<bool, bool>> streams;
        for (auto& r : ranks_) streams.emplace_back(r->mover.shares_compute_stream(), r->ctx.xp_on());
        if (TierExec::on_step_stream(pump_ != nullptr, cfg_.handoff_pool_mib > 0 || cfg_.handoff_p2p_mib > 0, streams)) {
            bool all = true;
            for (auto& r : ranks_) all = r->tierx.use_compute_stream(r->ctx.stream()) && all;
            if (all) {
                pump_->max_beside = TierExec::beside_batch(pump_->max_copy, ranks_[0]->tierx.max_batch(), true);
                RAD_INFO("kv tiers: copies go on the step's stream, %.1f MiB beside a step, so the expert prefetch keeps its "
                         "queue to itself", (double)ranks_[0]->tierx.batch_bytes() / 1048576.0);
            }
        }
    }
    /* The CPU tail (core/runtime/cputail.h): off unless RADIANCE_CPU_TAIL=1, and under
""", "TierExec::on_step_stream("),
))

ENGINE = FilePatch(path="core/engine.cpp", language="none", description="close before the context gives up its stream", edits=(
    edit("teardown",
         """                      r->index, rad_dev_last_error());
            r->ctx.shutdown();
""",
         """                      r->index, rad_dev_last_error());
            /* BC_RSC61: an executor on the step's stream is closed while that stream still exists. */
            if (r->tierx.on_compute_stream()) {
                (void)rad_dev_set(r->device);
                r->tierx.close();
            }
            r->ctx.shutdown();
""", "BC_RSC61: an executor on the step's stream"),
))

PRIV = FilePatch(path="core/engine_priv.h", language="none", description="the size of a copy beside a step", edits=(
    edit("field",
         "    int64_t              max_copy = 0;\n",
         "    int64_t              max_copy = 0;\n    int64_t              max_beside = 0;   /* BC_RSC61: beside a step */\n",
         "max_beside = 0;"),
))

PUMP = FilePatch(path="core/engine_kv.cpp", language="none", description="a copy beside a step is a whole one by default", edits=(
    edit("default",
         "                        max_copy, TierExec::kBatchesPerCopy * (int64_t)max_batch);\n",
         "                        max_copy, TierExec::kBatchesPerCopy * (int64_t)max_batch);\n"
         "                    pump_->max_beside = pump_->max_copy;   /* BC_RSC61 */\n",
         "pump_->max_beside = pump_->max_copy;"),
))

TICK = FilePatch(path="core/engine.cpp", language="none", description="only the copy beside a step is small", edits=(
    edit("tick",
         "                    lead.prefix.plan_writeback(P.max_copy, &P.copy,\n",
         """                    int64_t limit = P.max_beside;
                    if (limit < P.max_copy && next == NextStep::Prefill)
                        limit = sched_.prefill_copy_limit_held(limit, P.max_copy, lead.prefix.block_size());
                    lead.prefix.plan_writeback(limit, &P.copy,
""",
         "sched_.prefill_copy_limit_held("),
))

TESTS = FilePatch(path="tests/mem_test.cpp", language="none", description="the tier transfer on the step's stream", edits=(
    edit("case",
         "    bool empty_leader = false;          /* rank 0 holds no KV; the last rank does */\n};\n",
         "    bool empty_leader = false;          /* rank 0 holds no KV; the last rank does */\n"
         "    bool on_step = false;               /* BC_RSC61: copies on the compute stream */\n};\n",
         "bool on_step = false;"),
    edit("use",
         "        x.back()->set_verify(tc.verify ? tc.verify_every : 0);   /* BC_RSC26_TIER_VERIFY_SET */\n",
         "        x.back()->set_verify(tc.verify ? tc.verify_every : 0);   /* BC_RSC26_TIER_VERIFY_SET */\n"
         "        if (tc.on_step) {   /* BC_RSC61 */\n"
         "            REQUIRE(x.back()->use_compute_stream(compute[(size_t)r]));\n"
         "            REQUIRE(!x.back()->use_compute_stream(compute[(size_t)r]));\n"
         "        }\n"
         "        CHECK_EQ(x.back()->on_compute_stream(), tc.on_step);\n",
         "REQUIRE(x.back()->use_compute_stream("),
    edit("restored",
         "    /* The host copy stays, so the entries are clean on landing. */\n",
         "    /* BC_RSC61: on the step's stream the restore's event is still recorded. Asked only now, after the bytes were\n"
         "     * compared: a host wait before that would hide a reader left unordered. */\n"
         "    if (tc.on_step)\n"
         "        for (int r = 0; r < world; ++r) CHECK_OK(x[(size_t)r]->quiesce_restore());\n"
         "    /* The host copy stays, so the entries are clean on landing. */\n",
         "BC_RSC61: on the step's stream the restore's event"),
    edit("closed",
         """    for (auto& xp : x) xp->close();
    if (shared) {
""",
         """    for (auto& xp : x) xp->close();
    for (int r = 0; r < world; ++r) {   /* BC_RSC61: close() leaves a stream it did not make alive */
        CHECK(!x[(size_t)r]->on_compute_stream());
        CHECK_OK(rad_stream_sync(compute[(size_t)r]));
    }
    if (shared) {
""", "BC_RSC61: close() leaves a stream"),
    Edit(id="rsc61-onstep-tests", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='#include "bc_rad0143_mem_test.inc"\n', guard=re.escape('#include "bc_rad0143_mem_test.inc"'),
         rationale="the on-step tests: one line at the end, so no upstream change can move it"),
))

TEST_FILE = FilePatch(path="tests/bc_rad0143_mem_test.inc", language="none", create=True, description="the KV tiers on the step stream", edits=(
    Edit(id="rsc61-onstep-test-file", anchor=r"\A", mode="insert_after", guard=re.escape("/* BC_RSC61: where the copies go, and the same bytes there and back on the step's stream. */"), text=(
    "/* BC_RSC61: where the copies go, and the same bytes there and back on the step's stream. */\n"
    'TEST(kv_tiers_copy_on_the_step_stream_only_beside_an_open_prefetch) {\n'
    '    const std::vector<std::pair<bool, bool>> one{{true, true}};\n'
    '    CHECK(TierExec::on_step_stream(true, false, one));\n'
    '    CHECK(!TierExec::on_step_stream(false, false, one));                         /* no tiers */\n'
    '    CHECK(!TierExec::on_step_stream(true, true, one));                           /* a handoff */\n'
    '    CHECK(!TierExec::on_step_stream(true, false, {{true, false}}));              /* no prefetch */\n'
    '    CHECK(!TierExec::on_step_stream(true, false, {{false, true}}));              /* the mover kept its stream */\n'
    '    CHECK(!TierExec::on_step_stream(true, false, {{true, false}, {true, false}}));   /* tensor parallel */\n'
    '}\n'
    'TEST(kv_tiers_copy_one_batch_beside_a_step_only_on_its_stream) {\n'
    '    CHECK_EQ(TierExec::beside_batch(64, 16, true), 16);\n'
    '    CHECK_EQ(TierExec::beside_batch(8, 16, true), 8);\n'
    '    CHECK_EQ(TierExec::beside_batch(64, 16, false), 64);\n'
    '}\n'
    'TEST(kv_tiers_on_the_step_stream_move_the_same_bytes) {\n'
    '    for (const bool fragment : {false, true})\n'
    '        for (const bool verify : {false, true}) {\n'
    '            TransferCase tc;\n'
    '            tc.on_step = true;\n'
    '            tc.fragment = fragment;\n'
    '            tc.verify = verify;\n'
    '            run_transfer(tc);\n'
    '        }\n'
    '    TransferCase tc;\n'
    '    tc.on_step = true;\n'
    '    tc.mixed = true;\n'
    '    tc.verify = true;\n'
    '    tc.corrupt_rank = 0;\n'
    '    run_transfer(tc);\n'
    '}\n'
    )),
))

PATCHES = (HEADER, EXEC, BRINGUP, ENGINE, PRIV, PUMP, TICK, TESTS, TEST_FILE)
