"""RSC26: how many of an admitted request's cached tokens came back from the host tier, counted once per admission."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str, rationale: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1, rationale=rationale)


RUNS = "std::vector<std::pair<int64_t, int64_t>>"

PREFIX_H = FilePatch(path="core/mem/prefix.h", language="none", description="restorable_from names each entry's block", edits=(
    _edit("host-tokens-at-decl",
          "                                           int64_t fit = INT64_MAX, bool* cut = nullptr) const;\n",
          "                                           int64_t fit = INT64_MAX, bool* cut = nullptr,\n"
          "                                           /* BC_RSC26_HOST_TOKENS_AT: each returned entry's block on the chain */\n"
          "                                           std::vector<int64_t>* at_out = nullptr) const;\n",
          "BC_RSC26_HOST_TOKENS_AT", "the restorable_from declaration"),
))

PREFIX_CPP = FilePatch(path="core/mem/prefix.cpp", language="none", description="restorable_from names each entry's block", edits=(
    _edit("host-tokens-at-def",
          "                                                    int64_t fit, bool* cut) const {\n"
          "    std::vector<BlockHash> out;\n"
          "    if (cut) *cut = false;\n",
          "                                                    int64_t fit, bool* cut,\n"
          "                                                    std::vector<int64_t>* at_out) const {\n"
          "    std::vector<BlockHash> out;\n"
          "    if (cut) *cut = false;\n"
          "    if (at_out) at_out->clear();   /* BC_RSC26_HOST_TOKENS_AT_DEF */\n",
          "BC_RSC26_HOST_TOKENS_AT_DEF", "the restorable_from definition"),
    _edit("host-tokens-at-whole",
          "    if (out.empty() || (int64_t)out.size() <= fit) return out;\n",
          "    if (out.empty() || (int64_t)out.size() <= fit) {\n"
          "        if (at_out) *at_out = at;   /* BC_RSC26_HOST_TOKENS_AT_WHOLE */\n"
          "        return out;\n"
          "    }\n",
          "BC_RSC26_HOST_TOKENS_AT_WHOLE", "the uncut return"),
    _edit("host-tokens-at-cut",
          "    out.resize((size_t)keep);\n    return out;\n",
          "    out.resize((size_t)keep);\n"
          "    if (at_out) at_out->assign(at.begin(), at.begin() + keep);   /* BC_RSC26_HOST_TOKENS_AT_CUT */\n"
          "    return out;\n",
          "BC_RSC26_HOST_TOKENS_AT_CUT", "the cut return"),
))

MEM_IFACE = FilePatch(path="core/sched/mem_iface.h", language="none", description="the restored token runs", edits=(
    _edit("host-tokens-iface",
          "    /* A step's admissions begin; the last step's lookup results have been consumed. */\n"
          "    virtual void begin_step() {}\n",
          "    /* BC_RSC26_HOST_TOKENS_IFACE: the prompt token ranges [lo, hi) the last restore() brought back from the\n"
          "     * host and the cache took back, handed over once. The scheduler charges the part a hit uses. */\n"
          "    virtual " + RUNS + " take_restored_runs() { return {}; }\n"
          "    /* A step's admissions begin; the last step's lookup results have been consumed. */\n"
          "    virtual void begin_step() {}\n",
          "BC_RSC26_HOST_TOKENS_IFACE", "next to restore() in IPrefixCache"),
    _edit("host-tokens-binding",
          "    RestoreResult restore(const Request& r, bool whole_only) override {\n"
          "        return restore_fn ? restore_fn(r, whole_only) : RestoreResult::Whole;\n"
          "    }\n",
          "    RestoreResult restore(const Request& r, bool whole_only) override {\n"
          "        return restore_fn ? restore_fn(r, whole_only) : RestoreResult::Whole;\n"
          "    }\n"
          "    /* BC_RSC26_HOST_TOKENS_BINDING: filled by restore_fn, taken by the scheduler after restore(). */\n"
          "    " + RUNS + " restored_runs;\n"
          "    " + RUNS + " take_restored_runs() override {\n"
          "        " + RUNS + " out = std::move(restored_runs);\n"
          "        restored_runs.clear();\n"
          "        return out;\n"
          "    }\n",
          "BC_RSC26_HOST_TOKENS_BINDING", "PCBinding::restore"),
    _edit("host-tokens-plan-sig",
          "                                        RestoreResult* res = nullptr) {\n"
          "        if (res) *res = RestoreResult::Whole;\n",
          "                                        RestoreResult* res = nullptr,\n"
          "                                        std::vector<int64_t>* at = nullptr) {   /* BC_RSC26_HOST_TOKENS_PLAN */\n"
          "        if (res) *res = RestoreResult::Whole;\n",
          "BC_RSC26_HOST_TOKENS_PLAN", "restore_plan's signature"),
    _edit("host-tokens-plan-first",
          "        std::vector<BlockHash> want = m->restorable_from(r.prompt, mm_);\n",
          "        /* BC_RSC26_HOST_TOKENS_ELIGIBLE: restore only blocks an admission could reuse. probe() is the deepest\n"
          "         * surviving snapshot on a hybrid model (the matched prefix otherwise); host blocks past it would be\n"
          "         * promoted and then recomputed, so the plan stops before the entry that snapshot ends at. */\n"
          "        auto eligible = [&](int64_t fit, bool* cut_out) -> std::vector<BlockHash> {\n"
          "            std::vector<int64_t> pos;\n"
          "            std::vector<BlockHash> keys = m->restorable_from(r.prompt, mm_, fit, cut_out, &pos);\n"
          "            const int64_t depth = keys.empty() ? 0 : m->probe(r.prompt, mm_, (int64_t)r.prompt.size(), nullptr);\n"
          "            const int64_t last_entry = depth / std::max<int64_t>(m->block_size(), 1);\n"
          "            const size_t n = (size_t)(std::lower_bound(pos.begin(), pos.end(), last_entry) - pos.begin());\n"
          "            if (n < keys.size()) { keys.resize(n); pos.resize(n); }\n"
          "            if (at) *at = std::move(pos);\n"
          "            return keys;\n"
          "        };\n"
          "        std::vector<BlockHash> want = eligible(INT64_MAX, nullptr);   /* BC_RSC26_HOST_TOKENS_P1 */\n",
          "BC_RSC26_HOST_TOKENS_P1", "the first chain read"),
    _edit("host-tokens-plan-whole",
          "            want = m->restorable_from(r.prompt, mm_);\n",
          "            want = eligible(INT64_MAX, nullptr);   /* BC_RSC26_HOST_TOKENS_P2 */\n",
          "BC_RSC26_HOST_TOKENS_P2", "the whole_only re-read"),
    _edit("host-tokens-plan-cut",
          "        want = m->restorable_from(r.prompt, mm_, m->restore_room(), &cut);\n",
          "        want = eligible(m->restore_room(), &cut);   /* BC_RSC26_HOST_TOKENS_P3 */\n",
          "BC_RSC26_HOST_TOKENS_P3", "the cut re-read"),
))

ENGINE = FilePatch(path="core/engine.cpp", language="none", description="record the rebound token runs", edits=(
    _edit("host-tokens-engine-plan",
          "            const std::vector<BlockHash> want = b->restore_plan(\n"
          "                req, cvec_salt_for(req.sp.use_control_vector), whole_only, &res);\n",
          "            /* BC_RSC26_HOST_TOKENS_ENGINE: which chain block each entry is, and which entries came back. */\n"
          "            b->restored_runs.clear();\n"
          "            std::vector<int64_t> at;\n"
          "            std::vector<size_t> back;\n"
          "            const std::vector<BlockHash> want = b->restore_plan(\n"
          "                req, cvec_salt_for(req.sp.use_control_vector), whole_only, &res, &at);\n",
          "BC_RSC26_HOST_TOKENS_ENGINE", "restore_fn's plan"),
    _edit("host-tokens-engine-rebound",
          "                const int rb = pc.rebind(j.key, j.blocks);\n",
          "                const int rb = pc.rebind(j.key, j.blocks);\n"
          "                if (rb == RAD_OK) back.push_back(i);   /* BC_RSC26_HOST_TOKENS_BACK */\n",
          "BC_RSC26_HOST_TOKENS_BACK", "after each rebind"),
    _edit("host-tokens-engine-runs",
          "            ranks_[0]->tiers.note_restore((int64_t)(rad_mono_ns() - t0));\n",
          "            /* BC_RSC26_HOST_TOKENS_RUNS: the rebound entries as prompt token ranges, adjacent ones merged. */\n"
          "            if (at.size() >= jobs.size()) {\n"
          "                const int64_t bs = pc.block_size();\n"
          "                for (const size_t i : back) {\n"
          "                    const int64_t lo = at[i] * bs, hi = lo + bs;\n"
          "                    if (!b->restored_runs.empty() && b->restored_runs.back().second == lo)\n"
          "                        b->restored_runs.back().second = hi;\n"
          "                    else\n"
          "                        b->restored_runs.emplace_back(lo, hi);\n"
          "                }\n"
          "            }\n"
          "            ranks_[0]->tiers.note_restore((int64_t)(rad_mono_ns() - t0));\n",
          "BC_RSC26_HOST_TOKENS_RUNS", "before note_restore"),
))

SCHED_H = FilePatch(path="core/sched/scheduler.h", language="none", description="per-request host tokens", edits=(
    _edit("host-tokens-schedreq",
          "    bool     hit_owed = false;\n",
          "    bool     hit_owed = false;\n"
          "    /* BC_RSC26_HOST_TOKENS_REQ: prompt token ranges restored from the host for this request, kept across refused\n"
          "     * attempts (a later attempt finds them resident and restores nothing), charged and cleared at admission;\n"
          "     * `cached_host` is the part of the last admission's reused tokens (n_cached) they covered. */\n"
          "    std::vector<std::pair<int64_t, int64_t>> host_runs;\n"
          "    int64_t  cached_host = 0;\n",
          "BC_RSC26_HOST_TOKENS_REQ", "next to hit_owed"),
    _edit("host-tokens-reqstat",
          "        int64_t  cached_tokens = 0;    /* of those, how many came from the prefix cache */\n",
          "        int64_t  cached_tokens = 0;    /* of those, how many came from the prefix cache */\n"
          "        int64_t  cached_host_tokens = 0;   /* BC_RSC26_HOST_TOKENS_STAT: of those, restored from the host tier */\n",
          "BC_RSC26_HOST_TOKENS_STAT", "ReqStat"),
))

SCHED_CPP = FilePatch(path="core/sched/scheduler.cpp", language="none", description="charge host tokens once per admission", edits=(
    _edit("host-tokens-reset",
          "    s.restore_waited = false;\n",
          "    s.restore_waited = false;\n"
          "    s.host_runs.clear();   /* BC_RSC26_HOST_TOKENS_RESET */\n"
          "    s.cached_host = 0;\n",
          "BC_RSC26_HOST_TOKENS_RESET", "slot reuse"),
    _edit("host-tokens-take",
          "        const RestoreResult rr = pc_->restore(r, whole_only);\n",
          "        const RestoreResult rr = pc_->restore(r, whole_only);\n"
          "        /* BC_RSC26_HOST_TOKENS_TAKE: union with earlier attempts', so a range restored twice counts once. */\n"
          "        for (const auto& run : pc_->take_restored_runs()) s.host_runs.push_back(run);\n"
          "        std::sort(s.host_runs.begin(), s.host_runs.end());\n"
          "        {\n"
          "            size_t w = 0;\n"
          "            for (size_t i = 0; i < s.host_runs.size(); ++i) {\n"
          "                if (w && s.host_runs[i].first <= s.host_runs[w - 1].second)\n"
          "                    s.host_runs[w - 1].second = std::max(s.host_runs[w - 1].second, s.host_runs[i].second);\n"
          "                else\n"
          "                    s.host_runs[w++] = s.host_runs[i];\n"
          "            }\n"
          "            s.host_runs.resize(w);\n"
          "        }\n",
          "BC_RSC26_HOST_TOKENS_TAKE", "right after restore()"),
    _edit("host-tokens-charge",
          "            if (s.restore_cut) ++m_.prefix_restore_cuts;\n",
          "            if (s.restore_cut) ++m_.prefix_restore_cuts;\n"
          "            /* BC_RSC26_HOST_TOKENS_CHARGE: the restored ranges inside what this admission reused, once. */\n"
          "            s.cached_host = 0;\n"
          "            for (const auto& [lo, hi] : s.host_runs)\n"
          "                s.cached_host += std::max<int64_t>(0, std::min<int64_t>(hi, r.n_cached) - lo);\n"
          "            m_.prefix_host_restored_tokens += s.cached_host;\n"
          "            s.host_runs.clear();\n",
          "BC_RSC26_HOST_TOKENS_CHARGE", "the admission's hit accounting"),
    _edit("host-tokens-out",
          "        o.cached_tokens   = r.n_cached;\n",
          "        o.cached_tokens   = r.n_cached;\n"
          "        o.cached_host_tokens = s.cached_host;   /* BC_RSC26_HOST_TOKENS_OUT */\n",
          "BC_RSC26_HOST_TOKENS_OUT", "requests_locked"),
))

METRICS_H = FilePatch(path="core/sched/metrics_common.h", language="none",
                      description="the host token total (2.5.0: the prefix counters live in SchedMetricsCommon)", edits=(
    _edit("host-tokens-metric",
          "    int64_t prefix_restore_cuts = 0;\n",
          "    int64_t prefix_restore_cuts = 0;\n"
          "    /* BC_RSC26_HOST_TOKENS_METRIC: reused prompt tokens of admitted requests that came back from the host\n"
          "     * tier; the rest of linear_cached_tokens was VRAM-resident. */\n"
          "    int64_t prefix_host_restored_tokens = 0;\n",
          "BC_RSC26_HOST_TOKENS_METRIC", "next to prefix_restore_cuts (2.5.0 moved the prefix int counters to SchedMetricsCommon)"),
))

IFACE = FilePatch(path="core/server/iface.h", language="none", description="export the host tokens", edits=(
    # host-tokens-iface-metric (2.5.0): DROPPED -- the server's SchedMetrics now
    # inherits rad::SchedMetricsCommon (iface.h:41), so the field added to
    # SchedMetricsCommon by host-tokens-metric is exported with no per-field
    # line; 2.5.0 already does exactly what that edit used to.
    _edit("host-tokens-iface-request",
          "    int64_t     cached_tokens = 0;\n",
          "    int64_t     cached_tokens = 0;\n"
          "    int64_t     cached_host_tokens = 0;   /* BC_RSC26_HOST_TOKENS_IFACE_REQ */\n",
          "BC_RSC26_HOST_TOKENS_IFACE_REQ", "RequestStat"),
))

ADAPTERS = FilePatch(path="core/server/bridges.h", language="none", description="export the host tokens", edits=(
    # host-tokens-adapter-metric (2.5.0): DROPPED -- bridge_metrics() now copies
    # the whole common struct at once (adapters.h:52
    # `static_cast<rad::SchedMetricsCommon&>(o) = m;`), so a field added to
    # SchedMetricsCommon crosses the bridge with no per-field line; 2.5.0
    # already does exactly what that edit used to.
    _edit("host-tokens-adapter-request",
          "            o.cached_tokens   = r.cached_tokens;\n",
          "            o.cached_tokens   = r.cached_tokens;\n"
          "            o.cached_host_tokens = r.cached_host_tokens;   /* BC_RSC26_HOST_TOKENS_ADAPTER_REQ */\n",
          "BC_RSC26_HOST_TOKENS_ADAPTER_REQ", "request conversion"),
))

DASHBOARD = FilePatch(path="core/server/dashboard.cpp", language="none", description="/sessions host tokens", edits=(
    _edit("host-tokens-moved",
          '                   { "restore_cuts", sm.prefix_restore_cuts },\n',
          '                   { "restore_cuts", sm.prefix_restore_cuts },\n'
          '                   { "restored_tokens", sm.prefix_host_restored_tokens },   /* BC_RSC26_HOST_TOKENS_MOVED */\n',
          "BC_RSC26_HOST_TOKENS_MOVED", "the moved block of /sessions"),
    _edit("host-tokens-request-json",
          '            j["cached"]    = q.cached_tokens;\n',
          '            j["cached"]    = q.cached_tokens;\n'
          '            j["cached_host"] = q.cached_host_tokens;   /* BC_RSC26_HOST_TOKENS_REQ_JSON */\n',
          "BC_RSC26_HOST_TOKENS_REQ_JSON", "each request's JSON"),
))

FAKES = FilePatch(path="tests/sched_fakes.h", language="none", description="a fake restore that reports runs", edits=(
    _edit("host-tokens-fake",
          "        return whole_only && decline_whole ? RestoreResult::Declined : restore_result;\n    }\n",
          "        return whole_only && decline_whole ? RestoreResult::Declined : restore_result;\n    }\n"
          "    /* BC_RSC26_HOST_TOKENS_FAKE: what the next restore() reports as brought back from the host. */\n"
          "    " + RUNS + " runs_next;\n"
          "    " + RUNS + " take_restored_runs() override {\n"
          "        " + RUNS + " out = std::move(runs_next);\n"
          "        runs_next.clear();\n"
          "        return out;\n"
          "    }\n",
          "BC_RSC26_HOST_TOKENS_FAKE", "FakePC::restore"),
))

SCHED_TEST = FilePatch(path="tests/sched_test.cpp", language="none", description="host tokens counted once", edits=(
    Edit(id="host-tokens-sched-test", anchor=re.escape("TEST(a_cut_restore_is_counted_once_per_admission) {"),
         mode="insert_before", text="""/* BC_RSC26_HOST_TOKENS_TEST: of the tokens an admission reuses, those a restore brought back from the host are
 * counted once, clamped to what was reused, per request and in total. A later request that finds the same
 * blocks resident adds nothing. */
TEST(host_restored_tokens_are_the_reused_part_of_a_restore) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(256);
    f.pc.lin = 256;
    f.pc.src = 3;
    /* overlapping ranges merge (64..140); 240..400 adds the 16 up to the 256 reused */
    f.pc.runs_next = { { 96, 140 }, { 240, 400 }, { 64, 128 } };

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_cached, 256);
    CHECK_EQ(f.sch.metrics().prefix_host_restored_tokens, 92);
    std::vector<Scheduler::ReqStat> live(8);
    const int n = f.sch.requests(live.data(), 8);
    bool seen = false;
    for (int i = 0; i < n; ++i)
        if (live[(size_t)i].id == a) {
            seen = true;
            CHECK_EQ(live[(size_t)i].cached_host_tokens, 92);
            CHECK(live[(size_t)i].cached_host_tokens <= live[(size_t)i].cached_tokens);
        }
    CHECK(seen);
    f.commit_plain();

    uint64_t b = f.submit(1000, 8);                 /* the same prefix, now resident: nothing from the host */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.metrics().prefix_host_restored_tokens, 92);
    (void)b;
}

/* A refused attempt counts nothing: the ranges its restore reported stay with the request until an admission. */
TEST(host_restored_tokens_are_not_counted_for_a_refused_attempt) {
    Fixture f;
    f.build(/*blocks=*/12, /*states=*/64);
    CHECK_OK(f.start());
    uint64_t a = f.submit(150, 8);                  /* ten blocks of twelve */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    f.pc.runs_next = { { 0, 32 } };
    uint64_t b = f.submit(150, 8);                  /* no room beside a: refused */
    (void)f.sch.step();
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK(f.pc.runs_next.empty());                  /* taken by the refused attempt */
    CHECK_EQ(f.sch.metrics().prefix_host_restored_tokens, 0);
    (void)a;
}

""", guard=re.escape("BC_RSC26_HOST_TOKENS_TEST"), expect_matches=1, max_span_lines=1,
         rationale="new tests before the cut-restore test"),
))

MEM_TEST = FilePatch(path="tests/mem_test.cpp", language="none", description="restorable_from names each block", edits=(
    Edit(id="host-tokens-mem-test",
         anchor=re.escape("TEST(dropping_a_clean_entry_gives_its_vram_back_and_keeps_it_restorable) {"),
         mode="insert_before", text="""/* BC_RSC26_HOST_TOKENS_MEM_TEST: restorable_from names each entry's block on the chain, which the engine turns
 * into the prompt token ranges a restore brought back. */
TEST(restorable_from_names_each_entrys_block) {
    TierFixture x;
    CHECK_OK(x.build());
    const auto prompt = tok_run(7600, 336);
    publish(x.f, 1, prompt, 320);                   /* twenty 16-token blocks */
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 20u);
    CHECK_EQ(x.f.pc.drop_clean(), 20);
    std::vector<int64_t> at = { 99 };
    CHECK_EQ(x.f.pc.restorable_from(prompt, {}, INT64_MAX, nullptr, &at).size(), 20u);
    CHECK_EQ(at.size(), 20u);
    for (size_t i = 0; i < at.size(); ++i) CHECK_EQ(at[i], (int64_t)i);
    bool cut = false;
    const size_t kept = x.f.pc.restorable_from(prompt, {}, 5, &cut, &at).size();
    CHECK(cut);
    CHECK_EQ(at.size(), kept);
}

""", guard=re.escape("BC_RSC26_HOST_TOKENS_MEM_TEST"), expect_matches=1, max_span_lines=1,
         rationale="a new test before the drop test it builds on"),
    Edit(id="restore-cap-mem-test",
         anchor=re.escape("TEST(a_restored_hybrid_conversation_resumes_at_its_tip_snapshot) {"),
         mode="insert_before", text="""/* BC_RSC26_RESTORE_CAP: a host restore promotes only blocks a hit can use. On a hybrid model that is the blocks
 * before the deepest surviving snapshot; with none surviving nothing is promoted (the copy stays on the host). */
static std::vector<int32_t> cap_prompt() { return tok_run(7700, 336); }   /* 21 published entries, 20 restorable */

TEST(a_hybrid_restore_with_no_surviving_snapshot_promotes_nothing) {
    TierFixture x(/*with_linear=*/true, /*ckpt_slots=*/32);
    const auto prompt = cap_prompt();
    publish_hybrid(x, 1, prompt, {});
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 21u);
    CHECK_EQ(x.f.pc.drop_clean(), 21);
    REQUIRE_EQ(x.f.pc.restorable_from(prompt, {}).size(), 20u);   /* the chain is on the host */
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    const int64_t promoted = x.t.stats().promoted;
    CHECK_EQ(b.restore_plan(turn(3, prompt, {}), 0).size(), 0u);
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 0);
    CHECK_EQ(x.t.stats().promoted, promoted);
    CHECK_EQ(x.f.pc.restorable_from(prompt, {}).size(), 20u);     /* the host copy is kept */
    CHECK_EQ(x.f.pc.lookup(prompt, {}).n_attn_tokens, 0);
}

TEST(a_hybrid_restore_stops_before_the_deepest_surviving_snapshot) {
    TierFixture x(/*with_linear=*/true, /*ckpt_slots=*/32);
    const auto prompt = cap_prompt();
    publish_hybrid(x, 1, prompt, {128});
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 21u);
    CHECK_EQ(x.f.pc.drop_clean(), 21);
    REQUIRE_EQ(x.f.pc.restorable_from(prompt, {}).size(), 20u);
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    std::vector<int64_t> at;
    const auto plan = b.restore_plan(turn(3, prompt, {}), 0, false, nullptr, &at);
    CHECK_EQ(plan.size(), 8u);                                    /* entries 0..7, the 128 tokens the snapshot covers */
    CHECK_EQ(at.size(), 8u);
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 8);
    const CacheHit hit = x.f.pc.lookup(prompt, {});
    CHECK_EQ(hit.n_linear_tokens, 128);
    CHECK_EQ(x.f.pc.restorable_from(prompt, {}).size(), 12u);     /* the rest stays on the host */
}

TEST(a_hybrid_restore_with_its_tip_snapshot_still_restores_the_whole_chain) {
    TierFixture x(/*with_linear=*/true, /*ckpt_slots=*/32);
    const auto prompt = cap_prompt();
    publish_hybrid(x, 1, prompt, {128, 320});
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 21u);
    CHECK_EQ(x.f.pc.drop_clean(), 21);
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 20);
    CHECK_EQ(x.f.pc.lookup(prompt, {}).n_linear_tokens, 320);
}

TEST(a_pure_attention_restore_is_not_capped) {
    TierFixture x;
    CHECK_OK(x.build());
    const auto prompt = cap_prompt();
    publish(x.f, 1, prompt, 320);
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 20u);
    CHECK_EQ(x.f.pc.drop_clean(), 20);
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 20);
}

""", guard=re.escape("BC_RSC26_RESTORE_CAP"), expect_matches=1, max_span_lines=1,
         rationale="new tests beside the hybrid restore tests, after the helpers they use"),
))

PATCHES = (PREFIX_H, PREFIX_CPP, MEM_IFACE, ENGINE, SCHED_H, SCHED_CPP, METRICS_H, IFACE, ADAPTERS, DASHBOARD,
           FAKES, SCHED_TEST, MEM_TEST)
