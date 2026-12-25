"""RSC30 slice 1: the host KV tier's policy is a cache method (BigCherry's components/kv-cache); the engine keeps the
mechanism and checks every decision. The default method, copy-all, is the behaviour the tier had, which the component's
trace test holds the engine to. --kv-cache-method (engine.kv_cache_method) picks one; unset passes nothing."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale=("long-anchor: the hunk's whole old text, the shortest unique context: the policy it moves "
                           "into the cache method is replaced, so any upstream change to it must be looked at"))


CORE_CMAKELISTS_TXT = FilePatch(path="core/CMakeLists.txt", language="none", description="compile the kv-cache component into rad_core", edits=(
    _edit('kv-cache-cmakelists-txt-1',
          'target_link_libraries(rad_core PUBLIC bc_serving_v2)\n',
          'target_link_libraries(rad_core PUBLIC bc_serving_v2)\n# BigCherry RSC30: the host KV tier\'s cache methods are BigCherry\'s own component sources.\nif(NOT DEFINED BC_KV_CACHE_CMAKE)\n  message(FATAL_ERROR "RSC30: -DBC_KV_CACHE_CMAKE=<bigcherry>/engines/radiance/components/kv-cache/CMakeLists.txt "\n                      "is required (the cache methods); the BigCherry lane passes it")\nendif()\ninclude("${BC_KV_CACHE_CMAKE}")\n',
          "# BigCherry RSC30: the host KV tier's cache methods are BigCherry's own component sources."),
))

TESTS_CMAKELISTS_TXT = FilePatch(path="tests/CMakeLists.txt", language="none", description="register the tier trace and contract tests", edits=(
    _edit('kv-cache-cmakelists-txt-tests-1',
          'endif()\nif(TARGET bc_native_managed_test)\n',
          'endif()\nif(TARGET bc_kv_cache_trace_test)\n  add_test(NAME bc_kv_cache_trace_test COMMAND bc_kv_cache_trace_test)\n  set_tests_properties(bc_kv_cache_trace_test PROPERTIES ENVIRONMENT "ROCR_VISIBLE_DEVICES=-1")\nendif()\nif(TARGET bc_kv_cache_contract_test)\n  add_test(NAME bc_kv_cache_contract_test COMMAND bc_kv_cache_contract_test)\n  set_tests_properties(bc_kv_cache_contract_test PROPERTIES ENVIRONMENT "ROCR_VISIBLE_DEVICES=-1")\nendif()\nif(TARGET bc_native_managed_test)\n',
          'if(TARGET bc_kv_cache_trace_test)'),
))

TESTS_CONFIG_TEST_CPP = FilePatch(path="tests/config_test.cpp", language="none", description="the cache-method option has a legal value in the exhaustive config test", edits=(
    _edit('kv-cache-config-test-1',
          '        { "--kv-tier-verify", { "sample" } },   /* BC_RSC26_TIER_VERIFY_CONFIG_TEST */\n',
          '        { "--kv-tier-verify", { "sample" } },   /* BC_RSC26_TIER_VERIFY_CONFIG_TEST */\n'
          '        { "--kv-cache-method", { "copy-all" } },\n',
          '        { "--kv-cache-method", { "copy-all" } },'),
))

TESTS_SCHED_FAKES_H = FilePatch(path="tests/sched_fakes.h", language="none", description="the fake prefix cache records the adopted ranges it is asked to count; adoption can be made to fail", edits=(
    _edit('kv-cache-sched-fakes-h-tests-3',
          '    std::vector<int64_t> trims;\n',
          '    std::vector<int64_t> trims;\n    /* keeps_copies: whether clearing ahead keeps a copy; note_reserve calls are counted. */\n    bool keeps = true;\n    int reserve_notes = 0;\n    bool keeps_copies() const override { return keeps; }\n    void note_reserve(int32_t, int64_t) override { ++reserve_notes; }\n',
          '    /* keeps_copies: whether clearing ahead keeps a copy; note_reserve calls are counted. */'),
    _edit('kv-cache-sched-fakes-h-tests-1',
          '    int adopt(uint64_t id, int32_t g, const std::vector<int32_t>& blocks, int64_t n) override {\n',
          '    bool fail_adopt = false;\n    int adopt(uint64_t id, int32_t g, const std::vector<int32_t>& blocks, int64_t n) override {\n        if (fail_adopt) return RAD_E_STATE;\n',
          '    bool fail_adopt = false;'),
    _edit('kv-cache-sched-fakes-h-tests-2',
          '    struct Published { uint64_t seq; int64_t n_tokens; size_t n_groups; };\n    std::vector<Published> published;\n    int64_t evict_calls = 0, evict_grant = 0;\n\n    int insert(const Request& r, const std::vector<std::vector<int32_t>>& blocks,\n               int64_t n_tokens) override {\n        published.push_back({ r.id, n_tokens, blocks.size() });\n',
          '    struct Published { uint64_t seq; int64_t n_tokens; size_t n_groups; int64_t counted = 0; };\n    std::vector<Published> published;\n    /* note_adopted: the token range each call counts. */\n    struct Adopted { uint64_t seq; int64_t from, upto; };\n    std::vector<Adopted> adopted;\n    void note_adopted(const Request& r) override { adopted.push_back({ r.id, r.cache_counted, r.n_cached }); }\n    int64_t evict_calls = 0, evict_grant = 0;\n\n    int insert(const Request& r, const std::vector<std::vector<int32_t>>& blocks,\n               int64_t n_tokens) override {\n        published.push_back({ r.id, n_tokens, blocks.size(), r.cache_counted });\n',
          '    struct Published { uint64_t seq; int64_t n_tokens; size_t n_groups; int64_t counted = 0; };'),
))

TESTS_SCHED_TEST_CPP = FilePatch(path="tests/sched_test.cpp", language="none", description="a reuse is counted once per adoption, none for a failed one or for a request's own publication", edits=(
    _edit('kv-cache-sched-test-cpp-tests-3',
          '    REQUIRE(f.pc.trims.size() == 1u);\n    CHECK_EQ(f.pc.trims[0], 8ll);\n}\n',
          '    REQUIRE(f.pc.trims.size() == 1u);\n    CHECK_EQ(f.pc.trims[0], 8ll);\n}\n\n/* With no copy to keep, a finished request clears nothing ahead of need; the reserve is still noted. */\nTEST(nothing_is_cleared_ahead_without_a_copy) {\n    Fixture f(/*blocks=*/64, /*states=*/64);\n    KVGroupInfo k;\n    k.name = "fine";\n    k.decl.kind = RAD_KV_FULL;\n    k.block_size = 8;\n    f.prog.kv_groups.push_back(k);\n    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 64, 64);\n    f.pc.groups = { 0, 3 };\n    f.pc.keeps = false;\n    CHECK_OK(f.start());\n    f.pc.evict_grant = 1 << 20;\n    f.submit(20 * k.block_size, /*max_tokens=*/1);\n    f.submit(176, /*max_tokens=*/64);\n    f.submit(176, /*max_tokens=*/64);\n    REQUIRE(f.sch.step() != nullptr);\n    f.commit_plain();\n    CHECK(f.pc.trims.empty());\n    CHECK(f.pc.spared_trims.empty());\n    CHECK(f.pc.reserve_notes > 0);\n}\n',
          '/* With no copy to keep, a finished request clears nothing ahead of need; the reserve is still noted. */'),
    _edit('kv-cache-sched-test-cpp-tests-1',
          '    CHECK_EQ(f.sch.metrics().preempted_waiting, 1);\n',
          "    CHECK_EQ(f.sch.metrics().preempted_waiting, 1);\n}\n\n/* A cached entry counts as reused once for each request that adopts it: not for a hit the admission gives up, and\n * not for what the request itself published before a preemption and adopts again on its recompute. */\nTEST(an_adopted_hit_is_counted_once_and_only_when_adopted) {\n    for (const bool fails : { false, true }) {\n        Fixture f;\n        f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);\n        CHECK_OK(f.start());\n        f.kv.fail_adopt = fails;\n        f.pc.seed(672);\n        const uint64_t a = f.submit(1100, 1);\n        REQUIRE(f.sch.step() != nullptr);\n        CHECK_EQ(f.sch.find(a)->n_cached, fails ? 0 : 672);\n        f.commit_plain();\n        for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();\n        CHECK_EQ(f.pc.adopted.size(), (size_t)(fails ? 0 : 1));\n        if (!fails && !f.pc.adopted.empty()) {\n            CHECK(f.pc.adopted[0].seq == a && f.pc.adopted[0].from == 0 && f.pc.adopted[0].upto == 672);\n        }\n    }\n}\n\nTEST(a_recompute_does_not_count_what_it_published_itself) {\n    Fixture f;\n    /* Full attention: a hit needs no snapshot. 26 x 16 = 416 tokens. */\n    f.build(26, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);\n    f.cfg.preempt_wait_ms = 60000;\n    CHECK_OK(f.start());\n    uint64_t a = f.submit(287, 64, /*priority=*/5);\n    uint64_t b = f.submit(128, 64, /*priority=*/0);\n    CHECK(f.sch.step() != nullptr);\n    f.commit_plain();\n    CHECK(f.sch.step() != nullptr);\n    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);\n    f.commit_plain();\n    /* B published at its preemption, as far as it had computed. */\n    int64_t had = 0;\n    for (const auto& p : f.pc.published)\n        if (p.seq == b) { CHECK_EQ(p.counted, (int64_t)0); had = p.n_tokens; }\n    REQUIRE(had > 0);\n    CHECK_EQ((int64_t)f.sch.find(b)->cache_counted, had);\n    /* Its recompute adopts what it published: the cache is asked to count none of it. */\n    /* As the real cache reports it: whole blocks, short of the prompt's last token. */\n    const int64_t hit = (had - 1) / 16 * 16;\n    for (int64_t i = 0; i < hit / 16; ++i) {     /* the cache's own blocks, beside the sequences' */\n        f.kv.freelist[0].push_back((int32_t)f.kv.total[0]);\n        f.kv.total[0] += 1;\n        f.kv.refcnt[0].push_back(0);\n    }\n    f.pc.seed((int32_t)hit);\n    f.pc.adopted.clear();\n    for (int i = 0; i < 120 && f.sch.find(b)->state != ReqState::Running; ++i) {\n        REQUIRE(f.sch.step() != nullptr);\n        f.commit_plain();\n    }\n    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);\n    CHECK_EQ((int64_t)f.sch.find(b)->n_cached, hit);\n    (void)a;\n    for (const auto& c : f.pc.adopted) CHECK(c.seq != b);\n    for (int i = 0; i < 120 && f.sch.step(); ++i) f.commit_plain();\n    /* and its later publication says how far it had already been counted. */\n    CHECK(!f.pc.published.empty());\n    int64_t last = -1;\n    for (const auto& p : f.pc.published)\n        if (p.seq == b) last = p.counted;\n    CHECK(last >= had);\n",
          '/* A cached entry counts as reused once for each request that adopts it: not for a hit the admission gives up, and'),
    _edit('kv-cache-sched-test-cpp-tests-2',
          '    CHECK_EQ(f.sch.metrics().steps_held, 0);\n',
          '    CHECK_EQ(f.sch.metrics().steps_held, 0);\n}\n\n/* What a tier copy planned now is told about the step beside it (Scheduler::next_step), against the phase\n * step() then plans: the host tier copies nothing its front does not need beside decode rows alone. */\nTEST(the_next_step_a_tier_copy_is_told_of_is_the_one_planned) {\n    Fixture f;\n    f.build();\n    f.cfg.prefill_interleave = 2;\n    CHECK_OK(f.start());\n    /* Plans the next step after a prediction of `want`, and holds the plan to it. */\n    auto planned = [&](NextStep want, int line) {\n        const NextStep got = f.sch.next_step();\n        if (got != want) std::fprintf(stderr, "line %d: next_step %d, want %d\\n", line, (int)got, (int)want);\n        CHECK(got == want);\n        const RadBatch* b = f.sch.step();\n        if (want == NextStep::Idle) CHECK(b == nullptr);\n        else CHECK(b != nullptr);\n        if (!b) return;\n        if (want == NextStep::Decode) CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);\n        if (want == NextStep::Prefill) CHECK(f.sch.plan().phase != RAD_PHASE_DECODE);\n    };\n    planned(NextStep::Idle, __LINE__);\n    const uint64_t d = f.submit(100, 512);\n    planned(NextStep::Prefill, __LINE__);                   /* a prompt, nothing running */\n    f.commit_plain(11);\n    f.sch.find(d)->speculation_fixed = true;\n    planned(NextStep::Decode, __LINE__);                    /* a decoder alone */\n    f.commit_plain(11);\n    const uint64_t p = f.submit(2000, 4);\n    planned(NextStep::Unknown, __LINE__);                   /* a waiter that may or may not be admitted */\n    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);\n    f.commit_plain(12);\n    planned(NextStep::Decode, __LINE__);                    /* the prompt is held back (--prefill-interleave) */\n    CHECK(f.sch.step_next() != nullptr);\n    CHECK(f.sch.next_step() == NextStep::Decode);           /* issued ahead */\n    f.commit_plain(12);\n    f.sch.promote_next();\n    f.commit_plain(12);\n    planned(NextStep::Prefill, __LINE__);                   /* the hold is spent: a mixed step */\n    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);\n    f.commit_plain(12);\n    CHECK_OK(f.sch.cancel(p));                              /* the hold outlives its prompt */\n    planned(NextStep::Decode, __LINE__);\n    f.commit_plain(12);\n    for (int i = 0; i < 2; ++i) {                           /* the rest of the hold */\n        planned(NextStep::Decode, __LINE__);\n        f.commit_plain(12);\n    }\n    CHECK_OK(f.sch.set_max_in_flight(1));\n    const uint64_t w = f.submit(300, 4);\n    planned(NextStep::Decode, __LINE__);                    /* a waiter with no place: decoders only */\n    f.commit_plain(12);\n    CHECK_OK(f.sch.cancel(w));\n    CHECK_OK(f.sch.set_max_in_flight(8));\n}\n\n/* A preempted reply recomputed in more than one chunk is prompt rows while any of it is left to recompute,\n * past the prompt\'s own length too. */\nTEST(a_recomputed_reply_counts_as_prefill_for_the_tier_copy) {\n    Fixture f;\n    f.build();\n    CHECK_OK(f.start());\n    const uint64_t d = f.submit(500, 512);\n    for (int i = 0; i < 4 && f.sch.step(); ++i) f.commit_plain(11);\n    while (f.sch.find(d)->output.size() < 40 && f.sch.step()) f.commit_plain(11);\n    int asked = 0;\n    CHECK_EQ(f.sch.preempt_until([&] { return asked++ > 0; }), 1);\n    CHECK(f.sch.next_step() == NextStep::Prefill);\n    bool past_prompt = false;\n    for (int i = 0; i < 8; ++i) {\n        const Request* r = f.sch.find(d);\n        const bool left = r->n_computed + 1 < (int64_t)(r->prompt.size() + r->output.size());\n        if (!left) break;\n        past_prompt |= f.sch.running(d) && r->n_computed >= (int64_t)r->prompt.size();\n        CHECK(f.sch.next_step() == NextStep::Prefill);\n        if (!f.sch.step()) break;\n        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_PREFILL);\n        f.commit_plain(11);\n    }\n    CHECK(past_prompt);\n    CHECK(f.sch.next_step() == NextStep::Decode);\n',
          '/* What a tier copy planned now is told about the step beside it (Scheduler::next_step), against the phase'),
))

TESTS_MEM_TEST_CPP = FilePatch(path="tests/mem_test.cpp", language="none", description="the engine tests settle tier drops where the engine does; snapshots in use outlive a removed prefix and stay dead", edits=(
    _edit('kv-cache-mem-test-cpp-tests-1',
          '            }\n        }\n    }\n\n',
          "            }\n        }\n        /* As the engine does after the rebinds: a failed promotion's subtree leaves the index. */\n        x.f.pc.settle();\n    }\n\n",
          "        /* As the engine does after the rebinds: a failed promotion's subtree leaves the index. */"),
    _edit('kv-cache-mem-test-cpp-tests-2',
          '            for (TierJob& j : jobs) { x.t.report(j, true); ++seen["host drop"]; }\n',
          '            for (TierJob& j : jobs) { x.t.report(j, true); ++seen["host drop"]; }\n            x.f.pc.settle();   /* as the engine does after a capacity pass */\n',
          '            x.f.pc.settle();   /* as the engine does after a capacity pass */'),
    _edit('kv-cache-mem-test-cpp-tests-3',
          '    CHECK_EQ(y.f.pc.sweep_dead(), 0);\n    CHECK_EQ(y.f.pc.size(), 19ll);\n',
          "    y.f.pc.settle();\n    CHECK_EQ(y.f.pc.sweep_dead(), 0);\n    CHECK_EQ(y.f.pc.size(), 19ll);\n}\n\n/* Prefix closure (RSC30): a snapshot a pass is reading or writing outlives the entry it sits on. Removing the entry\n * takes it out of lookup's reach at once; its slot goes back when the step ends, or after the save lands. */\nTEST(a_snapshot_in_use_outlives_its_removed_prefix_until_the_step_ends) {\n    for (const bool handed_out : { true, false }) {\n        TierFixture x;\n        CHECK_OK(x.build(/*with_linear=*/true, /*ckpt_slots=*/8));\n        x.f.pc.set_policy(std::make_unique<KeepAll>());\n        const auto a = tok_run(36000, 336);\n        publish_hybrid(x, 1, a, { 128 });\n        x.f.kv.free_sequence(1);\n        const std::vector<BlockHash> hs = chain_of(a);\n        const int64_t free0 = x.f.kv.free_checkpoint_slots();\n        int32_t slot = -1;\n        if (handed_out) {\n            ckpt_at(x.f, 1, hs, 256);\n            x.f.pc.begin_step();\n            CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 256);   /* handed to this step's pass */\n        } else {\n            CHECK_OK(x.f.pc.reserve_checkpoint(1, 256, hs[256 / 16 - 1], &slot));   /* its save is pending */\n        }\n        SessionRelease out;\n        CHECK_OK(x.f.pc.release_session(std::string(), 1, /*keep_tokens=*/144, &out));\n        CHECK_EQ(out.snapshots, 0ll);                  /* the one at 256 is in use */\n        CHECK(!x.f.pc.indexed(hs[15]));\n        CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 128);   /* out of reach already */\n        if (!handed_out) x.f.pc.commit_checkpoint(hs[15]);     /* the save lands after the removal */\n        CHECK_EQ(x.f.kv.free_checkpoint_slots(), free0 - 1);\n        x.f.pc.begin_step();\n        CHECK(x.f.pc.checkpoints(1) == (std::vector<int64_t>{ 128 }));\n        CHECK_EQ(x.f.kv.free_checkpoint_slots(), free0);\n        CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 128);\n    }\n}\n\n/* A snapshot in use when its prefix goes is dead: publishing the same key again before the step ends does not bring\n * it back, nor does its save landing after. clear() treats one in use the same way. */\nTEST(a_dead_snapshot_stays_dead_when_its_key_is_published_again) {\n    for (int how = 0; how < 3; ++how) {   /* 0 handed out, 1 save pending, 2 handed out and the cache cleared */\n        TierFixture x;\n        CHECK_OK(x.build(/*with_linear=*/true, /*ckpt_slots=*/8));\n        x.f.pc.set_policy(std::make_unique<KeepAll>());\n        const auto a = tok_run(37000, 336);\n        publish_hybrid(x, 1, a, { 128 });\n        x.f.kv.free_sequence(1);\n        const std::vector<BlockHash> hs = chain_of(a);\n        const int64_t free0 = x.f.kv.free_checkpoint_slots();\n        int32_t slot = -1;\n        if (how == 1) {\n            CHECK_OK(x.f.pc.reserve_checkpoint(1, 256, hs[256 / 16 - 1], &slot));\n        } else {\n            ckpt_at(x.f, 1, hs, 256);\n            x.f.pc.begin_step();\n            CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 256);\n        }\n        if (how == 2) {\n            x.f.pc.clear();\n        } else {\n            SessionRelease out;\n            CHECK_OK(x.f.pc.release_session(std::string(), 1, /*keep_tokens=*/144, &out));\n        }\n        CHECK(!x.f.pc.indexed(hs[15]));\n        publish(x.f, 2, a, 320);                       /* the same chain again, recomputed */\n        x.f.kv.free_sequence(2);\n        CHECK(x.f.pc.indexed(hs[15]));\n        if (how == 1) x.f.pc.commit_checkpoint(hs[15]);   /* the old save lands after */\n        CHECK(x.f.pc.lookup(a, {}).n_linear_tokens < 256);   /* not the dead state */\n        int32_t again = -1;\n        CHECK_EQ(x.f.pc.reserve_checkpoint(2, 256, hs[15], &again), RAD_E_FULL);   /* nor its slot, this step */\n        x.f.pc.begin_step();\n        CHECK_EQ(x.f.kv.free_checkpoint_slots(), free0 + (how == 2 ? 1 : 0));\n        CHECK(x.f.pc.lookup(a, {}).n_linear_tokens < 256);\n    }\n",
          '/* Prefix closure (RSC30): a snapshot a pass is reading or writing outlives the entry it sits on. Removing the entry'),
    _edit('kv-cache-mem-test-settle-sweep-1a',
          '    x.f.kv.free_sequence(1);\n    x.f.pc.drop_offdevice(chain_of(a)[7]);             /* interior gap at block 7 */\n    CHECK_EQ(x.f.pc.size(), 19ll);\n\n    /* Blocks 8..19 (12 unreachable past gap) + blocks 5..6 (2 past resume=5) = 14 reclaimed. */\n    CHECK_EQ(x.f.pc.sweep_dead(), 14);\n',
          '    x.f.kv.free_sequence(1);\n    const int64_t free_before = x.f.kv.spare_tokens();\n    x.f.pc.drop_offdevice(chain_of(a)[7]);             /* interior gap at block 7 */\n    CHECK_EQ(x.f.pc.size(), 20ll);                     /* recorded; settle() removes */\n    /* Block 7 takes everything chained after it (13 entries) and the two deepest snapshots. */\n    CHECK_EQ(x.f.pc.settle(), 13);\n    CHECK_EQ(x.f.pc.size(), 7ll);\n\n    /* Blocks 5..6 are past resume=5. */\n    CHECK_EQ(x.f.pc.sweep_dead(), 2);\n',
          '    /* Block 7 takes everything chained after it (13 entries) and the two deepest snapshots. */'),
    _edit('kv-cache-mem-test-settle-sweep-1b',
          '    CHECK_EQ(x.f.pc.stats().drop[kDropVram][kDropDead], 14ll);\n',
          '    CHECK_EQ(x.f.pc.stats().drop[kDropVram][kDropDead], 2ll);\n    CHECK(x.f.kv.spare_tokens() > free_before);\n',
          '    CHECK(x.f.kv.spare_tokens() > free_before);'),
    _edit('kv-cache-mem-test-settle-sweep-2',
          '}\n\n/* Intact tail reclamation respects shared prefixes (owners > 1), live sequences, held waiting\n * requests, and in-flight host-to-device promotions. */\n',
          '}\n\n/* The tiers give up a host-only entry and tell the cache, which removes it at settle(): until then nothing\n * past it is served, and afterwards its subtree and the host slots are gone. */\nTEST(a_dropped_host_entry_serves_nothing_past_it_and_settle_frees_its_subtree) {\n    TierFixture x;\n    CHECK_OK(x.build());\n    const auto a = tok_run(38700, 336);\n    publish(x.f, 1, a, 320);                           /* twenty 16-token blocks */\n    x.f.kv.free_sequence(1);\n    CHECK_EQ(copy_now(x.t).size(), 20u);\n    CHECK_EQ(x.f.pc.drop_clean(), 20);\n    CHECK_EQ(x.t.arena().used_slots(), 20);\n    CHECK_EQ((int64_t)x.f.pc.restorable_from(a, {}).size(), 20ll);\n\n    const BlockHash gone = chain_of(a)[7];\n    x.t.forget(gone);\n    x.f.pc.drop_offdevice(gone);\n\n    /* Before settle(): still indexed. A restore still lists what lies past the dropped entry, and even with all\n     * of it brought back the hit stops at the gap. */\n    CHECK_EQ(x.f.pc.size(), 20ll);\n    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 0);\n    const std::vector<BlockHash> listed = x.f.pc.restorable_from(a, {});\n    CHECK_EQ((int64_t)listed.size(), 19ll);\n    for (const BlockHash& k : listed) {\n        TierJob j;\n        REQUIRE(x.t.plan_promote(k, &j));\n        int32_t b = -1;\n        CHECK_OK(x.f.kv.reserve_block(G_FULL, &b));\n        j.started = true;\n        j.blocks = { b };\n        x.t.report(j, true, rad_mono_ns());\n        CHECK_OK(x.f.pc.rebind(k, j.blocks));\n    }\n    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 7 * 16);\n    const int64_t spare = x.f.kv.spare_tokens();\n\n    CHECK_EQ(x.f.pc.settle(), 13);\n    CHECK_EQ(x.f.pc.size(), 7ll);\n    CHECK(x.f.kv.spare_tokens() > spare);              /* the restored blocks past the gap went back */\n    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 7 * 16);\n}\n\n/* An import (entries from another server) is prefix-closed: taken parents first whatever order they come in, none\n * without its parent, and removing the first takes the chain. */\nTEST(an_imported_chain_is_linked_and_goes_with_its_first_entry) {\n    TierFixture x;\n    CHECK_OK(x.build());\n    const auto a = tok_run(38800, 336);\n    const std::vector<BlockHash> hs = chain_of(a);\n    const std::vector<int64_t> at{ 3, 1, 0, 2, 5 };   /* out of order, and 5 has no parent */\n    std::vector<std::vector<int32_t>> blocks;\n    for (size_t i = 0; i < at.size(); ++i) {\n        std::vector<int32_t> ids;\n        for (const int32_t g : x.f.pc.entry_groups()) {\n            int32_t id = -1;\n            CHECK_OK(x.f.kv.reserve_block(g, &id));\n            ids.push_back(id);\n        }\n        blocks.push_back(ids);\n    }\n    CHECK_EQ(x.f.pc.import_entries(a, {}, at, blocks), 4ll);\n    CHECK_EQ(x.f.pc.size(), 4ll);\n    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 4 * 16);\n    CHECK(!x.f.pc.indexed(hs[5]));\n\n    x.f.pc.drop_offdevice(hs[0]);\n    CHECK_EQ(x.f.pc.settle(), 4);\n    CHECK_EQ(x.f.pc.size(), 0ll);\n}\n\n/* Intact tail reclamation respects shared prefixes (owners > 1), live sequences, held waiting\n * requests, and in-flight host-to-device promotions. */\n',
          '/* The tiers give up a host-only entry and tell the cache, which removes it at settle(): until then nothing'),
    _edit('kv-cache-mem-test-settle-sweep-3',
          '        REQUIRE(x.t.plan_promote(ch[1], &j1));\n        x.f.pc.drop_offdevice(ch[2]);                  /* reach = 2, resume = 0 */\n        CHECK_EQ(x.f.pc.sweep_dead(), 0);\n        CHECK(!x.t.doomed(ch[1]));\n',
          '        REQUIRE(x.t.plan_promote(ch[1], &j1));\n        x.f.pc.drop_offdevice(ch[2]);                  /* reach = 2, resume = 0 */\n        CHECK_EQ(x.f.pc.settle(), 1);\n        CHECK_EQ(x.f.pc.sweep_dead(), 0);\n        CHECK(!x.t.doomed(ch[1]));\n',
          '        CHECK_EQ(x.f.pc.settle(), 1);'),
    _edit('kv-cache-mem-test-small-pools-1',
          'TEST(vram_budget_kv_zero_dense_offload_gets_1mib_kv_pool) {\n    constexpr int64_t MiB = 1 << 20;\n    constexpr int64_t GiB = 1024 * MiB;\n',
          'TEST(vram_budget_kv_zero_dense_offload_gets_1mib_kv_pool) {\n    constexpr int64_t MiB = 1 << 20;\n    /* A sixteenth of a GiB: the host backend really allocates the pools, and 31 GiB does not fit a CI runner. */\n    constexpr int64_t GiB = 64 * MiB;\n',
          'A sixteenth of a GiB: the host backend really allocates the pools'),
    _edit('kv-cache-mem-test-small-pools-2',
          '        CHECK(has(err, "38.00 GiB"));\n\n        Pools p;\n',
          '        CHECK(has(err, "2.38 GiB"));\n\n        Pools p;\n',
          'CHECK(has(err, "2.38 GiB"));'),
))

CORE_RAD_CORE_H = FilePatch(path="core/rad_core.h", language="none", description="Config.kv_cache_method", edits=(
    _edit('kv-cache-rad-core-h-1',
          '    int32_t              n_cached = 0;        /* of those, how many came from the prefix cache */\n',
          '    int32_t              n_cached = 0;        /* of those, how many came from the prefix cache */\n    /* The tokens, from the start, whose cache entries this request has published or counted as reused; a\n     * preemption keeps it, so the recompute counts neither again. */\n    int32_t              cache_counted = 0;\n',
          '    /* The tokens, from the start, whose cache entries this request has published or counted as reused; a'),
    _edit('kv-cache-rad-core-h-2',
          '    /* BC_RSC26_TIER_VERIFY_CONFIG: --kv-tier-verify. 0 off, 1 every host-tier entry, n one host slot in n. */\n',
          "    /* BC_RSC26_TIER_VERIFY_CONFIG: --kv-tier-verify. 0 off, 1 every host-tier entry, n one host slot in n. */\n    std::string kv_cache_method;              /* the host tier's cache method; empty is the default */\n",
          "    std::string kv_cache_method;              /* the host tier's cache method; empty is the default */"),
))

CORE_CONFIG_CPP = FilePatch(path="core/config.cpp", language="none", description="--kv-cache-method: parse, refuse unknown names, explain, help", edits=(
    _edit('kv-cache-config-cpp-1',
          ' */\n#include "rad_core.h"\n',
          ' */\n#include "cache_method.h"\n#include "rad_core.h"\n',
          '#include "cache_method.h"'),
    # v2.5.0 draft: the 2.4.1 static-table help row (kv-cache-config-cpp-2), the S() parse
    # branch (kv-cache-config-cpp-3) and the explain lambda (kv-cache-config-cpp-4) are one
    # declarative kOpts entry in 2.5.0's rewritten CLI; they merge into this single edit,
    # which keeps the same parse/show logic (a false parse is RAD_E_INVAL from
    # config_parse's dispatch, and the entry's "NAME" arg gives the old need(i) check).
    # Inserted where the old rows sat: after --prefix-cache-ttl, i.e. before --lora (after
    # rad0081's --kv-tier-verify entry once it has landed). kv-cache-config-cpp-3 and
    # -4 are dropped: 2.5.0's option table already does exactly what they did (one
    # ConfigOpt per flag drives --help, parsing and the startup report).
    Edit(id='kv-cache-config-cpp-2',
         anchor=re.escape('        opt_custom("--lora", "ADAPTER",\n'),
         mode="replace",
         text=('        opt_custom("--kv-cache-method", "NAME",\n'
               '                "which entries the host KV tier copies and gives up, and which\\n"\n'
               '                "                                    leave VRAM: copy-all (default) or overlap",\n'
               '                [](const char*, const char* v, Config* c, ParseCtx*) {\n'
               "                    if (!bc::kv_cache::is_cache_method(v)) {\n"
               "                        RAD_ERR(\"--kv-cache-method takes %s, not '%s'\", bc::kv_cache::cache_method_list().c_str(), v);\n"
               '                        return false;\n'
               '                    }\n'
               '                    c->kv_cache_method = v;\n'
               '                    return true;\n'
               '                },\n'
               '                [](const Config& c) {\n'
               '                    return c.kv_cache_method.empty() ? std::string(bc::kv_cache::kDefaultCacheMethod) : c.kv_cache_method;\n'
               '                }),\n'
               '\n'
               '        opt_custom("--lora", "ADAPTER",\n'),
         guard=re.escape('opt_custom("--kv-cache-method", "NAME",'),
         expect_matches=1,
         max_span_lines=2,
         rationale="v2.5.0 declarative option table (config_opts()'s kOpts): --kv-cache-method's "
                   "help, parse and show as one ConfigOpt entry before --lora"),
))

CORE_ENGINE_BRINGUP_CPP = FilePatch(path="core/engine_kv.cpp", language="none", description="the tier takes the configured method", edits=(
    _edit('kv-cache-engine-bringup-cpp-1',
          '            tc.block_tokens    = ranks_[0]->prefix.block_size();\n',
          '            tc.block_tokens    = ranks_[0]->prefix.block_size();\n            tc.method          = cfg_.kv_cache_method;\n',
          '            tc.method          = cfg_.kv_cache_method;'),
))

CORE_ENGINE_CPP = FilePatch(path="core/engine.cpp", language="none", description="the victim plan asks the cache method under the scheduler lock; tier drops are settled after a capacity pass and after a restore's rebinds; a failed rebind leaves the index through the cache", edits=(
    _edit('kv-cache-engine-cpp-1',
          '    P.copy_st.assign(ranks_.size(), 0);\n',
          '    P.copy_st.assign(ranks_.size(), 0);\n    P.issued_ns = rad_mono_ns();\n',
          '    P.issued_ns = rad_mono_ns();'),
    _edit('kv-cache-engine-cpp-2a',
          '        int st = RAD_OK;\n        {\n            const auto lk = sched_.hold();\n            st = report_tier_jobs(P.copy, ok, now);\n',
          '        lead.tiers.note_copy((int64_t)(rad_mono_ns() - P.issued_ns), (int64_t)P.copy.size());\n        int st = RAD_OK;\n        {\n            const auto lk = sched_.hold();\n            st = report_tier_jobs(P.copy, ok, now);\n',
          'lead.tiers.note_copy((int64_t)(rad_mono_ns() - P.issued_ns)'),
    _edit('kv-cache-engine-cpp-2',
          '        if (P.copy.empty() && lead.tiers.writeback_waiting()) {\n            {\n                const auto lk = sched_.hold();\n                lead.tiers.plan_writeback(P.max_copy, &P.copy);\n            }\n            if (!P.copy.empty()) issue_planned_copy(P);\n',
          '        if (P.copy.empty()) {\n            NextStep next = NextStep::Idle;\n            {\n                /* The step these copies will run beside, and the plan made for it, under one lock. */\n                const auto lk = sched_.hold();\n                if (lead.prefix.writeback_waiting()) {\n                    next = sched_.next_step_held();\n                    /* A copy the front does not need waits unless the step is known to carry prompt rows, or none. */\n                    lead.prefix.plan_writeback(P.max_copy, &P.copy,\n                                               next == NextStep::Decode || next == NextStep::Unknown);\n                }\n            }\n            if (!P.copy.empty()) {\n                lead.tiers.note_issued((int)next, (int64_t)P.copy.size());\n                issue_planned_copy(P);\n            }\n',
          '        if (P.copy.empty()) {\n            NextStep next = NextStep::Idle;'),
    _edit('kv-cache-engine-cpp-3',
          '        lead.tiers.plan(P.slow_budget, &jobs);\n        if (!jobs.empty()) {\n            const std::vector<char> ok(jobs.size(), 1);\n            const auto lk = sched_.hold();\n            if (report_tier_jobs(jobs, ok, now) < 0) return;\n',
          "        /* Held for the plan as well: it asks the cache method, and every call to that is made\n         * under this lock (cache_method.h) -- a request cancelled on a server thread asks it too. */\n        const auto lk = sched_.hold();\n        lead.tiers.plan(P.slow_budget, &jobs);\n        if (!jobs.empty()) {\n            const std::vector<char> ok(jobs.size(), 1);\n            if (report_tier_jobs(jobs, ok, now) < 0) return;\n            /* The drops' subtrees leave the index (prefix closure). */\n            (void)lead.prefix.settle();\n",
          '        /* Held for the plan as well: it asks the cache method, and every call to that is made'),
    _edit('kv-cache-engine-cpp-4',
          '            if (!lead.tiers.writeback_waiting()) break;\n            lead.tiers.plan_writeback(P.max_copy, &P.copy);\n            if (P.copy.empty()) break;\n            issue_planned_copy(P);\n',
          '            if (!lead.prefix.writeback_waiting()) break;\n            lead.prefix.plan_writeback(P.max_copy, &P.copy);\n            if (P.copy.empty()) break;\n            lead.tiers.note_issued(IdleTiers::kIssuedFlush, (int64_t)P.copy.size());\n            issue_planned_copy(P);\n',
          '            if (!lead.prefix.writeback_waiting()) break;'),
    _edit('kv-cache-engine-cpp-4b',
          '        if (report_tier_jobs(P.copy, ok, rad_mono_ns()) < 0) return false;\n        P.copy.clear();\n        landed = landed || good;\n',
          '        lead.tiers.note_copy((int64_t)(rad_mono_ns() - P.issued_ns), (int64_t)P.copy.size());\n        if (report_tier_jobs(P.copy, ok, rad_mono_ns()) < 0) return false;\n        P.copy.clear();\n        landed = landed || good;\n',
          # Both lines: the note_copy line alone already exists elsewhere in engine.cpp.
          '        lead.tiers.note_copy((int64_t)(rad_mono_ns() - P.issued_ns), (int64_t)P.copy.size());\n        if (report_tier_jobs(P.copy, ok, rad_mono_ns()) < 0) return false;'),
    _edit('kv-cache-engine-cpp-5',
          "            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0)\n                return RestoreResult::Cut;\n            /* Rebind every entry that came back, not only the leading run: the tiers already\n             * marked each resident at its new blocks. A job's blocks are one per entry slot. */\n            const std::vector<int32_t>& cg = pc.entry_groups();\n            for (size_t i = 0; i < jobs.size(); ++i) {\n                TierJob& j = jobs[i];\n                if (!ok[i]) { res = RestoreResult::Cut; continue; }\n                const int rb = pc.rebind(j.key, j.blocks);\n                if (rb == RAD_OK) back.push_back(i);   /* BC_RSC26_HOST_TOKENS_BACK */\n                if (rb != RAD_OK) {\n                    /* No entry to land in: release the reserved blocks and forget the tier record,\n                     * which would otherwise release them later from under their next owner. */\n                    if (drain_tier_streams() < 0) return RestoreResult::Cut;\n                    for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)\n                        if (j.blocks[k] >= 0) ranks_[0]->kv.release_block(cg[k], j.blocks[k]);\n                    ranks_[0]->tiers.forget(j.key);\n                    /* BC_RSC26_REBIND_LOST: the chain is no longer whole from here; the request must not be told it\n                     * was, and the loss is counted apart from transfer failures. */\n                    ranks_[0]->tiers.note_rebind_lost();\n                    res = RestoreResult::Cut;\n                }\n",
          "            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0) {\n                /* The streams could not be fenced: the engine is failing. What the reports dropped still leaves\n                 * the index before anything looks it up again. */\n                (void)pc.settle();\n                return RestoreResult::Cut;\n            }\n            /* Rebind every entry that came back, not only the leading run: the tiers already\n             * marked each resident at its new blocks. A job's blocks are one per entry slot. */\n            const std::vector<int32_t>& cg = pc.entry_groups();\n            for (size_t i = 0; i < jobs.size(); ++i) {\n                TierJob& j = jobs[i];\n                if (!ok[i]) { res = RestoreResult::Cut; continue; }\n                const int rb = pc.rebind(j.key, j.blocks);\n                if (rb == RAD_OK) back.push_back(i);   /* BC_RSC26_HOST_TOKENS_BACK */\n                if (rb != RAD_OK) {\n                    /* No entry to land in: release the reserved blocks and forget the tier record,\n                     * which would otherwise release them later from under their next owner. */\n                    if (drain_tier_streams() < 0) return RestoreResult::Cut;\n                    for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)\n                        if (j.blocks[k] >= 0) ranks_[0]->kv.release_block(cg[k], j.blocks[k]);\n                    /* Out of the index with its subtree at the settle below, as a failed promotion is. */\n                    pc.abandon(j.key);\n                    /* BC_RSC26_REBIND_LOST: the chain is no longer whole from here; the request must not be told it\n                     * was, and the loss is counted apart from transfer failures. */\n                    ranks_[0]->tiers.note_rebind_lost();\n                    res = RestoreResult::Cut;\n                }\n            }\n            /* An entry whose promotion failed leaves the index with its subtree, after the rebinds: a descendant\n             * that came back is the cache's by now and is released once, by the cache. Only what is still indexed\n             * counts as restored. */\n            if (pc.settle() > 0) {\n                res = RestoreResult::Cut;\n                std::vector<size_t> kept;\n                for (const size_t i : back)\n                    if (pc.indexed(jobs[i].key)) kept.push_back(i);\n                back.swap(kept);\n",
          '            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0) {'),
    _edit('kv-cache-engine-cpp-save-plan',
          "            if (!lead.prefix.writeback_waiting()) break;\n            lead.prefix.plan_writeback(P.max_copy, &P.copy);\n",
          "            if (P.saving) {   /* BC_RSC38_SAVE_DRAIN */\n                lead.prefix.plan_save_copies(P.max_copy, &P.copy);\n            } else {\n                if (!lead.prefix.writeback_waiting()) break;\n                lead.prefix.plan_writeback(P.max_copy, &P.copy);\n            }\n",
          "BC_RSC38_SAVE_DRAIN"),
    _edit('kv-cache-engine-cpp-save-drain',
          "           flush_copies()) {}\n    PrefixCache::FileStats st;\n",
          "           flush_copies()) {}\n    /* BC_RSC38_SAVE_VRAM: an exclusive method copies an entry only as it nears the end of VRAM, so the last\n     * conversation may have no host copy, and only host copies are written. */\n    if (pump_) {\n        pump_->saving = true;\n        while (flush_copies()) {}\n        pump_->saving = false;\n    }\n    PrefixCache::FileStats st;\n",
          "BC_RSC38_SAVE_VRAM"),
))

CORE_ENGINE_PRIV_H = FilePatch(path="core/engine_priv.h", language="none", description="when the copy batch in flight was issued", edits=(
    _edit('kv-cache-engine-priv-h-1',
          '    std::vector<int>     copy_st;    /* per rank: 0 in flight, 1 landed, negative failed */\n',
          '    std::vector<int>     copy_st;    /* per rank: 0 in flight, 1 landed, negative failed */\n    uint64_t             issued_ns = 0;\n    bool                 saving = false; /* the stop before a save: copy what lives only in VRAM */\n',
          '    uint64_t             issued_ns = 0;'),
))

CORE_SCHED_MEM_IFACE_H = FilePatch(path="core/sched/mem_iface.h", language="none", description="the prefix cache learns the scheduler's reserve (note_reserve); the bounded flush carries the room asked for", edits=(
    _edit('kv-cache-mem-iface-h-1',
          '    virtual const std::vector<int32_t>& cached_groups() const = 0;\n',
          '    virtual const std::vector<int32_t>& cached_groups() const = 0;\n    /* An admitted request adopted the entries covering tokens [r.cache_counted, r.n_cached). */\n    virtual void note_adopted(const Request&) {}\n',
          '    /* An admitted request adopted the entries covering tokens [r.cache_counted, r.n_cached). */'),
    _edit('kv-cache-mem-iface-h-2',
          '    virtual int64_t trim(int64_t n_entries) = 0;\n',
          '    virtual int64_t trim(int64_t n_entries) = 0;\n    /* The free blocks the scheduler keeps in reserve for a cached group (trim_prefix_cache): the near-term demand a\n     * cache method may want copied ahead. */\n    virtual void note_reserve(int32_t /*group*/, int64_t /*blocks*/) {}\n    /* Whether what is cleared ahead of need keeps a copy. */\n    virtual bool keeps_copies() const { return true; }\n',
          '    /* The free blocks the scheduler keeps in reserve for a cached group (trim_prefix_cache): the near-term demand a'),
    _edit('kv-cache-mem-iface-h-3',
          "        if (k < need && flush_fn && flush_fn()) (void)m->trim_for(r.prompt, mm_, need - k);\n        /* Landing copies may have moved records; take the chain again against the room made. */\n        if (whole_only) {\n            want = eligible(INT64_MAX, nullptr);   /* BC_RSC26_HOST_TOKENS_P2 */\n            if ((int64_t)want.size() <= m->restore_room()) return want;\n            if (res) *res = RestoreResult::Declined;\n            return {};\n        }\n        bool cut = false;\n        want = eligible(m->restore_room(), &cut);   /* BC_RSC26_HOST_TOKENS_P3 */\n        if (cut && res) *res = RestoreResult::Cut;\n        return want;\n    }\n    void begin_step() override { m->begin_step(); }\n    void retire_ckpt_slot(int32_t slot) override { m->retire_ckpt_slot(slot); }\n    void hold(const Request& r) override {\n        media_keys(r, &mm_, salt_id);\n        m->hold(r.id, r.prompt, mm_);\n    }\n    void release(const Request& r) override { m->release(r.id); }\n    const std::vector<int32_t>& cached_groups() const override { return m->cached_groups(); }\n    void set_drafter_floor(int64_t tokens) override { m->set_drafter_floor(tokens); }\n\n    /* Indexes prompt ++ output: the next turn sends the reply back in its prompt, so indexing the\n     * prompt alone would stop hitting at the first assistant token. */\n    int insert(const Request& r, const std::vector<std::vector<int32_t>>& blocks,\n               int64_t n_tokens) override {\n        std::vector<int32_t> toks;\n        toks.reserve(r.prompt.size() + r.output.size());\n        toks.insert(toks.end(), r.prompt.begin(), r.prompt.end());\n        toks.insert(toks.end(), r.output.begin(), r.output.end());\n        if (n_tokens > (int64_t)toks.size()) n_tokens = (int64_t)toks.size();\n        /* r.id is the session, the same id reserve_checkpoint keys its snapshots by.\n         * The slot rides along so the session row knows which adapter answered last. */\n        media_keys(r, &mm_, salt_id);\n        return m->insert(r.id, toks, mm_, blocks, n_tokens, r.session_label, r.lora_slot);\n    }\n    /* Installed by the engine when the idle tiers are on: lands every pending host copy now and\n     * returns whether any landed. Runs on the step thread under the scheduler's lock. */\n    std::function<bool()> flush_fn;\n    /* Under pressure, first drop entries whose host copy has landed (trim), then land pending\n     * copies and trim again. Only the rest is erased; with tiers on, an erase is warned about,\n     * since a later turn will prefill that conversation again. */\n    int64_t evict(int64_t n) override {\n        int64_t k = m->trim(n);\n        if (k < n && flush_fn && flush_fn()) k += m->trim(n - k);\n",
          "        if (k < need && flush_for(need - k, true)) (void)m->trim_for(r.prompt, mm_, need - k);\n        /* Landing copies may have moved records; take the chain again against the room made. */\n        if (whole_only) {\n            want = eligible(INT64_MAX, nullptr);   /* BC_RSC26_HOST_TOKENS_P2 */\n            if ((int64_t)want.size() <= m->restore_room()) return want;\n            if (res) *res = RestoreResult::Declined;\n            return {};\n        }\n        bool cut = false;\n        want = eligible(m->restore_room(), &cut);   /* BC_RSC26_HOST_TOKENS_P3 */\n        if (cut && res) *res = RestoreResult::Cut;\n        return want;\n    }\n    void begin_step() override { m->begin_step(); }\n    void note_adopted(const Request& r) override {\n        media_keys(r, &mm_, salt_id);\n        m->note_adopted(sequence_tokens(r), mm_, r.cache_counted, r.n_cached);\n    }\n    /* prompt ++ output: after a preemption the recompute's hit reaches into the output. */\n    static std::vector<int32_t> sequence_tokens(const Request& r) {\n        std::vector<int32_t> toks;\n        toks.reserve(r.prompt.size() + r.output.size());\n        toks.insert(toks.end(), r.prompt.begin(), r.prompt.end());\n        toks.insert(toks.end(), r.output.begin(), r.output.end());\n        return toks;\n    }\n    void hold(const Request& r) override {\n        media_keys(r, &mm_, salt_id);\n        m->hold(r.id, r.prompt, mm_);\n    }\n    void release(const Request& r) override { m->release(r.id); }\n    const std::vector<int32_t>& cached_groups() const override { return m->cached_groups(); }\n    void set_drafter_floor(int64_t tokens) override { m->set_drafter_floor(tokens); }\n\n    /* Indexes prompt ++ output: the next turn sends the reply back in its prompt, so indexing the\n     * prompt alone would stop hitting at the first assistant token. */\n    int insert(const Request& r, const std::vector<std::vector<int32_t>>& blocks,\n               int64_t n_tokens) override {\n        const std::vector<int32_t> toks = sequence_tokens(r);\n        if (n_tokens > (int64_t)toks.size()) n_tokens = (int64_t)toks.size();\n        /* r.id is the session, the same id reserve_checkpoint keys its snapshots by.\n         * The slot rides along so the session row knows which adapter answered last. */\n        media_keys(r, &mm_, salt_id);\n        return m->insert(r.id, toks, mm_, blocks, n_tokens, r.session_label, r.lora_slot, r.cache_counted);\n    }\n    /* Installed by the engine when the idle tiers are on: lands every pending host copy now and\n     * returns whether any landed. Runs on the step thread under the scheduler's lock. */\n    std::function<bool()> flush_fn;\n    /* flush_fn for `need` entries of room (PrefixCache::set_demand). */\n    bool flush_for(int64_t need, bool restore) {\n        if (!flush_fn) return false;\n        m->set_demand(need, restore);\n        struct End {\n            decltype(m) cache;\n            ~End() { cache->set_demand(0, false); }\n        } end{ m };\n        return flush_fn();\n    }\n    /* Under pressure, first drop entries whose host copy has landed (trim), then land pending\n     * copies and trim again. Only the rest is erased; with tiers on, an erase is warned about,\n     * since a later turn will prefill that conversation again. */\n    int64_t evict(int64_t n) override {\n        int64_t k = m->trim(n);\n        if (k < n && flush_for(n - k, false)) k += m->trim(n - k);\n",
          '        if (k < need && flush_for(need - k, true)) (void)m->trim_for(r.prompt, mm_, need - k);'),
    _edit('kv-cache-mem-iface-h-4',
          '    int64_t trim(int64_t n) override { return m->trim(n); }\n',
          '    int64_t trim(int64_t n) override { return m->trim(n); }\n    void note_reserve(int32_t group, int64_t blocks) override { m->note_reserve(group, blocks); }\n    bool keeps_copies() const override { return m->bc_keeps_copies(); }\n',
          '    void note_reserve(int32_t group, int64_t blocks) override { m->note_reserve(group, blocks); }'),
))

CORE_SCHED_SCHEDULER_H = FilePatch(path="core/sched/scheduler.h", language="none", description="Scheduler::beside_decode_only: whether the step beside a tier copy is decode-only", edits=(
    _edit('kv-cache-scheduler-h-1',
          'namespace rad {\n',
          "namespace rad {\n\n/* What a coming step carries. Decode: decode rows only -- one issued ahead, a prefill held back by\n * --prefill-interleave, or no prefill running and no admission possible. Prefill: prompt rows (a running\n * request's, whether prompt or output recomputed after a preemption; or a prompt admitted with nothing\n * decoding). Unknown: only decoders run, and a request waits that admission may or may not take. */\nenum class NextStep { Idle, Prefill, Decode, Unknown };\n",
          '/* What a coming step carries. Decode: decode rows only -- one issued ahead, a prefill held back by'),
    _edit('kv-cache-scheduler-h-2',
          '        return (int64_t)req->prompt.size() + (int64_t)req->output.size();\n',
          '        return (int64_t)req->prompt.size() + (int64_t)req->output.size();\n    }\n    /* A step gives it prompt rows: prompt left, or output left to recompute after a preemption. */\n    bool     prefill_left() const {\n        return req->n_computed < (int64_t)req->prompt.size() || req->n_computed + 1 < seq_len();\n',
          '    /* A step gives it prompt rows: prompt left, or output left to recompute after a preemption. */'),
    _edit('kv-cache-scheduler-h-3',
          '    SchedMetrics         observed_metrics() const;\n',
          '    SchedMetrics         observed_metrics() const;\n    /* What the step a tier copy planned now runs beside will carry, as step() would plan it (NextStep). The\n     * caller holds hold(), so that the answer and the plan made from it see the same queues. */\n    NextStep             next_step_held() const;\n    NextStep             next_step() const {\n        std::lock_guard<std::mutex> lk(mu_);\n        return next_step_held();\n    }\n',
          '    /* What the step a tier copy planned now runs beside will carry, as step() would plan it (NextStep). The'),
    _edit('kv-cache-scheduler-h-4',
          '    bool     next_open_ = false;\n',
          "    bool     next_open_ = false;\n    /* A running request past its prefill: what a decode-only step needs (--prefill-interleave's hold). */\n    bool     any_decoding_locked() const;\n",
          "    /* A running request past its prefill: what a decode-only step needs (--prefill-interleave's hold). */"),
))

CORE_SCHED_SCHEDULER_CPP = FilePatch(path="core/sched/scheduler.cpp", language="none", description="the reserve trim reports its reserve to the prefix cache", edits=(
    _edit('kv-cache-scheduler-cpp-1',
          '        const int64_t reserve = total / 4;          /* a quarter of the pool stays free */\n',
          '        const int64_t reserve = total / 4;          /* a quarter of the pool stays free */\n        pc_->note_reserve(g, reserve);\n',
          '        pc_->note_reserve(g, reserve);'),
    _edit('kv-cache-scheduler-cpp-2',
          '            if (rc < 0)\n                RAD_DEBUG("prefix cache: request %llu not published: %s",\n                          (unsigned long long)s.req->id, rad_strerror(rc));\n            trim_prefix_cache(rc >= 0 ? s.req.get() : nullptr, rc >= 0 ? n_pub : 0);\n            return rc >= 0;\n        }\n    }\n    return false;\n',
          '            if (rc >= 0) s.req->cache_counted = std::max(s.req->cache_counted, s.req->n_computed);\n            if (rc < 0)\n                RAD_DEBUG("prefix cache: request %llu not published: %s",\n                          (unsigned long long)s.req->id, rad_strerror(rc));\n            trim_prefix_cache(rc >= 0 ? s.req.get() : nullptr, rc >= 0 ? n_pub : 0);\n            return rc >= 0;\n        }\n    }\n    return false;\n}\n\nbool Scheduler::any_decoding_locked() const {\n    for (const int32_t slot : running_) {\n        const SchedReq& s = *reqs_[(size_t)slot];\n        if (s.req && s.running && !s.exporting && !s.prefill_left()) return true;\n    }\n    return false;\n}\n\nNextStep Scheduler::next_step_held() const {\n    if (next_open_) return NextStep::Decode;          /* a step issued ahead carries decode rows only */\n    /* With nothing running the next step is a prompt or nothing. */\n    if (running_.empty()) return waiting_.empty() ? NextStep::Idle : NextStep::Prefill;\n    /* step() holds every running prefill and admits nothing while decode-only steps are owed. */\n    if (cfg_.prefill_interleave != 0 && interleave_left_ > 0 && any_decoding_locked()) return NextStep::Decode;\n    for (const int32_t slot : running_) {\n        const SchedReq& s = *reqs_[(size_t)slot];\n        if (s.req && s.prefill_left()) return NextStep::Prefill;\n    }\n    /* Only decoders run. A waiting request with a place free may join, or may not fit. */\n    if (!waiting_.empty() && !free_cards_.empty() && (int64_t)running_.size() < max_in_flight())\n        return NextStep::Unknown;\n    return NextStep::Decode;\n',
          '            if (rc >= 0) s.req->cache_counted = std::max(s.req->cache_counted, s.req->n_computed);'),
    _edit('kv-cache-scheduler-cpp-4',
          '    if (short_by > 0) {\n        if (spare && spare_tokens > 0) (void)pc_->trim_sparing(*spare, spare_tokens, short_by);\n',
          '    /* BC_RSC60: ahead of need, clear only what keeps a copy in RAM. The rest goes when a request needs the room. */\n    if (short_by > 0 && pc_->keeps_copies()) {\n        if (spare && spare_tokens > 0) (void)pc_->trim_sparing(*spare, spare_tokens, short_by);\n',
          '    /* BC_RSC60: ahead of need, clear only what keeps a copy in RAM.'),
    _edit('kv-cache-scheduler-cpp-3',
          '\n    if (s.card < 0) { s.card = free_cards_.back(); free_cards_.pop_back(); }\n',
          '\n    /* What this admission adopted counts as reused here, where no refusal can give the hit back. */\n    if (cfg_.prefix_cache && pc_ && r.n_cached > r.cache_counted) {\n        pc_->note_adopted(r);\n        r.cache_counted = r.n_cached;\n    }\n\n    if (s.card < 0) { s.card = free_cards_.back(); free_cards_.pop_back(); }\n',
          '    /* What this admission adopted counts as reused here, where no refusal can give the hit back. */'),
))

CORE_MEM_KVTIER_H = FilePatch(path="core/mem/kvtier.h", language="none", description="the tier holds a cache method; a source sink for write-backs forgotten while out", edits=(
    _edit('kv-cache-kvtier-h-1',
          ' * Host memory is the last tier. When a copy needs a slot and the arena is full, the least\n * valuable host-only entries are dropped, one per copy refused, and only ones less valuable than\n * that copy: older, or as old and deeper in their chain. A copy nothing can make room for is not\n * taken and its entry stays in VRAM only. A conversation larger than the tier so keeps its start\n * on the host, the part a lookup reaches first, instead of dropping its first block for its last\n * one. Nothing goes to disk: a disk tier would be written at the prefill rate to save re-prefills\n',
          " * Host memory is the last tier. What is copied, which host-only entries make room and which\n * entries leave VRAM are the cache method's decisions (BigCherry's components/kv-cache, chosen by\n * --kv-cache-method); this object and the prefix cache check each one against what they own. A\n * copy the method gives up on is not taken and its entry stays in VRAM only. Nothing goes to disk: a disk tier would be written at the prefill rate to save re-prefills\n",
          ' * Host memory is the last tier. What is copied, which host-only entries make room and which'),
    _edit('kv-cache-kvtier-h-2',
          '#include "mem/hostarena.h"\n',
          '#include "cache_method.h"\n#include "mem/hostarena.h"\n',
          '#include "cache_method.h"'),
    _edit('kv-cache-kvtier-h-3',
          '#include <atomic>\n',
          '#include <array>\n#include <atomic>\n',
          '#include <array>'),
    _edit('kv-cache-kvtier-h-4',
          '        bool    unified_off     = false;\n',
          "        bool    unified_off     = false;\n        /* The cache method's name; empty is the default one. */\n        std::string method;\n",
          "        /* The cache method's name; empty is the default one. */"),
    _edit('kv-cache-kvtier-h-5',
          '     * Up to `max_entries` records waiting for a host copy, oldest first, as WriteBack jobs with\n     * host slots allocated. Blocks only: snapshots are already in host memory.\n     *\n     * Each returned record is `pending` until report(). A job the full arena cannot take stays\n     * queued when a host-only entry is worth less than it, and the next plan() drops one such\n     * entry for it; otherwise it leaves the queue and its entry stays in VRAM only (Stats::\n     * held_back, and a warning naming --prefix-cache-mib). */\n',
          '     * Records waiting for a host copy, oldest first, are put to the cache method, at most\n     * `max_entries` of them; the ones it copies become WriteBack jobs with host slots allocated.\n     * Blocks only: snapshots are already in host memory.\n     *\n     * Each returned record is `pending` until report(). One the method retries stays queued and\n     * the next plan() asks it for a victim; one it holds back leaves the queue and its entry stays\n     * in VRAM only (Stats::held_back, and a warning naming --prefix-cache-mib). */\n',
          '     * Records waiting for a host copy, oldest first, are put to the cache method, at most'),
    _edit('kv-cache-kvtier-h-6',
          '     * Make room for the copies refused since the last plan, one DropHost job each, taking the\n     * least valuable host-only entries and only ones worth less than the copy they make room\n     * for; `budget` bounds one plan. */\n',
          '     * Make room for the copies retried since the last plan: DropHost jobs for the host-only\n     * entries the method gives up; `budget` bounds one plan. */\n',
          '     * Make room for the copies retried since the last plan: DropHost jobs for the host-only'),
    _edit('kv-cache-kvtier-h-7',
          '        int64_t restores = 0, restore_ns = 0, flushes = 0, flush_ns = 0;\n',
          '        int64_t restores = 0, restore_ns = 0, flushes = 0, flush_ns = 0;\n        /* Copy batches from issue to landed on every rank: how long the link had tier copies on it. */\n        int64_t copy_batches = 0, copy_ns = 0, copy_ns_max = 0, copy_bytes = 0;\n        /* Tier ticks that planned no copy the front did not need, because the step beside them was decode-only. */\n        int64_t paced = 0;                     /* ticks capped, not entries or bytes held back */\n        /* Entries sent to be copied, by what the step beside them was to carry (NextStep: idle, prefill, decode,\n         * unknown) and, last, by a synchronous flush. Under decode and unknown only copies the front needs. */\n        std::array<int64_t, 5> issued{};\n        /* Reclaims, by whether the entry next to leave VRAM had its host copy (exclusive methods). */\n        int64_t front_clean = 0, front_unclean = 0;\n',
          '        /* Copy batches from issue to landed on every rank: how long the link had tier copies on it. */'),
    _edit('kv-cache-kvtier-h-8',
          '        bool     pending = false;\n',
          "        uint64_t left = 0;          /* when it last left VRAM, counted: an exclusive method's host order */\n        bool     pending = false;\n",
          "        uint64_t left = 0;          /* when it last left VRAM, counted: an exclusive method's host order */"),
    _edit('kv-cache-kvtier-h-10',
          '    std::string report_;\n',
          '    std::string report_;\n#include "engine/tier_members.inc"     // BigCherry: the kv-cache component\'s members\n',
          '#include "engine/tier_members.inc"     // BigCherry: the kv-cache component\'s members'),
))

CORE_MEM_KVTIER_CPP = FilePatch(path="core/mem/kvtier.cpp", language="none", description="write-back and host victims are the method's decisions; the source sink", edits=(
    _edit('kv-cache-kvtier-cpp-1',
          '#include <cstdio>\n#include <unordered_set>\n',
          '#include <utility>\n#include <cstdio>\n#include <unordered_map>\n',
          '#include <unordered_map>'),
    _edit('kv-cache-kvtier-cpp-2',
          '    cfg_ = c;\n',
          '    cfg_ = c;\n    method_ = bc::kv_cache::make_cache_method(cfg_.method);\n    if (!method_) {\n        RAD_ERR("kv tiers: unknown cache method \'%s\' (--kv-cache-method takes: %s)", cfg_.method.c_str(),\n                bc::kv_cache::cache_method_list().c_str());\n        method_ = bc::kv_cache::make_cache_method({});\n        cfg_ = Config{};\n        return RAD_E_INVAL;\n    }\n',
          '    method_ = bc::kv_cache::make_cache_method(cfg_.method);'),
    _edit('kv-cache-kvtier-cpp-3',
          '        report_ = buf;\n',
          '        report_ = buf;\n        report_ += "\\nkv tiers: cache method " + std::string(method_->name());\n',
          '        report_ += "\\nkv tiers: cache method " + std::string(method_->name());'),
    _edit('kv-cache-kvtier-cpp-4',
          '    r.it = host_lru_.emplace_hint(host_lru_.end(), LruKey{ r.used_ns, r.depth }, key);\n    r.listed = true;\n}\n\nbool IdleTiers::wants_copy(const Rec& r) const {\n    if (r.pending || r.doomed || r.wb_fails >= 3) return false;\n    return host_on() && r.tier == KVTier::Device && r.host_slot < 0 && !r.blocks.empty();\n}\n\nvoid IdleTiers::queue_copy(const BlockHash& key, Rec& r) {\n    if (!wants_copy(r)) return;\n    /* A fresh entry worth more than the coldest host entry can make room via plan_writeback,\n     * even if it was already queued while the tier was stuck. */\n    if (wb_stuck_ && !host_lru_.empty() &&\n        LruOrder()(host_lru_.begin()->first, LruKey{ r.used_ns, r.depth }))\n        wb_stuck_ = false;\n    if (r.queued) return;\n',
          '    const LruKey at = method_->exclusive() ? LruKey{ r.left, 0 } : LruKey{ r.used_ns, r.depth };\n    r.it = host_lru_.emplace_hint(host_lru_.end(), at, key);\n    r.listed = true;\n}\n\nbool IdleTiers::wants_copy(const Rec& r) const {\n    if (r.pending || r.doomed || r.wb_fails >= 3) return false;\n    return host_on() && r.tier == KVTier::Device && r.host_slot < 0 && !r.blocks.empty();\n}\n\nvoid IdleTiers::queue_copy(const BlockHash& key, Rec& r) {\n    if (!wants_copy(r) || method_->exclusive()) return;\n    /* A fresh entry worth more than the coldest host entry can make room via plan_writeback,\n     * even if it was already queued while the tier was stuck. */\n    if (wb_stuck_ && !host_lru_.empty() &&\n        LruOrder()(host_lru_.begin()->first, LruKey{ r.used_ns, r.depth }))\n        wb_stuck_ = false;\n    if (r.queued) return;\n',
          '    const LruKey at = method_->exclusive() ? LruKey{ r.left, 0 } : LruKey{ r.used_ns, r.depth };'),
    _edit('kv-cache-kvtier-cpp-5',
          '    auto ro = roots_.find(key);\n    if (ro == roots_.end()) return;\n    const std::vector<uint64_t> ids = ro->second;       /* drop_session rewrites the list */\n    for (uint64_t id : ids) drop_session(id);\n',
          '    /* Taken out whole, not copied: a removal calls this half way through, so it allocates nothing. */\n    const auto ro = roots_.extract(key);\n    if (ro.empty()) return;\n    for (uint64_t id : ro.mapped()) drop_session(id);\n',
          '    /* Taken out whole, not copied: a removal calls this half way through, so it allocates nothing. */'),
    _edit('kv-cache-kvtier-cpp-9',
          '    if (r.doomed) {\n',
          '    if (r.doomed) {\n        /* The copy has stopped reading its GPU source on every rank (reports follow the fence). */\n        if (job.kind == TierJob::Kind::WriteBack && on_source_) on_source_(job.key);\n',
          '        /* The copy has stopped reading its GPU source on every rank (reports follow the fence). */'),
    _edit('kv-cache-kvtier-cpp-10',
          '                queue_clean(job.key, r);\n',
          '                /* An exclusive method keeps the copy as surplus (PrefixCache::surplus_) until a copy needs its slot. */\n                if (!method_->exclusive()) queue_clean(job.key, r);\n',
          '                /* An exclusive method keeps the copy as surplus (PrefixCache::surplus_) until a copy needs its slot. */'),
    _edit('kv-cache-kvtier-cpp-11',
          '    room_.clear();\n    wb_stuck_ = false;\n',
          '    bc_room_.clear();\n    wb_stuck_ = false;\n',
          '    bc_room_.clear();'),
    _edit('kv-cache-kvtier-cpp-12',
          '    return !room_.empty();\n',
          '    return !bc_room_.empty();\n',
          '    return !bc_room_.empty();'),
    _edit('kv-cache-kvtier-cpp-13',
          'void IdleTiers::plan_writeback(int64_t max_entries, std::vector<TierJob>* out) {\n',
          "void IdleTiers::plan_writeback(int64_t max_entries, std::vector<TierJob>* out) {\n    return bc_plan_writeback(max_entries, out);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          "    return bc_plan_writeback(max_entries, out);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it"),
    _edit('kv-cache-kvtier-cpp-14',
          '    return !r.queued || (wb_stuck_ && room_.empty() && arena_.full());\n',
          '    /* An exclusive method copies an entry when it comes to the front, so one is always coming. */\n    if (method_->exclusive()) return false;\n    return !r.queued || (wb_stuck_ && bc_room_.empty() && arena_.full());\n',
          '    /* An exclusive method copies an entry when it comes to the front, so one is always coming. */'),
    _edit('kv-cache-kvtier-cpp-15',
          '    ++stats_.dropped;\n',
          '    r.left = ++left_seq_;\n    ++stats_.dropped;\n',
          '    r.left = ++left_seq_;'),
    _edit('kv-cache-kvtier-cpp-16',
          'void IdleTiers::plan(int budget, std::vector<TierJob>* out) {\n',
          "void IdleTiers::plan(int budget, std::vector<TierJob>* out) {\n    return bc_plan(budget, out);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          "    return bc_plan(budget, out);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it"),
    _edit('kv-cache-kvtier-cpp-17',
          '    /* The list holds no pending record (relist), so every key here can go now. */\n    for (auto it = host_lru_.begin();\n         it != host_lru_.end() && it->first.used_ns < cutoff_ns && out->size() < max; ++it)\n        out->push_back(it->second);\n',
          '    /* The list holds no pending record (relist), so every key here can go now. In leaving order (an exclusive\n     * method) the walk still stops at the first record in use since the cutoff: one behind it waits for it. */\n    for (auto it = host_lru_.begin(); it != host_lru_.end() && out->size() < max; ++it) {\n        const auto r = recs_.find(it->second);\n        if (r == recs_.end() || r->second.used_ns >= cutoff_ns) break;\n        out->push_back(it->second);\n    }\n',
          '    /* The list holds no pending record (relist), so every key here can go now. In leaving order (an exclusive'),
))

CORE_MEM_PREFIX_H = FilePatch(path="core/mem/prefix.h", language="none", description="reclaim walks; the index as a tree (parent and child links, depth, generation) for prefix closure", edits=(
    _edit('kv-cache-prefix-h-1',
          '#include "mem/kv.h"\n',
          '#include "cache_method.h"\n#include "mem/kv.h"\n',
          '#include "cache_method.h"'),
    _edit('kv-cache-prefix-h-2',
          'class IdleTiers;\n',
          'class IdleTiers;\nstruct TierJob;\n',
          'struct TierJob;'),
    _edit('kv-cache-prefix-h-3',
          '               int32_t lora_slot = -1);\n',
          '               int32_t lora_slot = -1,\n               int64_t counted_tokens = 0);   /* Request::cache_counted */\n',
          '               int32_t lora_slot = -1,'),
    _edit('kv-cache-prefix-h-4',
          '    void set_tiers(IdleTiers* t) { tiers_ = t; }\n',
          '    void set_tiers(IdleTiers* t);\n',
          '    void set_tiers(IdleTiers* t);'),
    _edit('kv-cache-prefix-h-5',
          '     * back to the pool. Returns how many entries were taken. */\n',
          '     * back to the pool, as does a block whose parent is not in the index (no lookup could reach it). Returns how\n     * many entries were taken. */\n',
          '     * back to the pool, as does a block whose parent is not in the index (no lookup could reach it). Returns how'),
    _edit('kv-cache-prefix-h-6',
          '        int64_t drop[kDropFroms][kDropWhys] = {};\n',
          '        int64_t drop[kDropFroms][kDropWhys] = {};\n        /* Entries removed with an ancestor (prefix closure), and evictions refused because a descendant is held\n         * or read by a live sequence. */\n        int64_t subtree = 0, evict_blocked = 0;\n',
          '        /* Entries removed with an ancestor (prefix closure), and evictions refused because a descendant is held'),
    _edit('kv-cache-prefix-h-7',
          '        std::list<BlockHash>::iterator lru;\n',
          '        std::list<BlockHash>::iterator lru;\n#include "engine/prefix_entry.inc"     // BigCherry: the kv-cache component\'s fields of Entry\n',
          '#include "engine/prefix_entry.inc"     // BigCherry: the kv-cache component\'s fields of Entry'),
    _edit('kv-cache-prefix-h-8',
          '        bool      doomed = false;\n',
          '        bool      doomed = false;\n        /* Its prefix entry left the index while a pass read or wrote the slot: never valid again (a later\n         * publication of the same key does not revive it), retired at the next begin_step. */\n        bool      dead = false;\n',
          '        /* Its prefix entry left the index while a pass read or wrote the slot: never valid again (a later'),
    _edit('kv-cache-prefix-h-10',
          '    std::string report_;\n',
          '    std::string report_;\n#include "engine/prefix_members.inc"   // BigCherry: the kv-cache component\'s members\n',
          '#include "engine/prefix_members.inc"   // BigCherry: the kv-cache component\'s members'),
))

CORE_MEM_PREFIX_CPP = FilePatch(path="core/mem/prefix.cpp", language="none", description="leaving VRAM is the method's decision, checked and applied here; removing an entry for good removes its subtree", edits=(
    _edit('kv-cache-prefix-cpp-1',
          '    kv_ = kv;\n    enabled_ = false;\n    has_linear_ = false;\n    block_size_ = 0;\n    interval_ = 0;\n    groups_.clear();\n    per_.clear();\n    entry_groups_.clear();\n    map_.clear(); lru_.clear();\n',
          '    cursor_ = lru_.end();\n    clean_front_ = 0;\n    kv_ = kv;\n    enabled_ = false;\n    has_linear_ = false;\n    block_size_ = 0;\n    interval_ = 0;\n    groups_.clear();\n    per_.clear();\n    entry_groups_.clear();\n    map_.clear(); lru_.clear();\n    surplus_.clear();\n',
          '    clean_front_ = 0;\n    kv_ = kv;'),
    _edit('kv-cache-prefix-cpp-2',
          '    lru_.splice(lru_.end(), lru_, e.lru);\n    e.used_ns = now_ns;\n',
          '    lru_to_back(e);\n    e.used_ns = now_ns;\n',
          'lru_to_back(e);'),
    _edit('kv-cache-prefix-cpp-3',
          '                        int64_t n_tokens, const std::string& label, int32_t lora_slot) {\n',
          '                        int64_t n_tokens, const std::string& label, int32_t lora_slot,\n                        int64_t counted_tokens) {\n',
          '                        int64_t n_tokens, const std::string& label, int32_t lora_slot,'),
    _edit('kv-cache-prefix-cpp-4',
          '            lru_.push_back(h);\n            e.lru = std::prev(lru_.end());\n            e.in_lru = true;\n            tiers_->rebound(h, e.blocks, now, b);\n            continue;\n        }\n\n        Entry e;\n        if (!retain_entry(blocks, b, &e.blocks)) return RAD_E_STATE;\n        e.tokens.assign(tokens.begin() + b * block_size_,\n                        tokens.begin() + (b + 1) * block_size_);\n        e.used_ns = now;\n        lru_.push_back(h);\n        e.lru = std::prev(lru_.end());\n        e.in_lru = true;\n        auto ins = map_.emplace(h, std::move(e));\n        entries.push_back(&ins.first->second);\n        if (b > 0) {\n            Entry* p = entries[(size_t)b - 1];\n            if (p->n_children < 255) ++p->n_children;\n        }\n',
          '            lru_push(h, e);\n            tiers_->rebound(h, e.blocks, now, b);\n            continue;\n        }\n\n        Entry e;\n        if (!retain_entry(blocks, b, &e.blocks)) return RAD_E_STATE;\n        e.tokens.assign(tokens.begin() + b * block_size_,\n                        tokens.begin() + (b + 1) * block_size_);\n        e.used_ns = now;\n        entries.push_back(&bc_new_entry(hs, b, std::move(e), counted_tokens));\n',
          'entries.push_back(&bc_new_entry(hs, b, std::move(e), counted_tokens));'),
    _edit('kv-cache-prefix-cpp-import',
          '    for (size_t i = 0; i < at.size(); ++i) {\n        const int64_t b = at[i];\n        const std::vector<int32_t>& ids = blocks[i];\n        if (ids.empty()) continue;                      /* a job the transfer did not finish */\n        bool whole = b >= 0 && b < n_chain && ids.size() == entry_groups_.size();\n        for (size_t k = 0; whole && k < ids.size(); ++k) whole = ids[k] >= 0;\n        if (!whole || map_.find(hs[(size_t)b]) != map_.end()) { give_back(ids); continue; }\n        Entry e;\n        e.blocks = ids;\n        /* The reservation\'s reference becomes the cache\'s, as in rebind(). */\n        for (size_t k = 0; k < entry_groups_.size(); ++k)\n            kv_->cache_reserved_block(entry_groups_[k], ids[k]);\n        e.tokens.assign(tokens.begin() + b * block_size_, tokens.begin() + (b + 1) * block_size_);\n        e.used_ns = now;\n        lru_.push_back(hs[(size_t)b]);\n        e.lru = std::prev(lru_.end());\n        e.in_lru = true;\n        auto ins = map_.emplace(hs[(size_t)b], std::move(e));\n        made.push_back(&ins.first->second);\n        if (b > 0) {\n            auto p = map_.find(hs[(size_t)b - 1]);\n            if (p != map_.end() && p->second.n_children < 255) ++p->second.n_children;\n        }\n        ++took;\n    }\n',
          '    /* By rising block index, so a parent is indexed before its child, however the transfer ordered them. */\n    std::vector<size_t> order(at.size());\n    std::iota(order.begin(), order.end(), size_t{ 0 });\n    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return at[x] < at[y]; });\n    for (const size_t i : order) {\n        const int64_t b = at[i];\n        const std::vector<int32_t>& ids = blocks[i];\n        if (ids.empty()) continue;                      /* a job the transfer did not finish */\n        bool whole = b >= 0 && b < n_chain && ids.size() == entry_groups_.size();\n        for (size_t k = 0; whole && k < ids.size(); ++k) whole = ids[k] >= 0;\n        /* Without its parent no lookup could reach it (prefix closure). */\n        if (!whole || map_.find(hs[(size_t)b]) != map_.end() || (b > 0 && map_.find(hs[(size_t)b - 1]) == map_.end())) {\n            give_back(ids);\n            continue;\n        }\n        Entry e;\n        e.blocks = ids;\n        /* The reservation\'s reference becomes the cache\'s, as in rebind(). */\n        for (size_t k = 0; k < entry_groups_.size(); ++k)\n            kv_->cache_reserved_block(entry_groups_[k], ids[k]);\n        e.tokens.assign(tokens.begin() + b * block_size_, tokens.begin() + (b + 1) * block_size_);\n        e.used_ns = now;\n        /* An import is not a reuse. */\n        made.push_back(&bc_new_entry(hs, b, std::move(e), (int64_t)tokens.size()));\n        ++took;\n    }\n',
          '    /* By rising block index, so a parent is indexed before its child, however the transfer ordered them. */'),
    Edit(id='kv-cache-prefix-cpp-6', anchor=re.escape('            ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropDead];\n            if (e.in_lru) {\n                lru_.erase(e.lru);\n                e.in_lru = false;\n                release_blocks(e);\n            }\n            tiers_->forget(h);\n            map_.erase(it);\n            ++gone;\n'), mode='replace_all', expect_matches=2, max_span_lines=10,
         text='            ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropDead];\n            /* BigCherry RSC30: removing an entry takes its subtree (prefix closure). */\n            int64_t ck = 0;\n            gone += remove_subtree(h, nullptr, &ck);\n            ck_gone += ck;\n',
         guard=re.escape('gone += remove_subtree(h, nullptr, &ck);'),
         rationale='both of the dead sweep\'s removal sites go through the subtree removal'),
    _edit('kv-cache-prefix-cpp-6b',
          '    auto entry_pinned = [&](const BlockHash& h, const Entry& e) -> bool {\n        return held_.count(h) > 0 || handed(h) || reserved(h) ||\n               (e.in_lru && shared_with_live(e)) ||\n               (!e.in_lru && !tiers_->resident_off_device(h));\n    };\n',
          '    /* BigCherry RSC30: removing an entry would take its subtree, so one with something in use below it stays. */\n    ++prot_epoch_;\n    auto entry_pinned = [&](const BlockHash& h, const Entry& e) -> bool {\n        return held_.count(h) > 0 || handed(h) || reserved(h) ||\n               (e.in_lru && shared_with_live(e)) ||\n               (!e.in_lru && !tiers_->resident_off_device(h)) || descendant_protected(h);\n    };\n',
          'one with something in use below it stays.'),
    _edit('kv-cache-prefix-cpp-7',
          '        e.used_ns = rad_mono_ns();\n        lru_.push_back(key);\n        e.lru = std::prev(lru_.end());\n        e.in_lru = true;\n',
          '        e.used_ns = rad_mono_ns();\n        lru_push(key, e);\n',
          '        e.used_ns = rad_mono_ns();\n        lru_push(key, e);'),
    _edit('kv-cache-prefix-cpp-11',
          '    auto existing = ck_by_prefix_.find(prefix);\n',
          '    auto existing = ck_by_prefix_.find(prefix);\n    /* A dead one still has its slot until the step ends; the key gets no snapshot until then. */\n    if (existing != ck_by_prefix_.end() && existing->second.dead) {\n        ++stats_.ckpt_refused;\n        return RAD_E_FULL;\n    }\n',
          '    /* A dead one still has its slot until the step ends; the key gets no snapshot until then. */'),
    _edit('kv-cache-prefix-cpp-12',
          '    /* One that lost its slot since the reservation holds nothing to serve. */\n    if (it->second.slot < 0) return;\n',
          '    /* One that lost its slot since the reservation holds nothing to serve, and one whose prefix left the index\n     * since holds state for an entry no lookup can reach. */\n    if (it->second.slot < 0 || it->second.dead) return;\n',
          '    /* One that lost its slot since the reservation holds nothing to serve, and one whose prefix left the index'),
    _edit('kv-cache-prefix-cpp-13',
          '        if (it == map_.end()) { lru_.pop_front(); continue; }\n        Entry& e = it->second;\n        if (e.used_ns >= cutoff) break;\n        if (keep_last_cache(h)) {\n            if (stopped) *stopped = true;\n            stats_.expired += n;\n            if (n > 0) dead_pending_ = true;\n            return n;\n        }\n        lru_.pop_front();\n        e.in_lru = false;\n        release_blocks(e);\n        /* The host copy goes with it: an expired entry is not demoted. */\n        if (tiers_) tiers_->forget(h);\n        map_.erase(it);\n        ++stats_.drop[kDropVram][kDropTtl];\n        ++n;\n    }\n\n    /* ---- only in host memory: the tiers keep these in clock order too. */\n    if (tiers_) {\n        std::vector<BlockHash> keys;\n        tiers_->expired(cutoff, (size_t)-1, &keys);\n        for (const BlockHash& h : keys) {\n            auto it = map_.find(h);\n            if (it == map_.end() || it->second.in_lru) { tiers_->forget(h); continue; }\n            if (keep_last_cache(h)) {\n                if (stopped) *stopped = true;\n                stats_.expired += n;\n                if (n > 0) dead_pending_ = true;\n                return n;\n            }\n            tiers_->forget(h);\n            map_.erase(it);\n            ++stats_.drop[kDropHost][kDropTtl];\n            ++n;\n',
          '        if (it == map_.end()) {\n            if (cursor_ == lru_.begin()) ++cursor_;\n            lru_.pop_front();\n            continue;\n        }\n        Entry& e = it->second;\n        if (e.used_ns >= cutoff) break;\n        if (keep_last_cache(h)) {\n            if (stopped) *stopped = true;\n            stats_.expired += n;\n            if (n > 0) dead_pending_ = true;\n            return n;\n        }\n        /* The host copy goes with it, and its subtree: an expired entry is not demoted. */\n        int64_t ck = 0;\n        n += remove_subtree(h, nullptr, &ck);\n        ++stats_.drop[kDropVram][kDropTtl];\n        stats_.ckpt_expired += ck;\n    }\n\n    /* ---- only in host memory: the tiers keep these in clock order too. */\n    if (tiers_) {\n        std::vector<BlockHash> keys;\n        tiers_->expired(cutoff, (size_t)-1, &keys);\n        for (const BlockHash& h : keys) {\n            auto it = map_.find(h);\n            if (it == map_.end()) {\n                tiers_->forget(h);\n                continue;\n            }\n            if (it->second.in_lru) {\n                tiers_->forget(h);\n                continue;\n            }\n            if (keep_last_cache(h)) {\n                if (stopped) *stopped = true;\n                stats_.expired += n;\n                if (n > 0) dead_pending_ = true;\n                return n;\n            }\n            int64_t ck = 0;\n            n += remove_subtree(h, nullptr, &ck);\n            ++stats_.drop[kDropHost][kDropTtl];\n            stats_.ckpt_expired += ck;\n',
          '            if (cursor_ == lru_.begin()) ++cursor_;'),
    _edit('kv-cache-prefix-cpp-14',
          '        for (int64_t b = n - 1; b >= floor; --b) {\n            const BlockHash& h = row.chain[(size_t)b];\n            auto it = map_.find(h);\n            if (it != map_.end()) {\n                Entry& e = it->second;\n                /* A sequence reads it, or a waiting request restored it and holds it against\n                 * drop_clean: releasing would free nothing and lose the entry under them. Its\n                 * snapshot stays with it; that request most likely resumes from it. */\n                if ((e.in_lru && shared_with_live(e)) || held_.count(h) > 0) {\n                    ++out->kept_live;\n                    if (live_upto == 0) live_upto = b + 1;\n                    continue;\n                }\n                ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropRelease];\n                if (e.in_lru) {\n                    lru_.erase(e.lru);\n                    e.in_lru = false;\n                    release_blocks(e);\n                    out->device_bytes += entry_bytes;\n                }\n                /* The host copy goes with the entry (forget), so count it before. */\n                if (tiers_->resident_off_device(h) || tiers_->droppable(h))\n                    out->host_bytes += tiers_->entry_bytes();\n                tiers_->forget(h);\n                map_.erase(it);\n                ++out->entries;\n',
          '        ++prot_epoch_;\n        for (int64_t b = n - 1; b >= floor; --b) {\n            const BlockHash& h = row.chain[(size_t)b];\n            auto it = map_.find(h);\n            if (it != map_.end()) {\n                Entry& e = it->second;\n                /* A sequence reads it, or a waiting request restored it and holds it against\n                 * drop_clean: releasing would free nothing and lose the entry under them. Its\n                 * snapshot stays with it; that request most likely resumes from it. Removing an\n                 * ancestor would take it along (prefix closure), so the rest of the chain stays\n                 * too, as it does for a branch hanging from here that something protects. */\n                if (held_.count(h) > 0 || (e.in_lru && shared_with_live(e)) || descendant_protected(h)) {\n                    ++out->kept_live;\n                    live_upto = b + 1;\n                    break;\n                }\n                ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropRelease];\n                int64_t freed = 0, ck = 0, host = 0;\n                out->entries += remove_subtree(h, &freed, &ck, &host);\n                out->device_bytes += freed * entry_bytes;\n                out->host_bytes += host * tiers_->entry_bytes();\n                out->snapshots += ck;\n',
          '                 * snapshot stays with it; that request most likely resumes from it. Removing an'),
    _edit('kv-cache-prefix-cpp-15',
          'void PrefixCache::drop_offdevice(const BlockHash& key) {\n',
          "void PrefixCache::drop_offdevice(const BlockHash& key) {\n    return bc_drop_offdevice(key);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          "    return bc_drop_offdevice(key);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it"),
    _edit('kv-cache-prefix-cpp-16',
          '    retire_doomed();\n',
          '    /* Snapshots whose prefix entry was removed while a pass read or wrote them: free to retire now, unless the key\n     * was published again (its snapshot belongs to the new entry). */\n    for (const BlockHash& k : ck_orphans_) {\n        auto ck = ck_by_prefix_.find(k);\n        if (ck == ck_by_prefix_.end() || !ck->second.dead) continue;\n        const uint64_t session = ck->second.session;\n        retire_ckpt(ck);\n        unindex_ckpt(session, k);\n        ++stats_.ckpt_dead;\n    }\n    ck_orphans_.clear();\n    retire_doomed();\n',
          '    /* Snapshots whose prefix entry was removed while a pass read or wrote them: free to retire now, unless the key'),
    _edit('kv-cache-prefix-cpp-17',
          'int64_t PrefixCache::evict_lru(int64_t n) {\n',
          "int64_t PrefixCache::evict_lru(int64_t n) {\n    return bc_evict_lru(n);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          "    return bc_evict_lru(n);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it"),
    _edit('kv-cache-prefix-cpp-18',
          'int64_t PrefixCache::trim_sparing(int64_t n_entries,\n                                  const std::unordered_set<BlockHash, BlockHashHash>* spare,\n                                  bool lossless) {\n',
          "int64_t PrefixCache::trim_sparing(int64_t n_entries,\n                                  const std::unordered_set<BlockHash, BlockHashHash>* spare,\n                                  bool lossless) {\n    return bc_trim_sparing(n_entries, spare, lossless ? bc::kv_cache::ReclaimReason::Restore\n                                                      : bc::kv_cache::ReclaimReason::Allocation);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          '    return bc_trim_sparing(n_entries, spare, lossless ? bc::kv_cache::ReclaimReason::Restore'),
    _edit('kv-cache-prefix-cpp-19',
          'int64_t PrefixCache::drop_clean(int64_t loan_goal) {\n',
          "int64_t PrefixCache::drop_clean(int64_t loan_goal) {\n    return bc_drop_clean(loan_goal);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          "    return bc_drop_clean(loan_goal);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it"),
    _edit('kv-cache-prefix-cpp-20',
          'int64_t PrefixCache::drop_stragglers(int64_t loan_goal, bool recheck) {\n',
          "int64_t PrefixCache::drop_stragglers(int64_t loan_goal, bool recheck) {\n    return bc_drop_stragglers(loan_goal, recheck);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          "    return bc_drop_stragglers(loan_goal, recheck);   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it"),
    _edit('kv-cache-prefix-cpp-21',
          'void PrefixCache::clear() {\n',
          "void PrefixCache::clear() {\n    return bc_clear();   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it\n",
          "    return bc_clear();   // BigCherry (RUM74): upstream's body below is not used; origins.toml watches it"),
))

CORE_SERVER_IFACE_H = FilePatch(path="core/server/iface.h", language="none", description="TierCounters.cache_method", edits=(
    _edit('kv-cache-iface-h-1',
          '        int64_t verify_checked = 0, verify_failed = 0;   /* BC_RSC26_TIER_VERIFY_IFACE: --kv-tier-verify */\n        /* The snapshot store, in host memory; it moves nothing. */\n        int64_t ck_bytes = 0;      /* one snapshot; 0 on a model with no recurrent state */\n        int64_t ck_slots = 0;\n        int64_t restores = 0, restore_ns = 0, flushes = 0, flush_ns = 0;   /* IdleTiers::Stats */\n',
          "        std::string cache_method;  /* the tier's cache method (--kv-cache-method); empty with no tier */\n        int64_t verify_checked = 0, verify_failed = 0;   /* BC_RSC26_TIER_VERIFY_IFACE: --kv-tier-verify */\n        /* The snapshot store, in host memory; it moves nothing. */\n        int64_t ck_bytes = 0;      /* one snapshot; 0 on a model with no recurrent state */\n        int64_t ck_slots = 0;\n        int64_t restores = 0, restore_ns = 0, flushes = 0, flush_ns = 0;   /* IdleTiers::Stats */\n        int64_t copy_batches = 0, copy_ns = 0, copy_ns_max = 0, copy_bytes = 0;   /* IdleTiers::Stats */\n        int64_t paced = 0;                                                         /* IdleTiers::Stats */\n        int64_t issued_idle = 0, issued_prefill = 0, issued_decode = 0, issued_unknown = 0, issued_flush = 0;\n        int64_t front_clean = 0, front_unclean = 0;\n",
          "        std::string cache_method;  /* the tier's cache method (--kv-cache-method); empty with no tier */"),
))

CORE_SERVER_ADAPTERS_H = FilePatch(path="core/server/bridges.h", language="none", description="the tier's method name in the counters", edits=(
    _edit('kv-cache-adapters-h-1',
          '        c.held_back = s.held_back;\n        c.rebind_lost = s.rebind_lost;   /* BC_RSC26_REBIND_LOST_ADAPTER */\n        c.verify_checked = s.verify_checked; c.verify_failed = s.verify_failed;   /* BC_RSC26_TIER_VERIFY_ADAPTER */\n        c.host_bytes = s.host_bytes;\n        c.restores = s.restores; c.restore_ns = s.restore_ns;\n        c.flushes = s.flushes; c.flush_ns = s.flush_ns;\n',
          '        if (tiers_->host_on()) c.cache_method = tiers_->method().name();\n        c.held_back = s.held_back;\n        c.rebind_lost = s.rebind_lost;   /* BC_RSC26_REBIND_LOST_ADAPTER */\n        c.verify_checked = s.verify_checked; c.verify_failed = s.verify_failed;   /* BC_RSC26_TIER_VERIFY_ADAPTER */\n        c.host_bytes = s.host_bytes;\n        c.restores = s.restores; c.restore_ns = s.restore_ns;\n        c.flushes = s.flushes; c.flush_ns = s.flush_ns;\n        c.copy_batches = s.copy_batches; c.copy_ns = s.copy_ns; c.copy_ns_max = s.copy_ns_max;\n        c.copy_bytes = s.copy_bytes; c.front_clean = s.front_clean; c.front_unclean = s.front_unclean;\n        c.paced = s.paced;\n        c.issued_idle = s.issued[0]; c.issued_prefill = s.issued[1]; c.issued_decode = s.issued[2];\n        c.issued_unknown = s.issued[3]; c.issued_flush = s.issued[4];\n',
          '        if (tiers_->host_on()) c.cache_method = tiers_->method().name();'),
))

CORE_SERVER_DASHBOARD_CPP = FilePatch(path="core/server/dashboard.cpp", language="none", description="/sessions cache_method, copy batches and front reclaims", edits=(
    _edit('kv-cache-dashboard-cpp-1',
          '    o["moved"] = { { "to_host", c.to_host }, { "dropped", c.dropped },\n                   { "promoted", c.promoted }, { "host_drops", c.host_drops },\n                   { "held_back", c.held_back },\n',
          '    o["cache_method"] = c.cache_method;\n    o["moved"] = { { "to_host", c.to_host }, { "dropped", c.dropped },\n                   { "promoted", c.promoted }, { "host_drops", c.host_drops },\n                   { "held_back", c.held_back },\n                   { "copy_batches", c.copy_batches }, { "copy_ms", (double)c.copy_ns / 1e6 },\n                   { "copy_ms_max", (double)c.copy_ns_max / 1e6 }, { "copy_bytes", c.copy_bytes },\n                   { "paced", c.paced },\n                   { "issued_entries", { { "idle", c.issued_idle }, { "prefill", c.issued_prefill },\n                                         { "decode", c.issued_decode }, { "unknown", c.issued_unknown },\n                                         { "flush", c.issued_flush } } },\n                   { "front_clean", c.front_clean }, { "front_unclean", c.front_unclean },\n',
          '    o["cache_method"] = c.cache_method;'),
))

PATCHES = (CORE_CMAKELISTS_TXT, TESTS_CMAKELISTS_TXT, TESTS_CONFIG_TEST_CPP, TESTS_SCHED_FAKES_H, TESTS_SCHED_TEST_CPP, TESTS_MEM_TEST_CPP, CORE_RAD_CORE_H, CORE_CONFIG_CPP, CORE_ENGINE_BRINGUP_CPP, CORE_ENGINE_CPP, CORE_ENGINE_PRIV_H, CORE_SCHED_MEM_IFACE_H, CORE_SCHED_SCHEDULER_H, CORE_SCHED_SCHEDULER_CPP, CORE_MEM_KVTIER_H, CORE_MEM_KVTIER_CPP, CORE_MEM_PREFIX_H, CORE_MEM_PREFIX_CPP, CORE_SERVER_IFACE_H, CORE_SERVER_ADAPTERS_H, CORE_SERVER_DASHBOARD_CPP)
