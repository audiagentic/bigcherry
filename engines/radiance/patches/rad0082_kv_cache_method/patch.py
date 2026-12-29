"""RSC30 slice 1: the host KV tier's policy is a cache method (BigCherry's components/kv-cache); the engine keeps the
mechanism and checks every decision. The selectable method copy-all is the behaviour the tier had, which the component's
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
    Edit(id="kv-cache-cmakelists-txt-tests-1", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='if(TARGET bc_kv_cache_trace_test)\n  add_test(NAME bc_kv_cache_trace_test COMMAND bc_kv_cache_trace_test)\n  set_tests_properties(bc_kv_cache_trace_test PROPERTIES ENVIRONMENT "ROCR_VISIBLE_DEVICES=-1")\nendif()\nif(TARGET bc_kv_cache_contract_test)\n  add_test(NAME bc_kv_cache_contract_test COMMAND bc_kv_cache_contract_test)\n  set_tests_properties(bc_kv_cache_contract_test PROPERTIES ENVIRONMENT "ROCR_VISIBLE_DEVICES=-1")\nendif()\n',
         guard=re.escape('if(TARGET bc_kv_cache_trace_test)'),
         rationale="registered at the end, so no upstream change can move it"),
))

TESTS_CONFIG_TEST_CPP = FilePatch(path="tests/config_test.cpp", language="none", description="the cache-method option has a legal value in the exhaustive config test", edits=(
    Edit(id="rad0082-options",
         anchor=re.escape("const std::map<std::string, std::vector<std::string>> v = {\n"),
         mode="insert_after", text='#include "bc_rad0082_options.inc"\n', guard=re.escape('#include "bc_rad0082_options.inc"'),
         expect_matches=1, max_span_lines=2,
         rationale="our option values come first in the table, from our own file"),
))

TESTS_SCHED_FAKES_H = FilePatch(path="tests/sched_fakes.h", language="none", description="the fake prefix cache records the adopted ranges it is asked to count; adoption can be made to fail", edits=(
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
    Edit(id="kv-cache-sched-test-cpp-tests-1", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='#include "tests/cache_reuse_sched_test.inc"\n', guard=re.escape('#include "tests/cache_reuse_sched_test.inc"'),
         rationale="cache reuse tests: one line at the end, so no upstream change can move it"),
    Edit(id="kv-cache-sched-test-cpp-tests-2", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='#include "tests/next_step_sched_test.inc"\n', guard=re.escape('#include "tests/next_step_sched_test.inc"'),
         rationale="next-step tests: one line at the end, so no upstream change can move it"),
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
    _edit("kv-cache-mem-test-cpp-tests-3", '    CHECK_EQ(y.f.pc.sweep_dead(), 0);\n    CHECK_EQ(y.f.pc.size(), 19ll);\n}\n', '    y.f.pc.settle();\n    CHECK_EQ(y.f.pc.sweep_dead(), 0);\n    CHECK_EQ(y.f.pc.size(), 19ll);\n}\n', "y.f.pc.settle();\n    CHECK_EQ(y.f.pc.sweep_dead(), 0);"),
    _edit('kv-cache-mem-test-settle-sweep-1a',
          '    x.f.kv.free_sequence(1);\n    x.f.pc.drop_offdevice(chain_of(a)[7]);             /* interior gap at block 7 */\n    CHECK_EQ(x.f.pc.size(), 19ll);\n\n    /* Blocks 8..19 (12 unreachable past gap) + blocks 5..6 (2 past resume=5) = 14 reclaimed. */\n    CHECK_EQ(x.f.pc.sweep_dead(), 14);\n',
          '    x.f.kv.free_sequence(1);\n    const int64_t free_before = x.f.kv.spare_tokens();\n    x.f.pc.drop_offdevice(chain_of(a)[7]);             /* interior gap at block 7 */\n    CHECK_EQ(x.f.pc.size(), 20ll);                     /* recorded; settle() removes */\n    /* Block 7 takes everything chained after it (13 entries) and the two deepest snapshots. */\n    CHECK_EQ(x.f.pc.settle(), 13);\n    CHECK_EQ(x.f.pc.size(), 7ll);\n\n    /* Blocks 5..6 are past resume=5. */\n    CHECK_EQ(x.f.pc.sweep_dead(), 2);\n',
          '    /* Block 7 takes everything chained after it (13 entries) and the two deepest snapshots. */'),
    _edit('kv-cache-mem-test-settle-sweep-1b',
          '    CHECK_EQ(x.f.pc.stats().drop[kDropVram][kDropDead], 14ll);\n',
          '    CHECK_EQ(x.f.pc.stats().drop[kDropVram][kDropDead], 2ll);\n    CHECK(x.f.kv.spare_tokens() > free_before);\n',
          '    CHECK(x.f.kv.spare_tokens() > free_before);'),
    Edit(id="kv-cache-mem-test-settle-sweep-2", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='#include "tests/prefix_closure_mem_test.inc"\n', guard=re.escape('#include "tests/prefix_closure_mem_test.inc"'),
         rationale="prefix closure tests: one line at the end, so no upstream change can move it"),
    Edit(id="kv-cache-mem-test-snapshot-include", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='#include "tests/snapshot_mem_test.inc"\n', guard=re.escape('#include "tests/snapshot_mem_test.inc"'),
         rationale="snapshot tests: one line at the end, so no upstream change can move it"),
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
    _edit('kv-cache-save-config',
          '    std::string prefix_cache_save;\n',
          '    std::string prefix_cache_save;\n    std::string save_ram, save_disk, save_progress;\n    uint64_t save_shm_reserve = 0;\n',
          '    std::string save_ram, save_disk, save_progress;'),
    _edit('kv-cache-rad-core-h-1',
          '    int32_t              n_cached = 0;        /* of those, how many came from the prefix cache */\n',
          '    int32_t              n_cached = 0;        /* of those, how many came from the prefix cache */\n    /* The tokens, from the start, whose cache entries this request has published or counted as reused; a\n     * preemption keeps it, so the recompute counts neither again. */\n    int32_t              cache_counted = 0;\n',
          '    /* The tokens, from the start, whose cache entries this request has published or counted as reused; a'),
    _edit('kv-cache-rad-core-h-2',
          '    /* BC_RSC26_TIER_VERIFY_CONFIG: --kv-tier-verify. 0 off, 1 every host-tier entry, n one host slot in n. */\n',
          "    /* BC_RSC26_TIER_VERIFY_CONFIG: --kv-tier-verify. 0 off, 1 every host-tier entry, n one host slot in n. */\n    std::string overlap_size;\n    std::string kv_cache_method;              /* the host tier's cache method; empty is the default */\n",
          "    std::string kv_cache_method;              /* the host tier's cache method; empty is the default */"),
))

CORE_CONFIG_CPP = FilePatch(path="core/config.cpp", language="none", description="--kv-cache-method: parse, refuse unknown names, explain, help", edits=(
    _edit('kv-cache-config-cpp-1',
          ' */\n#include "rad_core.h"\n',
          ' */\n#include "cache_method.h"\n#include "rad_core.h"\n',
          '#include "cache_method.h"'),
    _edit('kv-cache-size-method',
          '    if (c->radiance_home.empty()) {\n',
          '    if (!c->overlap_size.empty() && !c->kv_cache_method.empty() && c->kv_cache_method != "overlap") {\n'
          '        RAD_ERR("--overlap-size requires --kv-cache-method overlap");\n'
          '        return RAD_E_INVAL;\n    }\n    if (c->radiance_home.empty()) {\n',
          '--overlap-size requires --kv-cache-method overlap'),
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
         text=('        opt_custom("--overlap-size", "SIZE",\n'
               '                "overlap window: auto, reserve, responsive, all, Nx reserve, N% kv or NMiB",\n'
               '                [](const char*, const char* v, Config* c, ParseCtx*) {\n'
               '                    if (!bc::kv_cache::Window{}.parse(v)) {\n'
               '                        RAD_ERR("invalid --overlap-size value: %s", v);\n'
               '                        return false;\n'
               '                    }\n'
               '                    c->overlap_size = v;\n'
               '                    return true;\n'
               '                },\n'
               '                [](const Config& c) { return c.overlap_size.empty() ? std::string("auto") : c.overlap_size; }),\n'
               '        opt_custom("--kv-cache-method", "NAME",\n'
               '                "which entries the host KV tier copies and gives up, and which\\n"\n'
               '                "                                    leave VRAM: overlap (default) or copy-all",\n'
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
    _edit('kv-cache-window-init',
          '            ranks_[0]->prefix.set_tiers(&T);\n',
          '            ranks_[0]->prefix.set_tiers(&T);\n'
          '            ranks_[0]->prefix.configure_window(T, window, least);\n',
          'prefix.configure_window(T, window, least)'),
    _edit('kv-cache-engine-bringup-cpp-1',
          '            tc.block_tokens    = ranks_[0]->prefix.block_size();\n',
          '            tc.block_tokens    = ranks_[0]->prefix.block_size();\n            bc::kv_cache::Window window;\n            if (!cfg_.overlap_size.empty() && !window.parse(cfg_.overlap_size)) return RAD_E_INVAL;\n            tc.method = window.method(cfg_.kv_cache_method);\n',
          '            bc::kv_cache::Window window;\n            if (!cfg_.overlap_size.empty() && !window.parse(cfg_.overlap_size)) return RAD_E_INVAL;\n            tc.method = window.method(cfg_.kv_cache_method);'),
))

CORE_ENGINE_CPP = FilePatch(path="core/engine.cpp", language="none", description="the victim plan asks the cache method under the scheduler lock; tier drops are settled after a capacity pass and after a restore's rebinds; a failed rebind leaves the index through the cache", edits=(
    _edit('kv-cache-save-include',
          '#include "engine_priv.h"\n',
          '#include "engine_priv.h"\n#include "save_view.h"\n',
          '#include "save_view.h"'),
    _edit('kv-cache-save-outcome',
          'void Engine::prefix_file_save() {\n    if (cfg_.prefix_cache_save.empty() || ranks_.empty()) return;',
          'void Engine::prefix_file_save() {\n    if (cfg_.prefix_cache_save.empty()) return;\n    bc::kv_cache::ShutdownResult shutdown_result{cfg_.save_progress};\n    if (ranks_.empty()) return;',
          'bc::kv_cache::ShutdownResult shutdown_result'),
    _edit('kv-cache-save-stop',
          '    /* flush_copies lands at most 64 batches a call. */\n    while (((pump_ && !pump_->copy.empty()) || ranks_[0]->tiers.writeback_waiting()) &&\n           flush_copies()) {}\n    PrefixCache::FileStats st;\n    const int rc = ranks_[0]->prefix.save(cfg_.prefix_cache_save, id, ck_store_.mem_arena(), &st);',
          '#include "engine/save_shutdown.inc"',
          '#include "engine/save_shutdown.inc"'),
    _edit('kv-cache-save-admin',
          '        rc = PrefixCache::write_save(target, snap, &st);',
          '        bc::kv_cache::SaveFile file(cfg_, snap, snap.ents.size(), false);\n        rc = file.write(&st);\n        if (rc == RAD_OK) target = file.path;',
          'bc::kv_cache::SaveFile file(cfg_, snap'),
    _edit('kv-cache-save-target',
          '    const std::string& target = cfg_.prefix_cache_save;',
          '    std::string target = cfg_.prefix_cache_save;',
          '    std::string target = cfg_.prefix_cache_save;'),
    _edit('kv-cache-save-result',
          'note_prefix_file("saved", cfg_.prefix_cache_save, st, ranks_[0]->prefix.block_size(), t0);',
          'note_prefix_file("saved", file.path, st, ranks_[0]->prefix.block_size(), t0);',
          'note_prefix_file("saved", file.path'),
    _edit('kv-cache-reclaim-wait',
          '        b->flush_fn = [this]() -> bool { return flush_copies(); };\n',
          '        b->flush_fn = [this]() -> bool {\n'
          '            const auto start = rad_mono_ns();\n'
          '            const bool landed = flush_copies();\n'
          '            if (landed) ranks_[0]->tiers.note_reclaim_wait(rad_mono_ns() - start);\n'
          '            return landed;\n'
          '        };\n',
          'tiers.note_reclaim_wait(rad_mono_ns() - start)'),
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
          '            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0)\n',
          '            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0) {\n                /* The streams could not be fenced: the engine is failing. What the reports dropped still leaves\n                 * the index before anything looks it up again. */\n                (void)pc.settle();\n',
          '            if (report_tier_jobs(jobs, ok, rad_mono_ns()) < 0) {\n                /* The streams could not be fenced: the engine is failing. What the reports dropped still leaves\n                 * the index before anything looks it up again. */\n                (void)pc.settle();'),
    _edit('kv-cache-engine-cpp-5-part2',
          '                return RestoreResult::Cut;\n            /* Rebind every entry that came back, not only the leading run: the tiers already\n',
          '                return RestoreResult::Cut;\n            }\n            /* Rebind every entry that came back, not only the leading run: the tiers already\n',
          '                return RestoreResult::Cut;\n            }\n            /* Rebind every entry that came back, not only the leading run: the tiers already'),
    _edit('kv-cache-engine-cpp-5-part3',
          '                    ranks_[0]->tiers.forget(j.key);\n',
          '                    /* Out of the index with its subtree at the settle below, as a failed promotion is. */\n                    pc.abandon(j.key);\n',
          '                    /* Out of the index with its subtree at the settle below, as a failed promotion is. */\n                    pc.abandon(j.key);'),
    _edit('kv-cache-engine-cpp-5-part4',
          '                    ranks_[0]->tiers.note_rebind_lost();\n                    res = RestoreResult::Cut;\n                }\n',
          "                    ranks_[0]->tiers.note_rebind_lost();\n                    res = RestoreResult::Cut;\n                }\n            }\n            /* An entry whose promotion failed leaves the index with its subtree, after the rebinds: a descendant\n             * that came back is the cache's by now and is released once, by the cache. Only what is still indexed\n             * counts as restored. */\n            if (pc.settle() > 0) {\n                res = RestoreResult::Cut;\n                std::vector<size_t> kept;\n                for (const size_t i : back)\n                    if (pc.indexed(jobs[i].key)) kept.push_back(i);\n                back.swap(kept);\n",
          "                    ranks_[0]->tiers.note_rebind_lost();\n                    res = RestoreResult::Cut;\n                }\n            }\n            /* An entry whose promotion failed leaves the index with its subtree, after the rebinds: a descendant\n             * that came back is the cache's by now and is released once, by the cache. Only what is still indexed\n             * counts as restored. */\n            if (pc.settle() > 0) {\n                res = RestoreResult::Cut;\n                std::vector<size_t> kept;\n                for (const size_t i : back)\n                    if (pc.indexed(jobs[i].key)) kept.push_back(i);\n                back.swap(kept);"),
    _edit('kv-cache-save-progress',
          '        P.copy.clear();\n        landed = landed || good;',
          '        if (P.saving && good) bc::kv_cache::copy_progress(cfg_.save_progress, P.copy.size());\n        P.copy.clear();\n        landed = landed || good;',
          'bc::kv_cache::copy_progress(cfg_.save_progress'),
    _edit('kv-cache-engine-cpp-save-plan',
          "            if (!lead.prefix.writeback_waiting()) break;\n            lead.prefix.plan_writeback(P.max_copy, &P.copy);\n",
          "            if (P.saving) {   /* BC_RSC38_SAVE_DRAIN */\n                lead.prefix.plan_save_copies(P.max_copy, &P.copy);\n            } else {\n                if (!lead.prefix.writeback_waiting()) break;\n                lead.prefix.plan_writeback(P.max_copy, &P.copy);\n            }\n",
          "BC_RSC38_SAVE_DRAIN"),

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
          '    virtual int64_t trim(int64_t n_entries) = 0;\n    /* The free blocks the scheduler keeps in reserve for a cached group (trim_prefix_cache): the near-term demand a\n     * cache method may want copied ahead. */\n    virtual void note_reserve(int32_t /*group*/, int64_t /*blocks*/) {}\n',
          '    /* The free blocks the scheduler keeps in reserve for a cached group (trim_prefix_cache): the near-term demand a'),
    _edit('kv-cache-mem-iface-h-3',
          '        if (k < need && flush_fn && flush_fn()) (void)m->trim_for(r.prompt, mm_, need - k);\n',
          '        if (k < need && flush_for(need - k, true)) (void)m->trim_for(r.prompt, mm_, need - k);\n',
          '        if (k < need && flush_for(need - k, true)) (void)m->trim_for(r.prompt, mm_, need - k);'),
    _edit('kv-cache-mem-iface-h-3-part2',
          '    void retire_ckpt_slot(int32_t slot) override { m->retire_ckpt_slot(slot); }\n',
          "    void note_adopted(const Request& r) override {\n        media_keys(r, &mm_, salt_id);\n        m->note_adopted(sequence_tokens(r), mm_, r.cache_counted, r.n_cached);\n    }\n    /* prompt ++ output: after a preemption the recompute's hit reaches into the output. */\n    static std::vector<int32_t> sequence_tokens(const Request& r) {\n        std::vector<int32_t> toks;\n        toks.reserve(r.prompt.size() + r.output.size());\n        toks.insert(toks.end(), r.prompt.begin(), r.prompt.end());\n        toks.insert(toks.end(), r.output.begin(), r.output.end());\n        return toks;\n    }\n",
          "    void note_adopted(const Request& r) override {\n        media_keys(r, &mm_, salt_id);\n        m->note_adopted(sequence_tokens(r), mm_, r.cache_counted, r.n_cached);\n    }\n    /* prompt ++ output: after a preemption the recompute's hit reaches into the output. */\n    static std::vector<int32_t> sequence_tokens(const Request& r) {\n        std::vector<int32_t> toks;\n        toks.reserve(r.prompt.size() + r.output.size());\n        toks.insert(toks.end(), r.prompt.begin(), r.prompt.end());\n        toks.insert(toks.end(), r.output.begin(), r.output.end());\n        return toks;\n    }"),
    _edit('kv-cache-mem-iface-h-3-part3',
          '               int64_t n_tokens) override {\n        std::vector<int32_t> toks;\n        toks.reserve(r.prompt.size() + r.output.size());\n        toks.insert(toks.end(), r.prompt.begin(), r.prompt.end());\n        toks.insert(toks.end(), r.output.begin(), r.output.end());\n',
          '               int64_t n_tokens) override {\n        const std::vector<int32_t> toks = sequence_tokens(r);\n',
          '               int64_t n_tokens) override {\n        const std::vector<int32_t> toks = sequence_tokens(r);'),
    _edit('kv-cache-mem-iface-h-3-part4',
          '        return m->insert(r.id, toks, mm_, blocks, n_tokens, r.session_label, r.lora_slot);\n',
          '        return m->insert(r.id, toks, mm_, blocks, n_tokens, r.session_label, r.lora_slot, r.cache_counted);\n',
          '        return m->insert(r.id, toks, mm_, blocks, n_tokens, r.session_label, r.lora_slot, r.cache_counted);'),
    _edit('kv-cache-mem-iface-h-3-part5',
          '    std::function<bool()> flush_fn;\n',
          '    std::function<bool()> flush_fn;\n    /* flush_fn for `need` entries of room (PrefixCache::set_demand). */\n    bool flush_for(int64_t need, bool restore) {\n        if (!flush_fn) return false;\n        m->set_demand(need, restore);\n        struct End {\n            decltype(m) cache;\n            ~End() { cache->set_demand(0, false); }\n        } end{ m };\n        return flush_fn();\n    }\n',
          '    std::function<bool()> flush_fn;\n    /* flush_fn for `need` entries of room (PrefixCache::set_demand). */\n    bool flush_for(int64_t need, bool restore) {\n        if (!flush_fn) return false;\n        m->set_demand(need, restore);\n        struct End {\n            decltype(m) cache;\n            ~End() { cache->set_demand(0, false); }\n        } end{ m };\n        return flush_fn();\n    }'),
    _edit('kv-cache-mem-iface-h-3-part6',
          '        if (k < n && flush_fn && flush_fn()) k += m->trim(n - k);\n',
          '        if (k < n && flush_for(n - k, false)) k += m->trim(n - k);\n',
          '        if (k < n && flush_for(n - k, false)) k += m->trim(n - k);'),
    _edit('kv-cache-mem-iface-h-4',
          '    int64_t trim(int64_t n) override { return m->trim(n); }\n',
          '    int64_t trim(int64_t n) override { return m->trim(n); }\n    void note_reserve(int32_t group, int64_t blocks) override { m->note_reserve(group, blocks); }\n',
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
          '    SchedMetrics         observed_metrics() const;\n    /* What the step a tier copy planned now runs beside will carry, as step() would plan it (NextStep). The\n     * caller holds hold(), so that the answer and the plan made from it see the same queues. */\n    NextStep             next_step_held() const;\n    int64_t prefill_copy_limit_held(int64_t beside, int64_t capacity, int64_t entry_tokens) const;\n    NextStep             next_step() const {\n        std::lock_guard<std::mutex> lk(mu_);\n        return next_step_held();\n    }\n',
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
          '            if (rc >= 0) s.req->cache_counted = std::max(s.req->cache_counted, s.req->n_computed);\n            if (rc < 0)\n                RAD_DEBUG("prefix cache: request %llu not published: %s",\n                          (unsigned long long)s.req->id, rad_strerror(rc));\n            trim_prefix_cache(rc >= 0 ? s.req.get() : nullptr, rc >= 0 ? n_pub : 0);\n            return rc >= 0;\n        }\n    }\n    return false;\n',
          '            if (rc >= 0) s.req->cache_counted = std::max(s.req->cache_counted, s.req->n_computed);'),
    _edit('kv-cache-scheduler-cpp-3',
          '\n    if (s.card < 0) { s.card = free_cards_.back(); free_cards_.pop_back(); }\n',
          '\n    /* What this admission adopted counts as reused here, where no refusal can give the hit back. */\n    if (cfg_.prefix_cache && pc_ && r.n_cached > r.cache_counted) {\n        pc_->note_adopted(r);\n        r.cache_counted = r.n_cached;\n    }\n\n    if (s.card < 0) { s.card = free_cards_.back(); free_cards_.pop_back(); }\n',
          '    /* What this admission adopted counts as reused here, where no refusal can give the hit back. */'),
))

CORE_MEM_KVTIER_H = FilePatch(path="core/mem/kvtier.h", language="none", description="the tier holds a cache method; a source sink for write-backs forgotten while out", edits=(
    _edit('kv-cache-kvtier-h-1',
          ' *                                        +------------(a hit restores)------+\n *\n',
          ' *                                        +------------(a hit restores)------+\n *\n * With BigCherry the cache method decides which copies to keep (components/kv-cache).\n',
          ' *                                        +------------(a hit restores)------+\n *\n * With BigCherry the cache method decides which copies to keep (components/kv-cache).'),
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
          '     * Up to `max_entries` records waiting for a host copy, oldest first, as WriteBack jobs with\n     * host slots allocated. Blocks only: snapshots are already in host memory.\n',
          '     * Records waiting for a host copy, oldest first, are put to the cache method, at most\n     * `max_entries` of them; the ones it copies become WriteBack jobs with host slots allocated.\n     * Blocks only: snapshots are already in host memory.\n',
          '     * Records waiting for a host copy, oldest first, are put to the cache method, at most\n     * `max_entries` of them; the ones it copies become WriteBack jobs with host slots allocated.\n     * Blocks only: snapshots are already in host memory.'),
    _edit('kv-cache-kvtier-h-5-part2',
          '     * Each returned record is `pending` until report(). A job the full arena cannot take stays\n     * queued when a host-only entry is worth less than it, and the next plan() drops one such\n     * entry for it; otherwise it leaves the queue and its entry stays in VRAM only (Stats::\n     * held_back, and a warning naming --prefix-cache-mib). */\n',
          '     * Each returned record is `pending` until report(). One the method retries stays queued and\n     * the next plan() asks it for a victim; one it holds back leaves the queue and its entry stays\n     * in VRAM only (Stats::held_back, and a warning naming --prefix-cache-mib). */\n',
          '     * Each returned record is `pending` until report(). One the method retries stays queued and\n     * the next plan() asks it for a victim; one it holds back leaves the queue and its entry stays\n     * in VRAM only (Stats::held_back, and a warning naming --prefix-cache-mib). */'),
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
          '    cfg_ = c;\n    window_ = {};\n    method_ = bc::kv_cache::make_cache_method(cfg_.method);\n    if (!method_) {\n        RAD_ERR("kv tiers: unknown cache method \'%s\' (--kv-cache-method takes: %s)", cfg_.method.c_str(),\n                bc::kv_cache::cache_method_list().c_str());\n        method_ = bc::kv_cache::make_cache_method({});\n        cfg_ = Config{};\n        return RAD_E_INVAL;\n    }\n',
          '    method_ = bc::kv_cache::make_cache_method(cfg_.method);'),
    _edit('kv-cache-kvtier-cpp-3',
          '        report_ = buf;\n',
          '        report_ = buf;\n        report_ += "\\nkv tiers: cache method " + std::string(method_->name());\n',
          '        report_ += "\\nkv tiers: cache method " + std::string(method_->name());'),
    _edit('kv-cache-kvtier-cpp-4',
          '    r.it = host_lru_.emplace_hint(host_lru_.end(), LruKey{ r.used_ns, r.depth }, key);\n',
          '    const LruKey at = method_->exclusive() ? LruKey{ r.left, 0 } : LruKey{ r.used_ns, r.depth };\n    r.it = host_lru_.emplace_hint(host_lru_.end(), at, key);\n',
          '    const LruKey at = method_->exclusive() ? LruKey{ r.left, 0 } : LruKey{ r.used_ns, r.depth };\n    r.it = host_lru_.emplace_hint(host_lru_.end(), at, key);'),
    _edit('kv-cache-kvtier-cpp-4-part2',
          '    if (!wants_copy(r)) return;\n',
          '    if (!wants_copy(r) || method_->exclusive()) return;\n',
          '    if (!wants_copy(r) || method_->exclusive()) return;'),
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
    _edit('kv-cache-save-prepare',
          'const std::unordered_set<int32_t>* skip_ck_slots = nullptr) const;',
          'const std::unordered_set<int32_t>* skip_ck_slots = nullptr, bool shutdown = false) const;',
          'bool shutdown = false) const;'),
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
    _edit('kv-cache-park-index',
          '    int64_t dropped = 0;\n    for (const BlockHash& h : lru_) {\n        auto it = map_.find(h);\n        if (it == map_.end()) continue;\n        Entry& e = it->second;\n        e.in_lru = false;\n        e.drop_wait = false;\n        release_blocks(e);\n        if (tiers_->droppable(h)) {\n            tiers_->drop_commit(h);\n            ++stats_.drops;\n            ++stats_.drop[kDropToHost][kDropReset];\n        } else {\n            tiers_->forget(h);\n            map_.erase(it);\n            ++stats_.evictions;\n            ++stats_.drop[kDropVram][kDropReset];\n            dead_pending_ = true;\n        }\n        ++dropped;\n    }\n    lru_.clear();\n    drop_wait_.clear();\n',
          '    const int64_t dropped = bc_park_vram();\n',
          'const int64_t dropped = bc_park_vram();'),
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
          '            e.used_ns = now;\n            lru_.push_back(h);\n            e.lru = std::prev(lru_.end());\n            e.in_lru = true;\n',
          '            e.used_ns = now;\n            lru_push(h, e);\n',
          '            e.used_ns = now;\n            lru_push(h, e);'),
    _edit('kv-cache-prefix-cpp-4-part2',
          '        lru_.push_back(h);\n        e.lru = std::prev(lru_.end());\n        e.in_lru = true;\n        auto ins = map_.emplace(h, std::move(e));\n        entries.push_back(&ins.first->second);\n        if (b > 0) {\n            Entry* p = entries[(size_t)b - 1];\n            if (p->n_children < 255) ++p->n_children;\n        }\n',
          '        entries.push_back(&bc_new_entry(hs, b, std::move(e), counted_tokens));\n',
          '        entries.push_back(&bc_new_entry(hs, b, std::move(e), counted_tokens));'),
    _edit('kv-cache-prefix-cpp-import',
          '    for (size_t i = 0; i < at.size(); ++i) {\n',
          '    /* By rising block index, so a parent is indexed before its child, however the transfer ordered them. */\n    std::vector<size_t> order(at.size());\n    std::iota(order.begin(), order.end(), size_t{ 0 });\n    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return at[x] < at[y]; });\n    for (const size_t i : order) {\n',
          '    /* By rising block index, so a parent is indexed before its child, however the transfer ordered them. */\n    std::vector<size_t> order(at.size());\n    std::iota(order.begin(), order.end(), size_t{ 0 });\n    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return at[x] < at[y]; });\n    for (const size_t i : order) {'),
    _edit('kv-cache-prefix-cpp-import-part2',
          '        if (!whole || map_.find(hs[(size_t)b]) != map_.end()) { give_back(ids); continue; }\n',
          '        /* Without its parent no lookup could reach it (prefix closure). */\n        if (!whole || map_.find(hs[(size_t)b]) != map_.end() || (b > 0 && map_.find(hs[(size_t)b - 1]) == map_.end())) {\n            give_back(ids);\n            continue;\n        }\n',
          '        /* Without its parent no lookup could reach it (prefix closure). */\n        if (!whole || map_.find(hs[(size_t)b]) != map_.end() || (b > 0 && map_.find(hs[(size_t)b - 1]) == map_.end())) {\n            give_back(ids);\n            continue;\n        }'),
    _edit('kv-cache-prefix-cpp-import-part3',
          '        lru_.push_back(hs[(size_t)b]);\n        e.lru = std::prev(lru_.end());\n        e.in_lru = true;\n        auto ins = map_.emplace(hs[(size_t)b], std::move(e));\n        made.push_back(&ins.first->second);\n        if (b > 0) {\n            auto p = map_.find(hs[(size_t)b - 1]);\n            if (p != map_.end() && p->second.n_children < 255) ++p->second.n_children;\n        }\n',
          '        /* An import is not a reuse. */\n        made.push_back(&bc_new_entry(hs, b, std::move(e), (int64_t)tokens.size()));\n',
          '        /* An import is not a reuse. */\n        made.push_back(&bc_new_entry(hs, b, std::move(e), (int64_t)tokens.size()));'),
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
          '        if (it == map_.end()) { lru_.pop_front(); continue; }\n        Entry& e = it->second;\n        if (e.used_ns >= cutoff) break;\n',
          '        if (it == map_.end()) {\n            if (cursor_ == lru_.begin()) ++cursor_;\n            lru_.pop_front();\n            continue;\n        }\n        Entry& e = it->second;\n        if (e.used_ns >= cutoff) break;\n',
          '        if (it == map_.end()) {\n            if (cursor_ == lru_.begin()) ++cursor_;\n            lru_.pop_front();\n            continue;\n        }\n        Entry& e = it->second;\n        if (e.used_ns >= cutoff) break;'),
    _edit('kv-cache-prefix-cpp-13-part2',
          '        lru_.pop_front();\n        e.in_lru = false;\n        release_blocks(e);\n        /* The host copy goes with it: an expired entry is not demoted. */\n        if (tiers_) tiers_->forget(h);\n        map_.erase(it);\n',
          '        /* The host copy goes with it, and its subtree: an expired entry is not demoted. */\n        int64_t ck = 0;\n        n += remove_subtree(h, nullptr, &ck);\n',
          '        /* The host copy goes with it, and its subtree: an expired entry is not demoted. */\n        int64_t ck = 0;\n        n += remove_subtree(h, nullptr, &ck);'),
    _edit('kv-cache-prefix-cpp-13-part3',
          '        ++n;\n    }\n\n    /* ---- only in host memory: the tiers keep these in clock order too. */\n',
          '        stats_.ckpt_expired += ck;\n    }\n\n    /* ---- only in host memory: the tiers keep these in clock order too. */\n',
          '        stats_.ckpt_expired += ck;\n    }\n\n    /* ---- only in host memory: the tiers keep these in clock order too. */'),
    _edit('kv-cache-prefix-cpp-13-part4',
          '            if (it == map_.end() || it->second.in_lru) { tiers_->forget(h); continue; }\n',
          '            if (it == map_.end()) {\n                tiers_->forget(h);\n                continue;\n            }\n            if (it->second.in_lru) {\n                tiers_->forget(h);\n                continue;\n            }\n',
          '            if (it == map_.end()) {\n                tiers_->forget(h);\n                continue;\n            }\n            if (it->second.in_lru) {\n                tiers_->forget(h);\n                continue;\n            }'),
    _edit('kv-cache-prefix-cpp-13-part5',
          '            }\n            tiers_->forget(h);\n            map_.erase(it);\n',
          '            }\n            int64_t ck = 0;\n            n += remove_subtree(h, nullptr, &ck);\n',
          '            }\n            int64_t ck = 0;\n            n += remove_subtree(h, nullptr, &ck);'),
    _edit('kv-cache-prefix-cpp-13-part6',
          '            n += remove_subtree(h, nullptr, &ck);\n            ++stats_.drop[kDropHost][kDropTtl];\n            ++n;\n',
          '            n += remove_subtree(h, nullptr, &ck);\n            ++stats_.drop[kDropHost][kDropTtl];\n            stats_.ckpt_expired += ck;\n',
          '            n += remove_subtree(h, nullptr, &ck);\n            ++stats_.drop[kDropHost][kDropTtl];\n            stats_.ckpt_expired += ck;'),
    _edit('kv-cache-prefix-cpp-14',
          '        for (int64_t b = n - 1; b >= floor; --b) {\n',
          '        ++prot_epoch_;\n        for (int64_t b = n - 1; b >= floor; --b) {\n',
          '        ++prot_epoch_;\n        for (int64_t b = n - 1; b >= floor; --b) {'),
    _edit('kv-cache-prefix-cpp-14-part2',
          '                 * snapshot stays with it; that request most likely resumes from it. */\n                if ((e.in_lru && shared_with_live(e)) || held_.count(h) > 0) {\n',
          '                 * snapshot stays with it; that request most likely resumes from it. Removing an\n                 * ancestor would take it along (prefix closure), so the rest of the chain stays\n                 * too, as it does for a branch hanging from here that something protects. */\n                if (held_.count(h) > 0 || (e.in_lru && shared_with_live(e)) || descendant_protected(h)) {\n',
          '                 * snapshot stays with it; that request most likely resumes from it. Removing an\n                 * ancestor would take it along (prefix closure), so the rest of the chain stays\n                 * too, as it does for a branch hanging from here that something protects. */\n                if (held_.count(h) > 0 || (e.in_lru && shared_with_live(e)) || descendant_protected(h)) {'),
    _edit('kv-cache-prefix-cpp-14-part3',
          '                    if (live_upto == 0) live_upto = b + 1;\n                    continue;\n',
          '                    live_upto = b + 1;\n                    break;\n',
          '                    live_upto = b + 1;\n                    break;'),
    _edit('kv-cache-prefix-cpp-14-part4',
          '                ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropRelease];\n                if (e.in_lru) {\n                    lru_.erase(e.lru);\n                    e.in_lru = false;\n                    release_blocks(e);\n',
          '                ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropRelease];\n                int64_t freed = 0, ck = 0, host = 0;\n                out->entries += remove_subtree(h, &freed, &ck, &host);\n',
          '                ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropRelease];\n                int64_t freed = 0, ck = 0, host = 0;\n                out->entries += remove_subtree(h, &freed, &ck, &host);'),
    _edit('kv-cache-prefix-cpp-14-part5',
          '                    out->device_bytes += entry_bytes;\n                }\n                /* The host copy goes with the entry (forget), so count it before. */\n                if (tiers_->resident_off_device(h) || tiers_->droppable(h))\n                    out->host_bytes += tiers_->entry_bytes();\n                tiers_->forget(h);\n                map_.erase(it);\n                ++out->entries;\n',
          '                out->device_bytes += freed * entry_bytes;\n                out->host_bytes += host * tiers_->entry_bytes();\n                out->snapshots += ck;\n',
          '                out->device_bytes += freed * entry_bytes;\n                out->host_bytes += host * tiers_->entry_bytes();\n                out->snapshots += ck;'),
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
          "        int64_t overlap_entries = 0, overlap_bytes = 0, reclaim_waits = 0, reclaim_wait_ns = 0;\n        std::string cache_method;  /* the tier's cache method (--kv-cache-method); empty with no tier */\n        int64_t verify_checked = 0, verify_failed = 0;   /* BC_RSC26_TIER_VERIFY_IFACE: --kv-tier-verify */\n        /* The snapshot store, in host memory; it moves nothing. */\n        int64_t ck_bytes = 0;      /* one snapshot; 0 on a model with no recurrent state */\n        int64_t ck_slots = 0;\n        int64_t restores = 0, restore_ns = 0, flushes = 0, flush_ns = 0;   /* IdleTiers::Stats */\n        int64_t copy_batches = 0, copy_ns = 0, copy_ns_max = 0, copy_bytes = 0;   /* IdleTiers::Stats */\n        int64_t paced = 0;                                                         /* IdleTiers::Stats */\n        int64_t issued_idle = 0, issued_prefill = 0, issued_decode = 0, issued_unknown = 0, issued_flush = 0;\n        int64_t front_clean = 0, front_unclean = 0;\n",
          "        std::string cache_method;  /* the tier's cache method (--kv-cache-method); empty with no tier */"),
))

CORE_SERVER_ADAPTERS_H = FilePatch(path="core/server/bridges.h", language="none", description="the tier's method name in the counters", edits=(
    _edit('kv-cache-adapters-h-1',
          '        c.held_back = s.held_back;\n        c.rebind_lost = s.rebind_lost;   /* BC_RSC26_REBIND_LOST_ADAPTER */\n        c.verify_checked = s.verify_checked; c.verify_failed = s.verify_failed;   /* BC_RSC26_TIER_VERIFY_ADAPTER */\n        c.host_bytes = s.host_bytes;\n        c.restores = s.restores; c.restore_ns = s.restore_ns;\n        c.flushes = s.flushes; c.flush_ns = s.flush_ns;\n',
          '        const auto window = tiers_->window_stats();\n        c.overlap_entries = window.entries; c.overlap_bytes = window.bytes;\n        c.reclaim_waits = window.waits; c.reclaim_wait_ns = window.wait_ns;\n        if (tiers_->host_on()) c.cache_method = tiers_->method().name();\n        c.held_back = s.held_back;\n        c.rebind_lost = s.rebind_lost;   /* BC_RSC26_REBIND_LOST_ADAPTER */\n        c.verify_checked = s.verify_checked; c.verify_failed = s.verify_failed;   /* BC_RSC26_TIER_VERIFY_ADAPTER */\n        c.host_bytes = s.host_bytes;\n        c.restores = s.restores; c.restore_ns = s.restore_ns;\n        c.flushes = s.flushes; c.flush_ns = s.flush_ns;\n        c.copy_batches = s.copy_batches; c.copy_ns = s.copy_ns; c.copy_ns_max = s.copy_ns_max;\n        c.copy_bytes = s.copy_bytes; c.front_clean = s.front_clean; c.front_unclean = s.front_unclean;\n        c.paced = s.paced;\n        c.issued_idle = s.issued[0]; c.issued_prefill = s.issued[1]; c.issued_decode = s.issued[2];\n        c.issued_unknown = s.issued[3]; c.issued_flush = s.issued[4];\n',
          '        if (tiers_->host_on()) c.cache_method = tiers_->method().name();'),
))

CORE_SERVER_DASHBOARD_CPP = FilePatch(path="core/server/dashboard.cpp", language="none", description="/sessions cache_method, copy batches and front reclaims", edits=(
    _edit('kv-cache-dashboard-cpp-1',
          '    o["moved"] = { { "to_host", c.to_host }, { "dropped", c.dropped },\n                   { "promoted", c.promoted }, { "host_drops", c.host_drops },\n                   { "held_back", c.held_back },\n',
          '    o["cache_method"] = c.cache_method;\n    o["overlap_entries"] = c.overlap_entries; o["overlap_bytes"] = c.overlap_bytes;\n    o["reclaim_waits"] = c.reclaim_waits; o["reclaim_wait_ms"] = (double)c.reclaim_wait_ns / 1e6;\n    o["moved"] = { { "to_host", c.to_host }, { "dropped", c.dropped },\n                   { "promoted", c.promoted }, { "host_drops", c.host_drops },\n                   { "held_back", c.held_back },\n                   { "copy_batches", c.copy_batches }, { "copy_ms", (double)c.copy_ns / 1e6 },\n                   { "copy_ms_max", (double)c.copy_ns_max / 1e6 }, { "copy_bytes", c.copy_bytes },\n                   { "paced", c.paced },\n                   { "issued_entries", { { "idle", c.issued_idle }, { "prefill", c.issued_prefill },\n                                         { "decode", c.issued_decode }, { "unknown", c.issued_unknown },\n                                         { "flush", c.issued_flush } } },\n                   { "front_clean", c.front_clean }, { "front_unclean", c.front_unclean },\n',
          '    o["cache_method"] = c.cache_method;'),
))

CORE_MEM_PREFIX_FILE = FilePatch(path="core/mem/prefix_file.cpp", language="none", description="Include device-only candidates in the stopped engine snapshot", edits=(
    _edit('kv-cache-load-order',
          '        for (uint64_t i = 0; i < n_ent && in.ok; ++i) {\n',
          '        T.left_seq_ += n_ent;\n        for (uint64_t i = 0; i < n_ent && in.ok; ++i) {\n',
          'T.left_seq_ += n_ent;'),
    _edit('kv-cache-load-generation',
          '            e.n_children = children;\n',
          '            e.depth = depth;\n            e.gen = ++gen_;\n',
          'e.gen = ++gen_;'),
    _edit('kv-cache-load-age',
          '            r.depth = depth;\n',
          '            r.left = T.left_seq_ - i;\n            r.depth = depth;\n',
          'r.left = T.left_seq_ - i;'),
    _edit('kv-cache-load-links',
          '            s.first_seen_ns = stamp_of(now, first);\n',
          '            size_t loaded = 0;\n            while (loaded < s.chain.size() && map_.count(s.chain[loaded])) ++loaded;\n            if (loaded == 0) continue;\n            if (loaded < s.chain.size()) {\n                s.chain.resize(loaded);\n                s.n_tokens = std::min<int64_t>(s.n_tokens, (int64_t)loaded * block_size_);\n            }\n            for (size_t b = 1; b < loaded; ++b) {\n                Entry& e = map_.at(s.chain[b]);\n                if (e.depth != (int64_t)b || map_.at(s.chain[b - 1]).depth != (int64_t)b - 1 ||\n                    (e.parent.valid() && !(e.parent == s.chain[b - 1]))) {\n                    in.ok = false;\n                    break;\n                }\n                link(s.chain[b], e, s.chain[b - 1]);\n            }\n            if (!in.ok) break;\n            s.first_seen_ns = stamp_of(now, first);\n',
          'link(s.chain[b], e, s.chain[b - 1]);'),
    _edit('kv-cache-load-index',
          '    out->bytes = (int64_t)std::ftell(in.f);\n',
          '    orphans_.reserve(orphans_.size() + map_.size());\n    for (auto it = map_.begin(); it != map_.end();) {\n        Entry& e = it->second;\n        if (e.depth && !e.parent.valid()) {\n            T.forget(it->first);\n            it = map_.erase(it);\n            --out->entries;\n        } else {\n            if (T.exclusive()) host_index(it->first, e);\n            ++it;\n        }\n    }\n    out->bytes = (int64_t)std::ftell(in.f);\n',
          'if (T.exclusive()) host_index(it->first, e);'),
    _edit('kv-cache-save-flush',
          '        if (ok && n && std::fwrite(p, 1, n, f) != n) ok = false;',
          '''        // Keep the final sync bounded while the owner watches file growth.
        constexpr size_t step = 64u << 20;
        auto data = static_cast<const unsigned char*>(p);
        while (ok && n) {
            const size_t chunk = n < step - pending ? n : step - pending;
            if (std::fwrite(data, 1, chunk, f) != chunk) { ok = false; break; }
            data += chunk;
            n -= chunk;
            pending += chunk;
            if (pending == step) {
                ok = std::fflush(f) == 0 && ::fsync(::fileno(f)) == 0;
                pending = 0;
            }
        }''',
          'Keep the final sync bounded'),
    _edit('kv-cache-save-pending',
          '    void raw(const void* p, size_t n) {',
          '    size_t pending = 0;\n    void raw(const void* p, size_t n) {',
          '    size_t pending = 0;\n    void raw(const void* p, size_t n) {'),
    _edit('kv-cache-save-signature',
          'const std::unordered_set<int32_t>* skip_ck_slots) const {',
          'const std::unordered_set<int32_t>* skip_ck_slots, bool shutdown) const {',
          'skip_ck_slots, bool shutdown) const {'),
    _edit('kv-cache-save-device',
          '            if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;\n            ents.push_back',
          '            if (rec.pending || rec.doomed || (rec.host_slot < 0 && !(shutdown && T.wants_copy(rec)))) continue;\n            ents.push_back',
          'shutdown && T.wants_copy(rec)'),
    _edit('kv-cache-save-pointer',
          '            e.data = T.arena_.at(x.r->host_slot);\n            if (!e.data) continue;',
          '            if (e.host_slot >= 0) e.data = T.arena_.at(e.host_slot);\n            if (!e.data && !shutdown) continue;',
          'if (!e.data && !shutdown)'),
    _edit('kv-cache-save-pin',
          'if (!T.arena_.pin(out->ents[i].host_slot)) continue;',
          'if (!shutdown && !T.arena_.pin(out->ents[i].host_slot)) continue;',
          'if (!shutdown && !T.arena_.pin'),
    _edit('kv-cache-save-ck',
          'if (!ck_store->pin(cks[i].ck_slot)) continue;',
          'if (!shutdown && !ck_store->pin(cks[i].ck_slot)) continue;',
          'if (!shutdown && !ck_store->pin'),
    _edit('kv-cache-save-order',
          '    out->id = file_id(identity, slot_bytes, ck_bytes, block_size_);',
          '    rank_save_rows(*out);\n    out->id = file_id(identity, slot_bytes, ck_bytes, block_size_);',
          'rank_save_rows(*out);'),
))

OPTIONS = FilePatch(path="tests/bc_rad0082_options.inc", language="none", create=True, description="rad0082 option values", edits=(
    Edit(id="rad0082-options-file", anchor=r"\A", mode="insert_after", guard=re.escape("/* rad0082: our option values, included in the first line of config_test's legal_values table. */"), text=(
    "/* rad0082: our option values, included in the first line of config_test's legal_values table. */\n"
    '        { "--overlap-size", { "auto", "--kv-cache-method", "overlap" } },\n'
    '        { "--kv-cache-method", { "copy-all" } },\n'
    )),
))

PATCHES = (CORE_MEM_PREFIX_FILE, CORE_CMAKELISTS_TXT, TESTS_CMAKELISTS_TXT, TESTS_CONFIG_TEST_CPP, TESTS_SCHED_FAKES_H, TESTS_SCHED_TEST_CPP, TESTS_MEM_TEST_CPP, CORE_RAD_CORE_H, CORE_CONFIG_CPP, CORE_ENGINE_BRINGUP_CPP, CORE_ENGINE_CPP, CORE_ENGINE_PRIV_H, CORE_SCHED_MEM_IFACE_H, CORE_SCHED_SCHEDULER_H, CORE_SCHED_SCHEDULER_CPP, CORE_MEM_KVTIER_H, CORE_MEM_KVTIER_CPP, CORE_MEM_PREFIX_H, CORE_MEM_PREFIX_CPP, CORE_SERVER_IFACE_H, CORE_SERVER_ADAPTERS_H, CORE_SERVER_DASHBOARD_CPP, OPTIONS)
