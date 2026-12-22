"""RSC18: a running request's KV growth keeps a device error instead of treating it as a full pool."""
from __future__ import annotations
import re
from bigcherry.patcher import Edit, FilePatch

_BEFORE = "        while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {\n"

_AFTER = """        int grew = RAD_OK;
        while ((grew = kv_->ensure_from(r.id, r.n_computed + want, r.n_computed)) < 0) {
            /* BC_RSC18_GROWTH_ERROR: only a full pool is a shortage that eviction or preemption can
             * repair. Any other status, such as a failed loan recall, fails this request with that
             * status and takes nothing from the cache or from another request, as admission does. */
            if (grew != RAD_E_FULL) {
                close_request(s, ReqState::Failed, "kv_allocator", false, true, grew,
                              "cache allocation failed while the request ran");
                failed = true;
                break;
            }
"""

# RSC20: host test that guards this change.
_TEST_RATIONALE = "Fail each KV ensure() of a short mixed run in turn, in the three speculation modes."

PATCHES = (
    FilePatch(path="core/sched/scheduler.cpp", language="none",
              description="running loop: only RAD_E_FULL is KV pressure", edits=(
        Edit(id="running-growth-status", anchor=re.escape(_BEFORE), mode="replace", text=_AFTER,
             guard=re.escape("BC_RSC18_GROWTH_ERROR"), expect_matches=1, max_span_lines=2,
             rationale="the loop head is the one place the running loop reads the growth status"),
    )),
    FilePatch(
        path='tests/sched_fakes.h', language='none',
        description='BigCherry: the fake KV fails one chosen ensure() call.',
        edits=(
            Edit(id='bc-rsc20-fake-fields', mode='replace', expect_matches=1, rationale=_TEST_RATIONALE, max_span_lines=2,
                 anchor='\\ \\ \\ \\ int\\ ensure_error\\ =\\ RAD_OK;\\\n',
                 text='    int ensure_error = RAD_OK;\n    /* One ensure() call, counted from 0, fails with a device error, as a failed loan recall would. */\n    int64_t ensure_calls = 0, ensure_fault_call = -1;\n    uint64_t ensure_faulted_id = 0;\n',
                 guard='ensure_fault_call\\ =\\ \\-1;'),
            Edit(id='bc-rsc20-fake-fault', mode='replace', expect_matches=1, rationale=_TEST_RATIONALE, max_span_lines=2,
                 anchor='\\ \\ \\ \\ \\ \\ \\ \\ if\\ \\(id\\ ==\\ ensure_fail_id\\ \\&\\&\\ ensure_error\\ <\\ 0\\)\\ return\\ ensure_error;\\\n',
                 text='        if (id == ensure_fail_id && ensure_error < 0) return ensure_error;\n        if (ensure_calls++ == ensure_fault_call) { ensure_faulted_id = id; return RAD_E_DEVICE; }\n',
                 guard='ensure_calls\\+\\+\\ ==\\ ensure_fault_call'),
        ),
    ),
    FilePatch(
        path='tests/sched_test.cpp', language='none',
        description='BigCherry: the fault sweep.',
        edits=(
            Edit(id='bc-rsc20-test-include', mode='replace', expect_matches=1, rationale=_TEST_RATIONALE, max_span_lines=2,
                 anchor='\\#include\\ <algorithm>\\\n',
                 text='#include <algorithm>\n#include <deque>\n',
                 guard='\\#include\\ <deque>'),
            Edit(id='bc-rsc20-test-sweep', mode='replace', expect_matches=1, rationale=_TEST_RATIONALE, max_span_lines=2,
                 anchor='/\\*\\ ==================================================================\\ a\\ recycled\\ slot\\ \\*/\\\n',
                 text='/* ---------------------------------------------- RSC20: a device error from any KV growth */\n/* The scheduler grows a request\'s KV in places it may also skip: a held-back chunk growing back, a\n * step issued ahead, a serial head\'s lookahead and a block drafter\'s depth. A failed loan recall can\n * answer any of them. Each ensure() call of a short mixed run is failed once in turn: at most the\n * request that asked fails, with the device\'s status, or nothing fails at all, and every other\n * request ends as in the run without a fault. */\nnamespace {\nstruct EnsureFaultRun {\n    int64_t calls = 0, preemptions = 0;\n    uint64_t faulted = 0;\n    std::vector<uint64_t> ids;\n    std::vector<int> state, status;\n    std::vector<size_t> produced;\n    bool left_kv = false;\n};\n\nenum class Drafting { StepAhead, SerialHead, Block };\n\nEnsureFaultRun ensure_fault_run(Drafting mode, int64_t fault_call) {\n    std::deque<server::Sink> sinks;\n    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);\n    f.cfg.max_seqs = 4;\n    f.cfg.long_prefill_token_threshold = 1024;\n    if (mode == Drafting::SerialHead) {\n        f.start_serial_drafter(4);\n    } else if (mode == Drafting::Block) {\n        f.cfg.n_spec = 7;\n        f.prog.drafter.kind = RAD_DRAFT_BLOCK;\n        f.prog.drafter.window = 512;\n        f.add_draft_window("draft", 512);\n        CHECK_OK(f.start());\n    } else {\n        f.cfg.busy_prefill_chunk = -1;\n        CHECK_OK(f.start());\n    }\n    f.kv.ensure_fault_call = fault_call;\n\n    EnsureFaultRun r;\n    auto submit = [&](int n_prompt, int max_tokens) {\n        sinks.emplace_back();\n        r.ids.push_back(f.submit_to(&sinks.back(), n_prompt, max_tokens));\n    };\n    submit(100, 24);\n    submit(1500, 8);\n    for (int k = 0; k < 200; ++k) {\n        if (k == 2) { submit(700, 8); submit(90, 8); }\n        const bool stepped = f.sch.step() != nullptr;\n        if (!stepped) { if (k > 2) break; continue; }\n        for (uint64_t id : r.ids)\n            if (Request* q = f.sch.find(id))\n                if (q->state == ReqState::Running) q->speculation_fixed = true;\n        if (mode == Drafting::SerialHead) {\n            int rounds = 4;\n            Scheduler::SerialRow rows[4];\n            (void)f.sch.serial_begin(&rounds, rows, 4);\n            (void)f.sch.serial_batch(0, 1);\n            f.commit_plain(11);\n            f.sch.serial_end(1);\n        } else if (mode == Drafting::Block) {\n            Scheduler::BlockRow rows[4];\n            (void)f.sch.block_begin(8, 7, 0, 99, rows, 4);\n            f.sch.block_end();\n            f.commit_plain(11);\n        } else {\n            const bool ahead = f.sch.step_next() != nullptr;\n            f.commit_plain(11);\n            if (ahead) { f.sch.promote_next(); f.commit_plain(11); }\n        }\n    }\n    r.calls = f.kv.ensure_calls;\n    r.faulted = f.kv.ensure_faulted_id;\n    r.preemptions = f.sch.metrics().preemptions;\n    for (size_t i = 0; i < r.ids.size(); ++i) {\n        const Request* q = f.sch.find(r.ids[i]);\n        r.state.push_back(q ? (int)q->state : -1);\n        r.produced.push_back(q ? q->output.size() : 0);\n        r.status.push_back(sinks[i].status());\n        r.left_kv = r.left_kv || f.kv.has_sequence(r.ids[i]);\n    }\n    return r;\n}\n\nvoid ensure_fault_sweep(Drafting mode) {\n    const EnsureFaultRun clean = ensure_fault_run(mode, -1);\n    for (int st : clean.state) CHECK_EQ(st, (int)ReqState::Finished);\n    CHECK(!clean.left_kv);\n    int64_t failed_runs = 0, skipped_runs = 0;\n    for (int64_t call = 0; call < clean.calls; ++call) {\n        const EnsureFaultRun r = ensure_fault_run(mode, call);\n        REQUIRE(r.faulted != 0);\n        CHECK_EQ(r.preemptions, clean.preemptions);\n        CHECK(!r.left_kv);\n        bool failed = false;\n        for (size_t i = 0; i < r.ids.size(); ++i) {\n            if (r.state[i] == (int)ReqState::Failed) {\n                CHECK_EQ(r.ids[i], r.faulted);\n                CHECK_EQ(r.status[i], RAD_E_DEVICE);\n                failed = true;\n            } else {\n                CHECK_EQ(r.state[i], (int)ReqState::Finished);\n                CHECK_EQ(r.produced[i], clean.produced[i]);\n            }\n        }\n        failed ? ++failed_runs : ++skipped_runs;\n    }\n    CHECK(failed_runs > 0);\n    CHECK(skipped_runs > 0);\n}\n}  /* namespace */\n\nTEST(a_device_error_from_a_step_issued_aheads_kv_growth_harms_no_other_request) {\n    ensure_fault_sweep(Drafting::StepAhead);\n}\nTEST(a_device_error_from_a_serial_heads_kv_growth_harms_no_other_request) {\n    ensure_fault_sweep(Drafting::SerialHead);\n}\nTEST(a_device_error_from_a_block_drafters_kv_growth_harms_no_other_request) {\n    ensure_fault_sweep(Drafting::Block);\n}\n\n/* ================================================================== a recycled slot */\n',
                 guard='void\\ ensure_fault_sweep\\(Drafting\\ mode\\)'),
        ),
    ),
)
