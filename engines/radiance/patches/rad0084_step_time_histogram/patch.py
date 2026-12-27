"""Step durations by kind (decode-only, mixed, prefill-only) in bins of fixed relative width (1%), reported in
/stats as step_time_histogram, so a run's step-time percentiles can be read per phase. A measurement with its own meaning:
an MRC09 recorder provider can take it over as it is."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale=("long-anchor: the hunk's whole old text, the shortest unique context: the "
                           "histogram hooks the step timing and /stats, so any upstream change there must be looked at"))


CORE_SCHED_SCHEDULER_H = FilePatch(path="core/sched/scheduler.h", language="none", description="StepHistogram: step durations by kind in 1%-wide bins; the scheduler keeps one", edits=(
    _edit('step-hist-scheduler-h-1',
          '#include <mutex>\n#include <unordered_map>\n\nnamespace rad {\n',
          '#include <array>\n#include <cmath>\n#include <mutex>\n#include <string>\n#include <unordered_map>\n\nnamespace rad {\n\n/* Step durations by kind, in bins of fixed relative width. Decode-only, mixed (prefill and decode rows) and\n * prefill-only steps are counted apart, and the step thread\'s synchronous tier flushes beside them, each in\n * geometric bins that are 1% wide: bin 0 holds durations under 1 us, bin i (i >= 1) those in\n * [1 us * 1.01^(i-1), 1 us * 1.01^i), and the last bin (kBins - 1) everything from about 160 s up. A percentile\n * that falls between those two is within 1% of the true value, whatever the model or card; one in the first or\n * last bin is only a bound. Cumulative, so two reads a run apart give that span\'s distribution. Counters only,\n * no lock: a reader never delays the step thread, and may see a step a moment before or after its neighbours.\n *\n * A measurement with its own meaning (BigCherry MRC09): a recorder provider can take it over as it is. */\nclass StepHistogram {\npublic:\n    enum Kind { Decode, Mixed, Prefill, Flush, PublishTo8k, PublishTo32k, PublishTo128k, PublishOver128k, Kinds };\n    /* One early publication\'s time on the step thread (publish_committed_prefill), filed by the prompt\n     * position it published to: what it costs is meant to follow the new tokens, not the position. */\n    static Kind publish_kind(int64_t pos) {\n        if (pos <= 8192) return PublishTo8k;\n        if (pos <= 32768) return PublishTo32k;\n        if (pos <= 131072) return PublishTo128k;\n        return PublishOver128k;\n    }\n    static constexpr double kRatio = 1.01;\n    static constexpr int64_t kMinNs = 1000;\n    static constexpr int kBins = 1900;\n\n    static int bin(int64_t ns) {\n        if (ns < kMinNs) return 0;\n        const int b = 1 + (int)(std::log((double)ns / (double)kMinNs) / std::log(kRatio));\n        return b < kBins ? b : kBins - 1;\n    }\n    void add(Kind k, int64_t ns) {\n        bins_[(size_t)k][(size_t)bin(ns)].fetch_add(1, std::memory_order_relaxed);\n    }\n    /* {"ratio":1.01,"min_ns":1000,"bins":1900,"decode":[[bin,count],...],"mixed":[...],"prefill":[...],\n     * "flush":[...],"publish_to_8k":[...],...}: non-empty bins only. */\n    std::string json() const {\n        static const char* names[Kinds] = { "decode", "mixed", "prefill", "flush", "publish_to_8k",\n                                            "publish_to_32k", "publish_to_128k", "publish_over_128k" };\n        std::string o = "{\\"ratio\\":1.01,\\"min_ns\\":1000,\\"bins\\":" + std::to_string(kBins);\n        for (int k = 0; k < Kinds; ++k) {\n            o += ",\\"";\n            o += names[k];\n            o += "\\":[";\n            bool first = true;\n            for (int b = 0; b < kBins; ++b) {\n                const uint64_t n = bins_[(size_t)k][(size_t)b].load(std::memory_order_relaxed);\n                if (!n) continue;\n                if (!first) o += \',\';\n                first = false;\n                o += \'[\' + std::to_string(b) + \',\' + std::to_string(n) + \']\';\n            }\n            o += \']\';\n        }\n        return o + \'}\';\n    }\n\nprivate:\n    std::array<std::array<std::atomic<uint64_t>, kBins>, Kinds> bins_{};\n};\n',
          '/* Step durations by kind, in bins of fixed relative width. Decode-only, mixed (prefill and decode rows) and'),
    _edit('step-hist-scheduler-h-2',
          '    }\n    int                  observed_requests(ReqStat* out, int max) const;\n',
          '    }\n    /* Step durations by kind (StepHistogram), as JSON; any thread. */\n    std::string          step_time_histogram() const { return step_hist_.json(); }\n    /* A synchronous tier flush on the step thread took `ns` (Engine::flush_copies). */\n    void                 note_flush_time(int64_t ns) { step_hist_.add(StepHistogram::Flush, ns); }\n    int                  observed_requests(ReqStat* out, int max) const;\n',
          '    /* Step durations by kind (StepHistogram), as JSON; any thread. */'),
    _edit('step-hist-scheduler-h-3',
          '    DecodeFloor decode_floor_;\n',
          '    DecodeFloor decode_floor_;\n    StepHistogram step_hist_;      /* atomic counters: an observer reads it without any lock */\n',
          '    StepHistogram step_hist_;      /* atomic counters: an observer reads it without any lock */'),
))

CORE_SCHED_SCHEDULER_CPP = FilePatch(path="core/sched/scheduler.cpp", language="none", description="step_finished counts each step's duration under its kind; each early publication's, by position", edits=(
    _edit('step-hist-scheduler-cpp-1',
          '        const int rc = pc_->append_prompt(r, early_tables_, s.early_indexed, mk.pos, s.early_tail, s.early_gen, &got);\n',
          '        const uint64_t t0 = rad_mono_ns();\n        const int rc = pc_->append_prompt(r, early_tables_, s.early_indexed, mk.pos, s.early_tail, s.early_gen, &got);\n        step_hist_.add(StepHistogram::publish_kind(mk.pos), (int64_t)(rad_mono_ns() - t0));\n',
          '        const uint64_t t0 = rad_mono_ns();'),
    _edit('step-hist-scheduler-cpp-2',
          '                                  step_end.time_since_epoch()).count());\n',
          '                                  step_end.time_since_epoch()).count());\n    step_hist_.add(plan_.phase == RAD_PHASE_DECODE ? StepHistogram::Decode\n                   : plan_.phase == RAD_PHASE_MIXED ? StepHistogram::Mixed : StepHistogram::Prefill, ns);\n',
          '    step_hist_.add(plan_.phase == RAD_PHASE_DECODE ? StepHistogram::Decode'),
))

CORE_ENGINE_CPP = FilePatch(path="core/engine.cpp", language="none", description="a synchronous tier flush's duration is counted too", edits=(
    _edit('step-hist-engine-cpp-1',
          '        IdleTiers& t; uint64_t t0; bool worked = false;\n        ~Note() { if (worked) t.note_flush((int64_t)(rad_mono_ns() - t0)); }\n    } note{lead.tiers, t0};\n',
          '        IdleTiers& t; Scheduler& s; uint64_t t0; bool worked = false;\n        ~Note() {\n            if (!worked) return;\n            const int64_t ns = (int64_t)(rad_mono_ns() - t0);\n            t.note_flush(ns);\n            s.note_flush_time(ns);\n        }\n    } note{lead.tiers, sched_, t0};\n',
          '        IdleTiers& t; Scheduler& s; uint64_t t0; bool worked = false;'),
))

CORE_SERVER_IFACE_H = FilePatch(path="core/server/iface.h", language="none", description="IScheduler::step_time_histogram", edits=(
    _edit('step-hist-iface-h-1',
          '    virtual SchedMetrics metrics() const = 0;\n',
          '    virtual SchedMetrics metrics() const = 0;\n    /* Step durations by kind as JSON (StepHistogram, sched/scheduler.h), or empty. */\n    virtual std::string step_time_histogram() const { return {}; }\n',
          '    /* Step durations by kind as JSON (StepHistogram, sched/scheduler.h), or empty. */'),
))

CORE_SERVER_ADAPTERS_H = FilePatch(path="core/server/bridges.h", language="none", description="the scheduler's histogram through the adapter", edits=(
    _edit('step-hist-adapters-h-1',
          '        return bridge_metrics(s_->observed_metrics());\n    }\n\n',
          '        return bridge_metrics(s_->observed_metrics());\n    }\n    std::string step_time_histogram() const override { return s_->step_time_histogram(); }\n\n',
          '    std::string step_time_histogram() const override { return s_->step_time_histogram(); }'),
))

CORE_SERVER_DASHBOARD_CPP = FilePatch(path="core/server/dashboard.cpp", language="none", description="/stats step_time_histogram", edits=(
    _edit('step-hist-dashboard-cpp-1',
          '    if (deps_.sched) {\n',
          '    if (deps_.sched) {\n        /* Step durations by kind, 1%-wide bins (StepHistogram, sched/scheduler.h). */\n        if (const std::string h = deps_.sched->step_time_histogram(); !h.empty()) {\n            try {\n                o["step_time_histogram"] = json::parse(h);\n            } catch (const std::exception&) {\n            }\n        }\n',
          '        /* Step durations by kind, 1%-wide bins (StepHistogram, sched/scheduler.h). */'),
))

TESTS_SCHED_TEST_CPP = FilePatch(path="tests/sched_test.cpp", language="none", description="every timed step is counted once under its kind, in the bin that holds its duration", edits=(
    _edit('step-hist-sched-test-cpp-tests-1',
          '\n/* ================================================================== geometry + chunking */\n',
          '\n/* Step durations by kind (StepHistogram, sched/scheduler.h): every timed step is counted once, under its kind, in a bin of 1% that\n * holds its duration. */\nTEST(the_step_time_histogram_counts_every_step_by_kind) {\n    using H = rad::StepHistogram;\n    CHECK_EQ(H::bin(999), 0);\n    CHECK_EQ(H::bin(1000), 1);\n    for (const int64_t ns : { (int64_t)21390000, (int64_t)345000000, (int64_t)7 * 1000 * 1000 * 1000 }) {\n        const int b = H::bin(ns);\n        const double lo = 1000.0 * std::pow(H::kRatio, b - 1), hi = lo * H::kRatio;\n        CHECK(lo <= (double)ns * 1.000001 && (double)ns < hi * 1.000001);\n    }\n    CHECK_EQ(H::bin(INT64_MAX), H::kBins - 1);\n    CHECK(H::publish_kind(8192) == H::PublishTo8k && H::publish_kind(8193) == H::PublishTo32k);\n    CHECK(H::publish_kind(32768) == H::PublishTo32k && H::publish_kind(32769) == H::PublishTo128k);\n    CHECK(H::publish_kind(131072) == H::PublishTo128k && H::publish_kind(131073) == H::PublishOver128k);\n    Fixture f;\n    f.build();\n    CHECK_OK(f.start());\n    f.submit(1100, 8);\n    for (int i = 0; i < 40 && f.sch.step(); ++i) {\n        f.commit_plain();\n        f.sch.step_finished();\n    }\n    const std::string j = f.sch.step_time_histogram();\n    auto total = [&](const char* kind) {\n        const size_t at = j.find(std::string("\\"") + kind + "\\":[");\n        int64_t n = 0;\n        CHECK(at != std::string::npos);\n        if (at == std::string::npos) return n;\n        for (size_t p = j.find(\'[\', at) + 1; j[p] != \']\';) {\n            const size_t comma = j.find(\',\', p), close = j.find(\']\', comma);\n            n += std::stoll(j.substr(comma + 1, close - comma - 1));\n            p = close + 1;\n            if (j[p] == \',\') ++p;\n        }\n        return n;\n    };\n    const SchedMetrics m = f.sch.metrics();\n    CHECK_EQ(total("decode"), m.steps_decode);\n    CHECK_EQ(total("mixed"), m.steps_mixed);\n    CHECK_EQ(total("prefill"), m.steps_prefill);\n    CHECK(m.steps_decode > 0 && m.steps_prefill + m.steps_mixed > 0);\n}\n\n/* ================================================================== geometry + chunking */\n',
          '/* Step durations by kind (StepHistogram, sched/scheduler.h): every timed step is counted once, under its kind, in a bin of 1% that'),
    _edit('step-hist-sched-test-cpp-tests-2',
          '#include "tests/early_publish_sched_test.inc"\n',
          '#include "tests/early_publish_sched_test.inc"\n\nTEST(early_publication_histogram_counts_each_append_once) {\n    for (const bool on : { false, true }) {\n        Fixture f;\n        f.build();\n        f.cfg.prefix_cache_early_publish = on;\n        CHECK_OK(f.start());\n        f.submit(1100, 1);\n        for (int i = 0; i < 12 && f.sch.step(); ++i) {\n            f.commit_plain();\n            f.sch.publish_committed_prefill();\n        }\n        CHECK(!f.pc.committed.empty());\n        /* Each publication is timed once, under the position it published to; none with the option off. */\n        const std::string j = f.sch.step_time_histogram();\n        auto samples = [&](const char* kind) {\n            const size_t at = j.find(std::string("\\"") + kind + "\\":[");\n            int64_t n = 0;\n            CHECK(at != std::string::npos);\n            if (at == std::string::npos) return n;\n            for (size_t q = j.find(\'[\', at) + 1; j[q] != \']\';) {\n                const size_t comma = j.find(\',\', q), close = j.find(\']\', comma);\n                n += std::stoll(j.substr(comma + 1, close - comma - 1));\n                q = close + 1;\n                if (j[q] == \',\') ++q;\n            }\n            return n;\n        };\n        CHECK_EQ(samples("publish_to_8k"), (int64_t)f.pc.appends.size());\n        CHECK_EQ(samples("publish_to_32k") + samples("publish_to_128k") + samples("publish_over_128k"), 0ll);\n    }\n}\n',
          'TEST(early_publication_histogram_counts_each_append_once)'),
))

PATCHES = (CORE_SCHED_SCHEDULER_H, CORE_SCHED_SCHEDULER_CPP, CORE_ENGINE_CPP, CORE_SERVER_IFACE_H, CORE_SERVER_ADAPTERS_H, CORE_SERVER_DASHBOARD_CPP, TESTS_SCHED_TEST_CPP)
