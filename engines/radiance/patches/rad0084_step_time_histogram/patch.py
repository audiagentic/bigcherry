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
          '#include <array>\n#include <cmath>\n#include <mutex>\n#include <string>\n#include <unordered_map>\n\nnamespace rad {\n\n/* Step durations by kind, in bins of fixed relative width. Decode-only, mixed (prefill and decode rows) and\n * prefill-only steps are counted apart, each in geometric bins that are 1% wide: bin 0 holds steps under 1 us,\n * bin i (i >= 1) those in [1 us * 1.01^(i-1), 1 us * 1.01^i), and the last bin everything from about 150 s up. Any\n * percentile read from them is within 1% of the true value, whatever the model or card. Cumulative, so two reads a\n * run apart give that span\'s distribution.\n *\n * A measurement with its own meaning (BigCherry MRC09): a recorder provider can take it over as it is. */\nclass StepHistogram {\npublic:\n    enum Kind { Decode, Mixed, Prefill, Kinds };\n    static constexpr double kRatio = 1.01;\n    static constexpr int64_t kMinNs = 1000;\n    static constexpr int kBins = 1900;\n\n    static int bin(int64_t ns) {\n        if (ns < kMinNs) return 0;\n        const int b = 1 + (int)(std::log((double)ns / (double)kMinNs) / std::log(kRatio));\n        return b < kBins ? b : kBins - 1;\n    }\n    void add(Kind k, int64_t ns) {\n        std::lock_guard<std::mutex> lk(mu_);\n        ++bins_[(size_t)k][(size_t)bin(ns)];\n    }\n    /* {"ratio":1.01,"min_ns":1000,"decode":[[bin,count],...],"mixed":[...],"prefill":[...]}: non-empty bins only. */\n    std::string json() const {\n        static const char* names[Kinds] = { "decode", "mixed", "prefill" };\n        std::string o = "{\\"ratio\\":1.01,\\"min_ns\\":1000";\n        std::lock_guard<std::mutex> lk(mu_);\n        for (int k = 0; k < Kinds; ++k) {\n            o += ",\\"";\n            o += names[k];\n            o += "\\":[";\n            bool first = true;\n            for (int b = 0; b < kBins; ++b) {\n                const uint64_t n = bins_[(size_t)k][(size_t)b];\n                if (!n) continue;\n                if (!first) o += \',\';\n                first = false;\n                o += \'[\' + std::to_string(b) + \',\' + std::to_string(n) + \']\';\n            }\n            o += \']\';\n        }\n        return o + \'}\';\n    }\n\nprivate:\n    mutable std::mutex mu_;\n    std::array<std::array<uint64_t, kBins>, Kinds> bins_{};\n};\n',
          '/* Step durations by kind, in bins of fixed relative width. Decode-only, mixed (prefill and decode rows) and'),
    _edit('step-hist-scheduler-h-2',
          '    bool                 beside_decode_only() const;\n',
          '    bool                 beside_decode_only() const;\n    /* Step durations by kind (StepHistogram), as JSON; any thread. */\n    std::string          step_time_histogram() const { return step_hist_.json(); }\n',
          '    /* Step durations by kind (StepHistogram), as JSON; any thread. */'),
    _edit('step-hist-scheduler-h-3',
          '    DecodeFloor decode_floor_;\n',
          "    DecodeFloor decode_floor_;\n    StepHistogram step_hist_;      /* its own lock: an observer reads it without the scheduler's */\n",
          "    StepHistogram step_hist_;      /* its own lock: an observer reads it without the scheduler's */"),
))

CORE_SCHED_SCHEDULER_CPP = FilePatch(path="core/sched/scheduler.cpp", language="none", description="step_finished counts each step's duration under its kind", edits=(
    _edit('step-hist-scheduler-cpp-1',
          '                                  step_end.time_since_epoch()).count());\n',
          '                                  step_end.time_since_epoch()).count());\n    step_hist_.add(plan_.phase == RAD_PHASE_DECODE ? StepHistogram::Decode\n                   : plan_.phase == RAD_PHASE_MIXED ? StepHistogram::Mixed : StepHistogram::Prefill, ns);\n',
          '    step_hist_.add(plan_.phase == RAD_PHASE_DECODE ? StepHistogram::Decode'),
))

CORE_SERVER_IFACE_H = FilePatch(path="core/server/iface.h", language="none", description="IScheduler::step_time_histogram", edits=(
    _edit('step-hist-iface-h-1',
          '    virtual SchedMetrics metrics() const = 0;\n',
          '    virtual SchedMetrics metrics() const = 0;\n    /* Step durations by kind as JSON (StepHistogram, sched/scheduler.h), or empty. */\n    virtual std::string step_time_histogram() const { return {}; }\n',
          '    /* Step durations by kind as JSON (StepHistogram, sched/scheduler.h), or empty. */'),
))

CORE_SERVER_ADAPTERS_H = FilePatch(path="core/server/adapters.h", language="none", description="the scheduler's histogram through the adapter", edits=(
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
          '        CHECK_EQ(out.size(), on ? (size_t)3 : (size_t)0);\n    }\n}\n',
          '        CHECK_EQ(out.size(), on ? (size_t)3 : (size_t)0);\n    }\n}\n\n/* Step durations by kind (StepHistogram, sched/scheduler.h): every timed step is counted once, under its kind, in a bin of 1% that\n * holds its duration. */\nTEST(the_step_time_histogram_counts_every_step_by_kind) {\n    using H = rad::StepHistogram;\n    CHECK_EQ(H::bin(999), 0);\n    CHECK_EQ(H::bin(1000), 1);\n    for (const int64_t ns : { (int64_t)21390000, (int64_t)345000000, (int64_t)7 * 1000 * 1000 * 1000 }) {\n        const int b = H::bin(ns);\n        const double lo = 1000.0 * std::pow(H::kRatio, b - 1), hi = lo * H::kRatio;\n        CHECK(lo <= (double)ns * 1.000001 && (double)ns < hi * 1.000001);\n    }\n    CHECK_EQ(H::bin(INT64_MAX), H::kBins - 1);\n    Fixture f;\n    f.build();\n    CHECK_OK(f.start());\n    f.submit(1100, 8);\n    for (int i = 0; i < 40 && f.sch.step(); ++i) {\n        f.commit_plain();\n        f.sch.step_finished();\n    }\n    const std::string j = f.sch.step_time_histogram();\n    auto total = [&](const char* kind) {\n        const size_t at = j.find(std::string("\\"") + kind + "\\":[");\n        int64_t n = 0;\n        CHECK(at != std::string::npos);\n        if (at == std::string::npos) return n;\n        for (size_t p = j.find(\'[\', at) + 1; j[p] != \']\';) {\n            const size_t comma = j.find(\',\', p), close = j.find(\']\', comma);\n            n += std::stoll(j.substr(comma + 1, close - comma - 1));\n            p = close + 1;\n            if (j[p] == \',\') ++p;\n        }\n        return n;\n    };\n    const SchedMetrics m = f.sch.metrics();\n    CHECK_EQ(total("decode"), m.steps_decode);\n    CHECK_EQ(total("mixed"), m.steps_mixed);\n    CHECK_EQ(total("prefill"), m.steps_prefill);\n    CHECK(m.steps_decode > 0 && m.steps_prefill + m.steps_mixed > 0);\n}\n',
          '/* Step durations by kind (StepHistogram, sched/scheduler.h): every timed step is counted once, under its kind, in a bin of 1% that'),
))

PATCHES = (CORE_SCHED_SCHEDULER_H, CORE_SCHED_SCHEDULER_CPP, CORE_SERVER_IFACE_H, CORE_SERVER_ADAPTERS_H, CORE_SERVER_DASHBOARD_CPP, TESTS_SCHED_TEST_CPP)
