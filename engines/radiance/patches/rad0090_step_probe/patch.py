"""RSC30: native, disabled-by-default, all-rank asynchronous persistent step probe."""
from __future__ import annotations

from pathlib import Path
import re

from bigcherry.patcher import Edit, FilePatch

HERE = Path(__file__).resolve().parent

def _after(id: str, anchor: str, text: str, marker: str) -> Edit:
    return Edit(id=id, anchor=re.escape(anchor), mode="insert_after",
                text=text, guard=re.escape(marker), expect_matches=1,
                max_span_lines=max(4, anchor.count("\n") + 2),
                rationale="RSC30: exact native source seam; fail on pin drift")

def _before(id: str, anchor: str, text: str, marker: str) -> Edit:
    return Edit(id=id, anchor=re.escape(anchor), mode="insert_before",
                text=text, guard=re.escape(marker), expect_matches=1,
                max_span_lines=max(4, anchor.count("\n") + 2),
                rationale="RSC30: exact native source seam; fail on pin drift")

SPEC = (HERE / "step_probe_spec.h.src").read_text(encoding="utf-8")
LOGIC = (HERE / "step_probe_logic.inc.src").read_text(encoding="utf-8")

PATCHES = (
    FilePatch(path="core/step_probe_spec.h", create=True, language="none",
              description="Strict step probe native grammar and log format", edits=(
        Edit(id="step-probe-header", anchor=r"\A", mode="insert_after", text=SPEC,
             guard=r"RSC30 level-1 step probe:", expect_matches=1, max_span_lines=2,
             rationale="Dedicated header for shared config and unit tests"),
    )),
    FilePatch(path="core/rad_core.h", language="none",
              description="Native opt-in Config field", edits=(
        _before("probe-config", "    std::string tune_pin;\n",
                "    std::string step_probe; /* RSC30_STEP_PROBE_CONFIG: empty means disabled */\n",
                "RSC30_STEP_PROBE_CONFIG"),
    )),
    FilePatch(path="core/config.cpp", language="none",
              description="Native CLI parse, help and explain", edits=(
        _after("probe-include", '#include "rad_core.h"\n',
               '#include "step_probe_spec.h" /* RSC30_STEP_PROBE_INCLUDE */\n',
               "RSC30_STEP_PROBE_INCLUDE"),
        _before("probe-help", '    { "--tune-pin",           "SPEC",',
                '    { "--step-probe", "SPEC", "RSC30 lab-only: hash PERSIST buffers per rank/step;\\n"\n'
                '                         "buffers=name[,name];rows=N;bytes=N;ranks=all;steps=log" }, /* RSC30_STEP_PROBE_HELP */\n',
                "RSC30_STEP_PROBE_HELP"),
        _before("probe-parse", '        else if (S("--tune-pin")) {',
                '        else if (S("--step-probe")) { /* RSC30_STEP_PROBE_PARSE */\n'
                '            if (!(v = need(i))) return RAD_E_INVAL;\n'
                '            StepProbeSpec spec;\n'
                '            std::string why;\n'
                '            if (!StepProbeSpec::parse(v, &spec, &why)) {\n'
                '                RAD_ERR("--step-probe: %s", why.c_str());\n'
                '                return RAD_E_INVAL;\n'
                '            }\n'
                '            c->step_probe = v;\n'
                '        }\n',
                "RSC30_STEP_PROBE_PARSE"),
        _before("probe-explain", '    { "--tune-pin",           [](const Config& c) {',
                '    { "--step-probe", [](const Config& c) { /* RSC30_STEP_PROBE_EXPLAIN */\n'
                '          return c.step_probe.empty() ? std::string("off") : c.step_probe; } },\n',
                "RSC30_STEP_PROBE_EXPLAIN"),
    )),
    FilePatch(path="tests/config_test.cpp", language="none",
              description="Offline parse and line-format tests", edits=(
        _after("probe-test-include", '#include "rad_core.h"\n',
               '#include "step_probe_spec.h" /* RSC30_STEP_PROBE_TEST_INCLUDE */\n',
               "RSC30_STEP_PROBE_TEST_INCLUDE"),
        _before("probe-test-cases", '/* ================================================================== the shape of the call */',
                r'''/* RSC30_STEP_PROBE_TEST: card-free parse, refusal, lifetime and fake-step format. */
TEST(rsc30_step_probe_spec_and_line) {
    Config cfg;
    CHECK(cfg.step_probe.empty());
    const char* valid = "buffers=h,rank1.logits;rows=2;bytes=16384;ranks=all;steps=log";
    CHECK_OK(parse({ "--step-probe", valid }, &cfg));
    CHECK_EQ(cfg.step_probe, std::string(valid));
    StepProbeSpec spec; std::string why;
    CHECK(StepProbeSpec::parse(valid, &spec, &why));
    CHECK_EQ(spec.buffers.size(), size_t(2));
    CHECK_EQ(spec.rows, int64_t(2));
    CHECK_EQ(spec.bytes, int64_t(16384));
    for (const char* bad : {
        "", "buffers=h;rows=1;bytes=8192;ranks=all",
        "buffers=h;rows=0;bytes=8192;ranks=all;steps=log",
        "buffers=h;rows=-1;bytes=8192;ranks=all;steps=log",
        "buffers=h;rows=1;bytes=0;ranks=all;steps=log",
        "buffers=h;rows=1x;bytes=8192;ranks=all;steps=log",
        "buffers=h;rows=1;bytes=999999999999999999999999;ranks=all;steps=log",
        "buffers=h,h;rows=1;bytes=8192;ranks=all;steps=log",
        "buffers=h,;rows=1;bytes=8192;ranks=all;steps=log",
        "buffers=h;rows=1;bytes=8192;ranks=0;steps=log",
        "buffers=h;rows=1;bytes=8192;ranks=all;steps=none",
        "buffers=h;rows=1;bytes=8192;ranks=all;steps=log;extra=yes",
        "buffers=h\nbad;rows=1;bytes=8192;ranks=all;steps=log"
    }) CHECK_EQ(parse_fresh({ "--step-probe", bad }), RAD_E_INVAL);
    CHECK(step_probe_persistent(RAD_BUF_PERSIST, RAD_DOMAIN_DEVICE));
    CHECK(!step_probe_persistent(RAD_BUF_TRANSIENT, RAD_DOMAIN_DEVICE));
    CHECK(!step_probe_persistent(RAD_BUF_DERIVED, RAD_DOMAIN_DEVICE));
    CHECK(!step_probe_persistent(RAD_BUF_PERSIST, RAD_DOMAIN_HOST));
    CHECK_EQ(step_probe_line(7, "decode", 1, 1, "2:1:100", 2, "h", "bf16",
                             1, 4096, 0xf0ull),
             std::string("probe step=7 phase=decode n_seq=1 n_tok=1 seqs=[2:1:100] "
                         "rank=2 buf=h dtype=bf16 rows=1 n=4096 hash=00000000000000f0"));
}

''',
                "RSC30_STEP_PROBE_TEST"),
        _after("probe-test-inventory", '        { "--max-source-pixels", { "1000000" } },\n',
               '        { "--step-probe", { "buffers=h;rows=1;bytes=8192;ranks=all;steps=log" } }, /* RSC30_STEP_PROBE_INVENTORY */\n',
               "RSC30_STEP_PROBE_INVENTORY"),
    )),
    FilePatch(path="core/engine_priv.h", language="none",
              description="Per-rank pinned host slot and event lifetime", edits=(
        _after("probe-priv-include", '#include "engine.h"\n',
               '#include "step_probe_spec.h" /* RSC30_STEP_PROBE_PRIV_INCLUDE */\n',
               "RSC30_STEP_PROBE_PRIV_INCLUDE"),
        _after("probe-priv-copy", 'namespace rad {\n',
               r'''
/* RSC30_STEP_PROBE_COPY: a pinned host destination and event owned by one rank. */
struct StepProbeCopy {
    int device = -1;
    rad_buf buf = 0;
    std::string name;
    uint32_t dtype = 0;
    int64_t n = 0;
    int64_t rows = 0;
    void* host = nullptr;
    RadEvent event = nullptr;
    StepProbeCopy() = default;
    StepProbeCopy(const StepProbeCopy&) = delete;
    StepProbeCopy& operator=(const StepProbeCopy&) = delete;
    ~StepProbeCopy();
};

''',
               "RSC30_STEP_PROBE_COPY"),
        _after("probe-priv-rank", '    Sampler   sampler;          /* one per rank: each samples its own vocab shard (spec §9) */\n',
               '    /* RSC30_STEP_PROBE_RANK: empty and free when disabled. */\n'
               '    std::vector<std::unique_ptr<StepProbeCopy>> step_probe;\n'
               '    int probe_open(const StepProbeSpec& spec);\n'
               '    int probe_issue();\n'
               '    int probe_take(int step, const std::string& phase, int64_t n_seq,\n'
               '                   int64_t n_tok, const std::string& seqs);\n',
               "RSC30_STEP_PROBE_RANK"),
    )),
    FilePatch(path="core/engine_bringup.cpp", language="none",
              description="Validate and allocate all-rank probe slots during model start", edits=(
        _after("probe-open", '    seal_base_weights();\n',
               r'''    /* RSC30_STEP_PROBE_OPEN: reject non-PERSIST and unknown names before serving. */
    if (!cfg_.step_probe.empty()) {
        StepProbeSpec spec;
        std::string why;
        if (!StepProbeSpec::parse(cfg_.step_probe, &spec, &why)) {
            RAD_ERR("--step-probe: %s", why.c_str());
            return RAD_E_INVAL;
        }
        for (auto& rk : ranks_) {
            if (rad_dev_set(rk->device) < 0) return RAD_E_DEVICE;
            const int ps = rk->probe_open(spec);
            if (ps < 0) return ps;
        }
        if (!ranks_.empty() && rad_dev_set(ranks_[0]->device) < 0) return RAD_E_DEVICE;
        RAD_INFO("step probe enabled: %s", cfg_.step_probe.c_str());
    }
''',
               "RSC30_STEP_PROBE_OPEN"),
    )),
    FilePatch(path="core/engine_probe.cpp", language="none",
              description="All-rank async samples and post-wait FNV-1a logging", edits=(
        _before("probe-logic", '}  /* namespace rad */',
                "\n" + LOGIC + "\n", "RSC30: level-1 managed asynchronous step probe."),
    )),
    FilePatch(path="core/engine.cpp", language="none",
              description="Capture step identity and order copies ahead of next-step issue", edits=(
        _before("probe-shape", '        static const bool log_steps = std::getenv("RADIANCE_LOG_STEPS") != nullptr;\n',
                r'''        /* RSC30_STEP_PROBE_SHAPE: snapshot the plan before commit changes its entries. */
        std::string probe_phase, probe_seqs;
        if (!cfg_.step_probe.empty()) {
            probe_phase = b->phase == RAD_PHASE_PREFILL ? "prefill" :
                          b->phase == RAD_PHASE_DECODE ? "decode" : "MIXED";
            for (size_t i = 0; i < plan.e.size(); ++i) {
                const StepEntry& e = plan.e[i];
                probe_seqs += fmt("%s%d:%d:%d", i ? "," : "", e.slot, e.n_tokens, e.ctx_len);
            }
            RAD_INFO("probe-step step=%d phase=%s n_seq=%lld n_tok=%lld seqs=[%s]",
                     b->step, probe_phase.c_str(), (long long)b->n_seq,
                     (long long)b->n_tok, probe_seqs.c_str());
        }
''',
                "RSC30_STEP_PROBE_SHAPE"),
        _after("probe-issue", '        if (t_on) phase_mark(PH_SAVE);\n',
               r'''        /* RSC30_STEP_PROBE_ISSUE: after trunk ops and before drafter/issue_ahead.
         * Stream ordering preserves the just-written state, even when future steps reuse it. */
        if (!cfg_.step_probe.empty()) {
            for (auto& rk : ranks_) {
                if (rad_dev_set(rk->device) < 0) return fail_loop(RAD_E_DEVICE);
                st = rk->probe_issue();
                if (st < 0) return fail_loop(st);
            }
            if (!ranks_.empty() && rad_dev_set(ranks_[0]->device) < 0)
                return fail_loop(RAD_E_DEVICE);
        }
''',
               "RSC30_STEP_PROBE_ISSUE"),
        _before("probe-take", '        /* Buffer probe after the trunk step; drafters dump after their own passes. */\n',
                r'''        /* RSC30_STEP_PROBE_TAKE: only after collect_step's existing event wait.
         * Other ranks' host-visible events are observed now, not inside the forward pass. */
        if (!cfg_.step_probe.empty()) {
            for (auto& rk : ranks_) {
                if (rad_dev_set(rk->device) < 0) return fail_loop(RAD_E_DEVICE);
                st = rk->probe_take(b->step, probe_phase, b->n_seq, b->n_tok, probe_seqs);
                if (st < 0) return fail_loop(st);
            }
            if (!ranks_.empty() && rad_dev_set(ranks_[0]->device) < 0)
                return fail_loop(RAD_E_DEVICE);
        }
''',
                "RSC30_STEP_PROBE_TAKE"),
    )),
)
