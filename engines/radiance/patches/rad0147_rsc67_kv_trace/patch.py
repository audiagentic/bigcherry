"""RSC67: the KV traffic recorder's hooks. The recorder is BigCherry's components/kv-cache (trace_record.cpp, the
scheduler's side in engine/trace_hooks.cpp); the engine gets two options and one call at each of: arrival, a real
admission, snapshot demand, first token and release. With no --kv-trace each is a null test."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(tag: str, old: str, new: str, guard: str, *, sites: int = 1) -> Edit:
    return Edit(id="kv-trace-" + tag, anchor=re.escape(old), mode="replace" if sites == 1 else "replace_all",
                text=new, guard=re.escape(guard), expect_matches=sites, max_span_lines=old.count("\n") + 1,
                rationale="RSC67: the shortest unique text at the point the recorder observes.")


def _file(path: str, description: str, *edits: Edit) -> FilePatch:
    return FilePatch(path=path, language="none", description=description, edits=edits)


_INCLUDE = 'include("${BC_KV_CACHE_CMAKE}")\n'
CMAKE = _file(
    "core/CMakeLists.txt",
    "compile the recorder and its test",
    _edit("cmake", _INCLUDE, _INCLUDE + """# BigCherry RSC67: the KV traffic recorder, beside the cache methods.
get_filename_component(_bc_kv "${BC_KV_CACHE_CMAKE}" DIRECTORY)
target_sources(rad_core PRIVATE "${_bc_kv}/trace_record.cpp" "${_bc_kv}/engine/trace_hooks.cpp")
if(RAD_BUILD_TESTS)
  add_executable(bc_kv_trace_record_test "${_bc_kv}/tests/trace_record_test.cpp")
  target_link_libraries(bc_kv_trace_record_test PRIVATE rad_core)
endif()
""", "# BigCherry RSC67: the KV traffic recorder"),
)

TESTS_CMAKE = _file(
    "tests/CMakeLists.txt",
    "register the recorder test",
    Edit(id="kv-trace-tests-cmake", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='if(TARGET bc_kv_trace_record_test)\n  add_test(NAME bc_kv_trace_record_test COMMAND bc_kv_trace_record_test)\n  set_tests_properties(bc_kv_trace_record_test PROPERTIES ENVIRONMENT "ROCR_VISIBLE_DEVICES=-1")\nendif()\n',
         guard=re.escape('if(TARGET bc_kv_trace_record_test)'),
         rationale="registered at the end, so no upstream change can move it"),
)

CORE_H = _file(
    "core/rad_core.h",
    "Config.kv_trace",
    _edit("config", "    std::string kv_cache_method;              /* the host tier's cache method; empty is the default */\n",
          """    std::string kv_cache_method;              /* the host tier's cache method; empty is the default */
    std::string kv_trace;                     /* --kv-trace: where to record request shapes; empty is off */
    int64_t     kv_trace_max_mib = 0;         /* --kv-trace-max-mib: where recording stops */
""", "std::string kv_trace;"),
)

CONFIG_CPP = _file(
    "core/config.cpp",
    "--kv-trace and --kv-trace-max-mib",
    _edit("options", '        opt_custom("--lora", "ADAPTER",\n',
          """        opt_str("--kv-trace", "DIR",
                "record the shape of each request's KV cache traffic (block numbers,\\n"
                "                                    lengths and times; no text or token ids) in a\\n"
                "                                    file under DIR, for offline replay", &Config::kv_trace),
        opt_int_z("--kv-trace-max-mib", "N",
                "stop recording at this size; required with --kv-trace",
                &Config::kv_trace_max_mib, 0, INT64_MAX >> 20, "0 (off)"),

        opt_custom("--lora", "ADAPTER",
""", 'opt_str("--kv-trace", "DIR",'),
    _edit("pair", "    if (c->radiance_home.empty()) {\n",
          """    if (!c->kv_trace.empty() && c->kv_trace_max_mib <= 0) {
        RAD_ERR("--kv-trace needs --kv-trace-max-mib");
        return RAD_E_INVAL;
    }
    if (c->radiance_home.empty()) {
""", "--kv-trace needs --kv-trace-max-mib"),
)

CONFIG_TEST = _file(
    "tests/config_test.cpp",
    "legal values for the two options in the exhaustive config test",
    Edit(id="rad0147-options",
         anchor=re.escape("const std::map<std::string, std::vector<std::string>> v = {\n"),
         mode="insert_after", text='#include "bc_rad0147_options.inc"\n', guard=re.escape('#include "bc_rad0147_options.inc"'),
         expect_matches=1, max_span_lines=2,
         rationale="our option values come first in the table, from our own file"),
)

SCHEDULER_H = _file(
    "core/sched/scheduler.h",
    "the recorder's member and the scheduler's calls into it",
    _edit("forward", "namespace rad {\n", "namespace bc::kv_trace { class Recorder; }\n\nnamespace rad {\nclass IdleTiers;\n",
          "namespace bc::kv_trace { class Recorder; }"),
    _edit("open-declaration", "    int  init(Program& prog, const Config& cfg, IKVManager* kv, IPrefixCache* pc,\n",
          "    void trace_open(const IdleTiers& tiers, int64_t copy_limit, int64_t copy_beside, const char* checkpoint_policy);\n"
          "    int  init(Program& prog, const Config& cfg, IKVManager* kv, IPrefixCache* pc,\n",
          "void trace_open(const IdleTiers& tiers, int64_t copy_limit, int64_t copy_beside, const char* checkpoint_policy);"),
    _edit("members", "    void release_locked(SchedReq& s);\n",
          """    void release_locked(SchedReq& s);
    /* BigCherry RSC67, components/kv-cache/engine/trace_hooks.cpp. Null with no --kv-trace. */
    std::shared_ptr<bc::kv_trace::Recorder> trace_;
    int64_t trace_step() const;
    void    trace_arrival(const Request& r);
    void    trace_admission(const Request& r);
    void    trace_snapshot(const Request& r, int64_t position);
    void    trace_first_token(const Request& r);
    void    trace_release(const Request& r);
""", "std::shared_ptr<bc::kv_trace::Recorder> trace_;"),
)

SCHEDULER_CPP = _file(
    "core/sched/scheduler.cpp",
    "the recorder's calls",
    _edit("arrival", "    queue_insert(waiting_, slot);\n    return RAD_OK;\n",
          "    queue_insert(waiting_, slot);\n    if (trace_) trace_arrival(*s.req);\n    return RAD_OK;\n",
          "if (trace_) trace_arrival(*s.req);"),
    _edit("admission", "        pc_->note_adopted(r);\n        r.cache_counted = r.n_cached;\n    }\n",
          "        pc_->note_adopted(r);\n        r.cache_counted = r.n_cached;\n    }\n"
          "    if (trace_) trace_admission(r);\n", "if (trace_) trace_admission(r);"),
    _edit("snapshot", "    if (pc_->reserve_checkpoint(r, pos, &cs) < 0 || cs < 0) return;\n",
          "    if (trace_) trace_snapshot(r, pos);\n"
          "    if (pc_->reserve_checkpoint(r, pos, &cs) < 0 || cs < 0) return;\n", "if (trace_) trace_snapshot(r, pos);"),
    _edit("first-token", "if (!s.first_tok_us) s.first_tok_us = mono_us();",
          "if (!s.first_tok_us) { s.first_tok_us = mono_us(); if (trace_) trace_first_token(r); }",
          "if (trace_) trace_first_token(r);", sites=3),
    _edit("release", "void Scheduler::release_locked(SchedReq& s) {\n",
          "void Scheduler::release_locked(SchedReq& s) {\n    if (trace_ && s.req) trace_release(*s.req);\n",
          "if (trace_ && s.req) trace_release(*s.req);"),
)

_START_SCHEDULER = "        RAD_TRY(sched_.init(ranks_[0]->program, cfg_, kv_iface_.get(), pc_iface_.get(), rio, &geo_));\n"
ENGINE_CPP = _file(
    "core/engine.cpp",
    "record the configured tier's copy budget and checkpoint policy at scheduler startup",
    _edit("open", _START_SCHEDULER, _START_SCHEDULER + """        sched_.trace_open(ranks_[0]->tiers, pump_ ? pump_->max_copy : 0,
                          pump_ ? pump_->max_beside : 0,
                          !cfg_.kv_trace.empty() && cfg_.prefix_cache ? ranks_[0]->prefix.policy().name() : nullptr);
""", "sched_.trace_open(ranks_[0]->tiers, pump_ ? pump_->max_copy : 0,"),
)

OPTIONS = FilePatch(path="tests/bc_rad0147_options.inc", language="none", create=True, description="rad0147 option values", edits=(
    Edit(id="rad0147-options-file", anchor=r"\A", mode="insert_after", guard=re.escape("/* rad0147: our option values, included in the first line of config_test's legal_values table. */"), text=(
    "/* rad0147: our option values, included in the first line of config_test's legal_values table. */\n"
    '        { "--kv-trace", { "/tmp", "--kv-trace-max-mib", "64" } },\n'
    '        { "--kv-trace-max-mib", { "64" } },\n'
    )),
))

PATCHES = (CMAKE, TESTS_CMAKE, CORE_H, CONFIG_CPP, CONFIG_TEST, SCHEDULER_H, SCHEDULER_CPP, ENGINE_CPP, OPTIONS)
