"""MRC09: on-demand typed recorder: rank-0 tier and scheduler metrics, admin GET,
model-directed Front without waking or caching. Experimental tier-offload only."""
from __future__ import annotations
import re
from bigcherry.patcher import Edit, FilePatch

def _edit(id, before, after, guard):
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after,
                guard=re.escape(guard), expect_matches=1,
                max_span_lines=before.count("\n") + 1,
                rationale="Exact native seam; mismatched upstream source requires review.")

PATCHES = (
    FilePatch(path='core/CMakeLists.txt', language="none", description="MRC09 recorder integration", edits=(
        _edit('recorder-cmake', 'include("${BC_KV_CACHE_CMAKE}")\n',
              'include("${BC_KV_CACHE_CMAKE}")\n# BigCherry MRC09: opt-in native recorder, compiled into the same core.\nif(NOT DEFINED BC_RECORDER_CMAKE)\n  message(FATAL_ERROR "MRC09: BC_RECORDER_CMAKE must name the recorder CMakeLists.txt")\nendif()\ninclude("${BC_RECORDER_CMAKE}")\n', 'MRC09: opt-in native recorder'),
    )),
    FilePatch(path='core/engine.cpp', language="none", description="MRC09 recorder integration", edits=(
        _edit('recorder-include', '#include "server/liveview.h"\n',
              '#include "server/liveview.h"\n#include "providers.h"\n#include "recorder.h"\n', '#include "providers.h"'),
        _edit('recorder-lifecycle', '    server::Deps d{};\n',
              '    server::Deps d{};\n    // One model-serving lifecycle, immutable for every pull of this instance.\n    static std::atomic<uint64_t> recorder_generation{0};\n    const uint64_t instance = recorder_generation.fetch_add(1, std::memory_order_relaxed) + 1;\n    if (!instance) return RAD_E_STATE;\n    bc::recorder::HostTierProvider tier_provider(\n        [this] { return ranks_.empty() ? IdleTiers::Stats{} : ranks_[0]->tiers.stats(); },\n        [this] { return !ranks_.empty() && ranks_[0]->tiers.host_on(); });\n    bc::recorder::SchedulerStepsProvider steps_provider(\n        [this] { return sched_.observed_metrics(); });\n    // The served identity, not a request-selected label, with schema-safe ASCII.\n    std::string recorder_model = "m_";\n    for (char ch : cfg_.served_model_name) {\n        const bool safe = (ch >= \'a\' && ch <= \'z\') ||\n                          (ch >= \'A\' && ch <= \'Z\') ||\n                          (ch >= \'0\' && ch <= \'9\') ||\n                          ch == \'_\' || ch == \'.\' || ch == \'-\';\n        recorder_model.push_back(safe ? ch : \'_\');\n    }\n    if (recorder_model.size() == 2) recorder_model += std::to_string(instance);\n    bc::recorder::Registry recorder(instance, instance, std::move(recorder_model));\n    try {\n        recorder.register_provider(tier_provider);\n        recorder.register_provider(steps_provider);\n        recorder.freeze();\n    } catch (const std::exception& e) {\n        RAD_ERR("recorder startup failed: %s", e.what());\n        return RAD_E_STATE;\n    }\n    RAD_INFO("recorder: worst-case snapshot size %zu bytes", recorder.worst_case_serialized_size());\n', 'static std::atomic<uint64_t> recorder_generation{0}'),
        _edit('recorder-dependency', '    d.sched = &sched_bridge;\n',
              '    d.sched = &sched_bridge;\n    d.recorder = &recorder;\n', '    d.recorder = &recorder;'),
    )),
    FilePatch(path='core/server/server.h', language="none", description="MRC09 recorder integration", edits=(
        _edit('recorder-forward', 'namespace rad {\nnamespace server {\n',
              'namespace bc { namespace recorder { class Registry; } }\n\nnamespace rad {\nnamespace server {\n', 'namespace bc { namespace recorder'),
        _edit('recorder-deps', 'struct Deps {\n',
              'struct Deps {\n    bc::recorder::Registry* recorder = nullptr; /* request-only, engine-owned */\n', 'bc::recorder::Registry* recorder'),
        _edit('recorder-handler', '    HttpResponse handle_sessions(const HttpRequest& req);\n',
              '    HttpResponse handle_sessions(const HttpRequest& req);\n    HttpResponse handle_recorder_snapshot(const HttpRequest& req);\n', '    HttpResponse handle_recorder_snapshot'),
    )),
    FilePatch(path='core/server/server.cpp', language="none", description="MRC09 recorder integration", edits=(
        _edit('recorder-include', '#include "server_priv.h"\n',
              '#include "server_priv.h"\n#include "recorder.h"\n', '#include "recorder.h"'),
        _edit('recorder-route', '    router_.get ("/sessions",            [this](const HttpRequest& q) { return handle_sessions(q); });\n',
              '    router_.get ("/sessions",            [this](const HttpRequest& q) { return handle_sessions(q); });\n    router_.get_guarded("/admin/recorder/snapshot", [this](const HttpRequest& q) { return handle_recorder_snapshot(q); });\n', 'router_.get_guarded("/admin/recorder/snapshot"'),
        _edit('recorder-handler', '/* Workers beyond the admission ceiling.',
              '// Direct on-demand snapshot: no timer, no scheduler-step hooks, no response reuse.\nHttpResponse Server::handle_recorder_snapshot(const HttpRequest& req) {\n    auto no_store = [](HttpResponse r) {\n        r.set_header("Cache-Control", "no-store");\n        return r;\n    };\n    if (opt_.api_key.empty() && !local_operator(req)) {\n        ApiError e;\n        e.status = 403;\n        e.type = "permission_error";\n        e.message = "recorder snapshots require operator access";\n        return no_store(error_response(e, req.peer));\n    }\n    if (!deps_.recorder) {\n        ApiError e;\n        e.status = 404;\n        e.type = "not_found_error";\n        e.message = "recorder unavailable for this model";\n        return no_store(error_response(e, req.peer));\n    }\n    try {\n        HttpResponse r = HttpResponse::json_body(200, deps_.recorder->capture());\n        r.content_type = "application/json";\n        r.set_header("Cache-Control", "no-store");\n        metrics_.observe_http(200);\n        return r;\n    } catch (...) {\n        ApiError e;\n        e.status = 500;\n        e.type = "internal_server_error";\n        e.message = "recorder capture failed";\n        return no_store(error_response(e, req.peer));\n    }\n}\n\n/* Workers beyond the admission ceiling.', 'HttpResponse Server::handle_recorder_snapshot(const HttpRequest& req)'),
    )),
    FilePatch(path='core/server/front.cpp', language="none", description="MRC09 recorder integration", edits=(
        _edit('recorder-read', '           p == "/server_info" || p == "/admin/control-vector" || p == "/admin/control-vectors";\n',
              '           p == "/server_info" || p == "/admin/control-vector" || p == "/admin/control-vectors" ||\n           p == "/admin/recorder/snapshot";\n', 'p == "/admin/recorder/snapshot"'),
    )),
    FilePatch(path='tests/front_test.cpp', language="none", description="MRC09 recorder integration", edits=(
        _edit("recorder-test-include", "#include \"server/front.h\"\n", "#include \"server/front.h\"\n#include \"recorder.h\"\n", "#include \"recorder.h\""),
        _edit('recorder-read-test', '"/server_info", "/admin/control-vector" }) {\n',
              '"/server_info", "/admin/control-vector", "/admin/recorder/snapshot" }) {\n', '"/admin/control-vector", "/admin/recorder/snapshot"'),
        _edit('recorder-endpoint-test', 'TEST(the_top_level_model_string_is_found_without_a_parse) {\n',
              '/* MRC09 recorder endpoint: model selection, no-wake reads, auth and no-store. */\nTEST(recorder_endpoint_is_operator_guarded_model_directed_and_uncached) {\n    struct P final : bc::recorder::Provider {\n        int reads = 0;\n        bc::recorder::ProviderDecl declaration() const override {\n            return {"test_recorder", 1, {{"count", bc::recorder::Type::U64, "entries",\n                bc::recorder::Kind::Counter, bc::recorder::Phase::Other,\n                bc::recorder::Better::Neutral, false}}};\n        }\n        bc::recorder::Outcome snapshot(bc::recorder::SnapshotWriter& out) override {\n            out.set(0, bc::recorder::Value{(uint64_t)++reads});\n            return {};\n        }\n    } p;\n    bc::recorder::Registry rec(7, 1, "TestModel");\n    rec.register_provider(p);\n    rec.freeze();\n    Fixture model(Fixture::Tweak{[&](ServerOptions&, Deps& d) {\n        d.recorder = &rec;\n    }});\n    Front f(TransportOptions{}, 0);\n    f.add("test-model", {}, 100, false);\n    f.add("parked", {}, 100, false);\n    f.attach("test-model", {}, model.srv.get());\n    int woken = 0;\n    f.set_demand([&](const std::string&) { ++woken; });\n    HttpRequest q;\n    q.method = "GET";\n    q.path = "/admin/recorder/snapshot";\n    q.query["model"] = "test-model";\n    const HttpResponse a = f.forward(q);\n    CHECK_EQ(a.status, 200);\n    CHECK(a.content_type.starts_with("application/json"));\n    CHECK(a.body.find("\\"engine_instance\\":7") != std::string::npos);\n    CHECK(a.body.find("\\"count\\":1") != std::string::npos);\n    CHECK(std::any_of(a.headers.begin(), a.headers.end(), [](const auto& h) {\n        return h.first == "Cache-Control" && h.second == "no-store";\n    }));\n    const HttpResponse b = f.forward(q);\n    CHECK_EQ(b.status, 200);\n    CHECK(b.body.find("\\"count\\":2") != std::string::npos);\n    CHECK(b.body != a.body); // one read per pull, no response reuse\n    CHECK_EQ(p.reads, 2);\n    q.raw_peer = "203.0.113.9:8811";\n    q.headers["Host"] = "localhost";\n    const HttpResponse denied = f.forward(q);\n    CHECK_EQ(denied.status, 403);\n    CHECK_EQ(p.reads, 2);\n    q = HttpRequest{};\n    q.method = "GET";\n    q.path = "/admin/recorder/snapshot";\n    q.query["model"] = "parked";\n    CHECK_EQ(f.forward(q).status, 409);\n    CHECK_EQ(woken, 0);\n    CHECK_EQ(p.reads, 2);\n    q.query["model"] = "absent-model";\n    CHECK(f.forward(q).status != 200);\n    CHECK_EQ(woken, 0);\n    CHECK_EQ(p.reads, 2);\n}\nTEST(the_top_level_model_string_is_found_without_a_parse) {\n', 'MRC09 recorder endpoint: model selection'),
                _edit('recorder-keyed-http-test', 'TEST(the_top_level_model_string_is_found_without_a_parse) {\n',
              '/* MRC09 keyed HTTP auth: the transport gate precedes the snapshot route. */\nTEST(recorder_snapshot_over_http_requires_the_api_key) {\n    struct P final : bc::recorder::Provider {\n        bc::recorder::ProviderDecl declaration() const override {\n            return {"test_auth", 1, {{"ok", bc::recorder::Type::Bool, "flag",\n                bc::recorder::Kind::Gauge, bc::recorder::Phase::Other,\n                bc::recorder::Better::Neutral, false}}};\n        }\n        bc::recorder::Outcome snapshot(bc::recorder::SnapshotWriter& out) override {\n            out.set(0, bc::recorder::Value{true});\n            return {};\n        }\n    } p;\n    bc::recorder::Registry rec(11, 3, "TestModel");\n    rec.register_provider(p);\n    rec.freeze();\n    Fixture model(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {\n        o.api_key = "local-test-secret";\n        d.recorder = &rec;\n    }});\n    TransportOptions opts;\n    opts.host = "127.0.0.1";\n    opts.port = 0;\n    opts.api_key = "local-test-secret";\n    struct Listener {\n        Front front;\n        std::thread thread;\n        explicit Listener(const TransportOptions& o) : front(o, 0) {}\n        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }\n    } listener(opts);\n    Front& front = listener.front;\n    front.add("test-model", {}, 100, false);\n    front.attach("test-model", {}, model.srv.get());\n    listener.thread = std::thread([&] { front.run(); });\n    for (int n = 0; n < 200 && !front.port(); ++n)\n        std::this_thread::sleep_for(std::chrono::milliseconds(5));\n    REQUIRE(front.port() > 0);\n    httplib::Client client("127.0.0.1", front.port());\n    client.set_read_timeout(2, 0);\n    const std::string path = "/admin/recorder/snapshot?model=test-model";\n    auto bad = client.Get(path);\n    REQUIRE(bad != nullptr);\n    CHECK_EQ(bad->status, 401);\n    auto good = client.Get(path, httplib::Headers{\n        {"Authorization", "Bearer local-test-secret"}});\n    REQUIRE(good != nullptr);\n    CHECK_EQ(good->status, 200);\n    CHECK(good->body.find("\\"engine_instance\\":11") != std::string::npos);\n    CHECK_EQ(good->get_header_value("Cache-Control"), std::string("no-store"));\n}\nTEST(the_top_level_model_string_is_found_without_a_parse) {\n', 'MRC09 keyed HTTP auth: the transport gate'),
        _edit('recorder-guard-test', '    q.method = "GET";    q.path = "/admin/control-vector"; CHECK(f.guarded_route(q));\n',
              '    q.method = "GET";    q.path = "/admin/control-vector"; CHECK(f.guarded_route(q));\n    q.path = "/admin/recorder/snapshot"; CHECK(f.guarded_route(q));\n', 'q.path = "/admin/recorder/snapshot"; CHECK(f.guarded_route(q));'),
    )),
    FilePatch(path="tests/CMakeLists.txt", language="none",
              description="Register recorder CTests after root enable_testing", edits=(
        _edit("recorder-test-registration",
              "if(TARGET bc_native_managed_test)\n",
              "get_filename_component(_bc_recorder_dir \"${BC_RECORDER_CMAKE}\" DIRECTORY)\n"
              "if(TARGET bc_recorder_test)\n"
              "  add_test(NAME bc_recorder_test COMMAND bc_recorder_test)\n"
              "  set_tests_properties(bc_recorder_test PROPERTIES ENVIRONMENT \"ROCR_VISIBLE_DEVICES=-1\")\n"
              "endif()\n"
              "if(TARGET bc_recorder_providers_test)\n"
              "  add_test(NAME bc_recorder_providers_test COMMAND bc_recorder_providers_test)\n"
              "  set_tests_properties(bc_recorder_providers_test PROPERTIES ENVIRONMENT \"ROCR_VISIBLE_DEVICES=-1\")\n"
              "  find_package(Python3 COMPONENTS Interpreter REQUIRED)\n"
              "  add_test(NAME bc_recorder_composed_wire COMMAND\n"
              "    \"${Python3_EXECUTABLE}\"\n"
              "    \"${_bc_recorder_dir}/tests/validate_providers_wire.py\"\n"
              "    \"$<TARGET_FILE:bc_recorder_providers_test>\")\n"
              "endif()\n"
              "if(TARGET bc_native_managed_test)\n",
              "if(TARGET bc_recorder_providers_test)"),
    )),
)
