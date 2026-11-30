"""RSC26: GET /sessions says how old its answer is, and ?fresh=1 reads the engine now."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str, rationale: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1, rationale=rationale)


FRONT_H = FilePatch(path="core/server/front.h", language="none", description="the /sessions reuse rule", edits=(
    _edit("sessions-fresh-decl",
          "    static bool dashboard_read(const HttpRequest& q);\n",
          "    static bool dashboard_read(const HttpRequest& q);\n"
          "    /* BC_RSC26_SESSIONS_FRESH_DECL: whether a /sessions answer read at `read_ns` may answer `q` at `now_ns`: within\n"
          "     * kSessionsKeepNs, unless the request asks for a fresh read (?fresh=1), as a client measuring the tiers must. */\n"
          "    static bool sessions_reusable(uint64_t read_ns, uint64_t now_ns, const HttpRequest& q);\n",
          "BC_RSC26_SESSIONS_FRESH_DECL", "beside dashboard_read"),
))

FRONT_CPP = FilePatch(path="core/server/front.cpp", language="none", description="?fresh=1 and the answer's age", edits=(
    _edit("sessions-fresh-def",
          "bool Front::dashboard_read(const HttpRequest& q) {\n",
          "bool Front::sessions_reusable(uint64_t read_ns, uint64_t now_ns, const HttpRequest& q) { /* BC_RSC26_SESSIONS_FRESH_DEF */\n"
          "    const auto f = q.query.find(\"fresh\");\n"
          "    if (f != q.query.end() && f->second != \"0\") return false;\n"
          "    return now_ns >= read_ns && now_ns - read_ns < kSessionsKeepNs;\n"
          "}\n\n"
          "bool Front::dashboard_read(const HttpRequest& q) {\n",
          "BC_RSC26_SESSIONS_FRESH_DEF", "before dashboard_read"),
    _edit("sessions-fresh-use",
          "                if (it != sessions_read_.end() && now - it->second.first < kSessionsKeepNs) {\n",
          "                if (it != sessions_read_.end() && sessions_reusable(it->second.first, now, q)) { /* BC_RSC26_SESSIONS_FRESH_USE */\n",
          "BC_RSC26_SESSIONS_FRESH_USE", "the reuse test in forward()"),
    _edit("sessions-fresh-age",
          '                    kept.set_header("Cache-Control", "no-store");\n',
          '                    kept.set_header("Cache-Control", "no-store");\n'
          '                    /* BC_RSC26_SESSIONS_FRESH_AGE: the answer is this many seconds old (RFC 9111 Age) and ms. */\n'
          '                    kept.set_header("Age", std::to_string((now - it->second.first) / 1000000000ull));\n'
          '                    kept.set_header("X-Radiance-Age-Ms", std::to_string((now - it->second.first) / 1000000ull));\n',
          "BC_RSC26_SESSIONS_FRESH_AGE", "the reused answer's headers"),
))

FRONT_TEST = FilePatch(path="tests/front_test.cpp", language="none", description="the /sessions reuse rule", edits=(
    Edit(id="sessions-fresh-test", anchor=re.escape("TEST(the_dashboards_reads_do_not_count_as_wanting_a_model) {"),
         mode="insert_before", text="""TEST(a_sessions_answer_is_reused_for_five_seconds_unless_a_fresh_read_is_asked) { /* BC_RSC26_SESSIONS_FRESH_TEST */
    HttpRequest q;
    q.method = "GET";
    q.path = "/sessions";
    const uint64_t s = 1000000000ull;
    CHECK(Front::sessions_reusable(10 * s, 10 * s, q));
    CHECK(Front::sessions_reusable(10 * s, 14 * s, q));
    CHECK(!Front::sessions_reusable(10 * s, 15 * s, q));
    CHECK(!Front::sessions_reusable(10 * s, 9 * s, q));
    q.query["fresh"] = "1";
    CHECK(!Front::sessions_reusable(10 * s, 10 * s, q));
    q.query["fresh"] = "0";
    CHECK(Front::sessions_reusable(10 * s, 11 * s, q));
}

""", guard=re.escape("BC_RSC26_SESSIONS_FRESH_TEST"), expect_matches=1, max_span_lines=1,
         rationale="a new test before the dashboard-read test"),
))

PATCHES = (FRONT_H, FRONT_CPP, FRONT_TEST)
