"""RSC26: a restored entry the prefix cache cannot take back makes the restore a cut, and is counted."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str, rationale: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1, rationale=rationale)


KVTIER_H = FilePatch(path="core/mem/kvtier.h", language="none", description="the rebind_lost counter", edits=(
    _edit("rebind-lost-field",
          "        int64_t host_drops = 0, failures = 0, held_back = 0;\n",
          "        int64_t host_drops = 0, failures = 0, held_back = 0;\n"
          "        /* BC_RSC26_REBIND_LOST_FIELD: restored entries the prefix cache could not take back (their copy\n"
          "         * landed and counted as promoted, the request recomputes them). */\n"
          "        int64_t rebind_lost = 0;\n",
          "BC_RSC26_REBIND_LOST_FIELD", "next to the other move counters"),
    _edit("rebind-lost-note",
          "    void note_flush(int64_t ns)",
          "    void note_rebind_lost() { std::lock_guard lk(mu_); ++stats_.rebind_lost; }   /* BC_RSC26_REBIND_LOST_NOTE */\n"
          "    void note_flush(int64_t ns)",
          "BC_RSC26_REBIND_LOST_NOTE", "next to note_restore/note_flush"),
))

ENGINE = FilePatch(path="core/engine.cpp", language="none", description="a lost rebind cuts the restore", edits=(
    _edit("rebind-lost-engine",
          "                    ranks_[0]->tiers.forget(j.key);\n",
          "                    ranks_[0]->tiers.forget(j.key);\n"
          "                    /* BC_RSC26_REBIND_LOST: the chain is no longer whole from here; the request must not be told it\n"
          "                     * was, and the loss is counted apart from transfer failures. */\n"
          "                    ranks_[0]->tiers.note_rebind_lost();\n"
          "                    res = RestoreResult::Cut;\n",
          "BC_RSC26_REBIND_LOST", "the rebind-failure branch of restore_fn"),
))

IFACE = FilePatch(path="core/server/iface.h", language="none", description="export rebind_lost", edits=(
    _edit("rebind-lost-iface",
          "        int64_t held_back = 0;\n        int64_t host_bytes = 0;\n",
          "        int64_t held_back = 0;\n        int64_t host_bytes = 0;\n"
          "        int64_t rebind_lost = 0;   /* BC_RSC26_REBIND_LOST_IFACE: IdleTiers::Stats::rebind_lost */\n",
          "BC_RSC26_REBIND_LOST_IFACE", "TierCounters"),
))

ADAPTERS = FilePatch(path="core/server/adapters.h", language="none", description="export rebind_lost", edits=(
    _edit("rebind-lost-adapter",
          "        c.held_back = s.held_back;\n",
          "        c.held_back = s.held_back;\n"
          "        c.rebind_lost = s.rebind_lost;   /* BC_RSC26_REBIND_LOST_ADAPTER */\n",
          "BC_RSC26_REBIND_LOST_ADAPTER", "tier_counters()"),
))

DASHBOARD = FilePatch(path="core/server/dashboard.cpp", language="none", description="/sessions moved.rebind_lost", edits=(
    _edit("rebind-lost-sessions",
          '                   { "failures", c.failures } };\n',
          '                   { "failures", c.failures },\n'
          '                   { "rebind_lost", c.rebind_lost } };   /* BC_RSC26_REBIND_LOST_SESSIONS */\n',
          "BC_RSC26_REBIND_LOST_SESSIONS", "the moved block of /sessions"),
))

MEM_TEST = FilePatch(path="tests/mem_test.cpp", language="none", description="the rebind_lost counter", edits=(
    Edit(id="rebind-lost-test", anchor=re.escape("TEST(a_failed_restore_that_started_drops_the_entry) {"), mode="insert_before",
         text="""TEST(a_restored_entry_the_cache_could_not_take_back_is_counted_apart) { /* BC_RSC26_REBIND_LOST_TEST */
    IdleTiers t;
    CHECK_OK(t.configure(tier_config(4096, 1024)));
    t.note_used(bh(5), {50}, 0);
    copy_now(t);
    drop_now(t, bh(5));
    TierJob up;
    CHECK(t.plan_promote(bh(5), &up));
    up.blocks = {51};
    up.started = true;
    t.report(up, true);
    CHECK_EQ(t.stats().promoted, 1);
    t.forget(bh(5));
    t.note_rebind_lost();
    CHECK_EQ(t.stats().rebind_lost, 1);
    CHECK_EQ(t.stats().failures, 0);
    CHECK_EQ(t.stats().promoted, 1);
}

""", guard=re.escape("BC_RSC26_REBIND_LOST_TEST"), expect_matches=1, max_span_lines=1,
         rationale="a new test before the started-failure test"),
))

PATCHES = (KVTIER_H, ENGINE, IFACE, ADAPTERS, DASHBOARD, MEM_TEST)
