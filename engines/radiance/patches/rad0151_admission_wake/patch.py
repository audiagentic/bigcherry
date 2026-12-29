"""Retry a whole restore when the cache has gained room, even with runners."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, before, after, guard):
    return Edit(id="wake-" + key, mode="replace", anchor=re.escape(before), text=after,
                guard=re.escape(guard), expect_matches=1, max_span_lines=before.count("\n") + 1)


STATE = FilePatch(path="core/sched/scheduler.h", language="none", description="declined restore state", edits=(
    edit("state", "    int64_t  restore_wait_free = -1;",
         "    int64_t  restore_wait_free = -1;\n"
         "    int64_t  restore_wait_reclaimable = -1;", "int64_t  restore_wait_reclaimable"),
))

ADMIT = FilePatch(path="core/sched/scheduler.cpp", language="none", description="restore room across cached groups", edits=(
    edit("init", "    s.restore_wait_free = -1;\n    s.restore_cut = false;",
         "    s.restore_wait_free = -1;\n    s.restore_wait_reclaimable = -1;\n    s.restore_cut = false;",
         "s.restore_wait_reclaimable = -1;\n    s.restore_cut = false;"),
    edit("reset", "        s.restore_wait_free = -1;\n        s.restore_cut = rr == RestoreResult::Cut;",
         "        s.restore_wait_free = -1;\n        s.restore_wait_reclaimable = -1;\n"
         "        s.restore_cut = rr == RestoreResult::Cut;",
         "s.restore_wait_reclaimable = -1;\n        s.restore_cut = rr"),
    edit("free", "        int64_t avail_free = INT64_MAX;",
         "        int64_t avail_free = INT64_MAX, min_room = INT64_MAX;", "min_room = INT64_MAX;"),
    edit("room", "            for (int32_t g : cg) avail_free = std::min(avail_free, kv_->free_blocks(g));",
         "            for (int32_t g : cg) {\n"
         "                avail_free = std::min(avail_free, kv_->free_blocks(g));\n"
         "                const int64_t reclaimable = kv_->total_blocks(g) - kv_->held_blocks(g) + kv_->cache_only_blocks(g);\n"
         "                min_room = std::min(min_room, reclaimable);\n"
         "            }", "min_room = std::min(min_room, reclaimable)"),
    edit("retry", "avail_free <= s.restore_wait_free) {",
         "avail_free <= s.restore_wait_free &&\n"
         "                min_room <= s.restore_wait_reclaimable) {", "min_room <= s.restore_wait_reclaimable"),
    edit("ask", "        const RestoreResult rr = pc_->restore(r, whole_only);",
         '        if (hold_for_runners && s.restore_wait_free >= 0)\n'
         '            RAD_DEBUG("admit %llu: retry restore free=%lld reclaimable=%lld",\n'
         '                      (unsigned long long)r.id, (long long)avail_free, (long long)min_room);\n'
         '        const RestoreResult rr = pc_->restore(r, whole_only);', 'retry restore free='),
    edit("decline", '            RAD_DEBUG("admit %llu: the restore waits for active runner(s) to free KV room",\n                      (unsigned long long)r.id);',
         '            RAD_DEBUG("admit %llu: the restore waits for active runner(s) to free KV room free=%lld reclaimable=%lld",\n                      (unsigned long long)r.id, (long long)avail_free, (long long)min_room);',
         'KV room free='),
    edit("remember", "            if (hold_for_runners) s.restore_wait_free = avail_free;",
         "            if (hold_for_runners) {\n"
         "                s.restore_wait_free = avail_free;\n"
         "                s.restore_wait_reclaimable = min_room;\n"
         "            }", "s.restore_wait_reclaimable = min_room"),
))

TEST = FilePatch(path="tests/sched_test.cpp", language="none", description="real cache and scheduler", edits=(
    Edit(id="wake-test", anchor=r"\Z", mode="insert_after", expect_matches=1, max_span_lines=1,
         text='\n#include "tests/admission_wake.inc"\n', guard='admission_wake[.]inc'),
))

PATCHES = (STATE, ADMIT, TEST)
