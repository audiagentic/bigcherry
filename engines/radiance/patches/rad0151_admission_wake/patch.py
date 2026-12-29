"""Retry a whole restore when the cache has gained room, even with runners."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, before, after, guard):
    return Edit(id="wake-" + key, mode="replace", anchor=re.escape(before), text=after,
                guard=re.escape(guard), expect_matches=1, max_span_lines=before.count("\n") + 1)


MEM = FilePatch(path="core/sched/mem_iface.h", language="none", description="successful writebacks", edits=(
    edit("copies", "    virtual const std::vector<int32_t>& cached_groups() const = 0;",
         "    virtual int64_t landed_copies() const { return 0; }\n"
         "    virtual const std::vector<int32_t>& cached_groups() const = 0;", "virtual int64_t landed_copies()"),
    edit("binding", "    const std::vector<int32_t>& cached_groups() const override { return m->cached_groups(); }",
         "    int64_t landed_copies() const override { return m->landed_copies(); }\n"
         "    const std::vector<int32_t>& cached_groups() const override { return m->cached_groups(); }",
         "int64_t landed_copies() const override"),
))

STATE = FilePatch(path="core/sched/scheduler.h", language="none", description="declined restore state", edits=(
    edit("state", "    int64_t  restore_wait_free = -1;",
         "    int64_t  restore_wait_free = -1;  // includes reclaimable cache blocks\n"
         "    int64_t  restore_wait_copies = 0;", "int64_t  restore_wait_copies"),
))

ADMIT = FilePatch(path="core/sched/scheduler.cpp", language="none", description="restore room across cached groups", edits=(
    edit("free", "        int64_t avail_free = INT64_MAX;",
         "        int64_t avail_free = INT64_MAX, raw_free = INT64_MAX;", "raw_free = INT64_MAX;"),
    edit("room", "            for (int32_t g : cg) avail_free = std::min(avail_free, kv_->free_blocks(g));",
         "            for (int32_t g : cg) {\n"
         "                raw_free = std::min(raw_free, kv_->free_blocks(g));\n"
         "                const int64_t reclaimable = kv_->total_blocks(g) - kv_->held_blocks(g) + kv_->cache_only_blocks(g);\n"
         "                avail_free = std::min(avail_free, reclaimable);\n"
         "            }", "avail_free = std::min(avail_free, reclaimable)"),
    edit("retry", "avail_free <= s.restore_wait_free) {",
         "avail_free <= s.restore_wait_free &&\n"
         "                pc_->landed_copies() == s.restore_wait_copies) {", "pc_->landed_copies() == s.restore_wait_copies"),
    edit("ask", "        const RestoreResult rr = pc_->restore(r, whole_only);",
         '        if (hold_for_runners && s.restore_wait_free >= 0)\n'
         '            RAD_DEBUG("admit %llu: retry restore free=%lld reclaimable=%lld",\n'
         '                      (unsigned long long)r.id, (long long)raw_free, (long long)avail_free);\n'
         '        const RestoreResult rr = pc_->restore(r, whole_only);', 'retry restore free='),
    edit("decline", '            RAD_DEBUG("admit %llu: the restore waits for active runner(s) to free KV room",\n                      (unsigned long long)r.id);',
         '            RAD_DEBUG("admit %llu: the restore waits for active runner(s) to free KV room free=%lld reclaimable=%lld",\n                      (unsigned long long)r.id, (long long)raw_free, (long long)avail_free);',
         'KV room free='),
    edit("remember", "            if (hold_for_runners) s.restore_wait_free = avail_free;",
         "            if (hold_for_runners) {\n"
         "                s.restore_wait_free = avail_free;\n"
         "                s.restore_wait_copies = pc_->landed_copies();\n"
         "            }", "s.restore_wait_copies = pc_->landed_copies()"),
))

TEST = FilePatch(path="tests/sched_test.cpp", language="none", description="real cache and scheduler", edits=(
    Edit(id="wake-test", anchor=r"\Z", mode="insert_after", expect_matches=1, max_span_lines=1,
         text='\n#include "tests/admission_wake.inc"\n', guard='admission_wake[.]inc'),
))

PATCHES = (MEM, STATE, ADMIT, TEST)
