"""RSC26: --kv-tier-verify off|sample|all. Each rank sums its part of a host-tier slot once the copy lands and
checks it before a restore reads it; a changed entry fails, is dropped and recomputed, and is counted on /sessions.
Replaces the RADIANCE_DEBUG_TIER_VERIFY variable."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale=("long-anchor: the hunk's whole old text, the shortest unique context: "
                           if before.count("\n") >= 6 else "the hunk's own context: ") + id)


# v2.5.0 draft: the 2.4.1 static-table help row (tier-verify-config-1), S() parse branch
# (tier-verify-config-2) and explain lambda (tier-verify-config-3) are one declarative kOpts
# entry; they merge into the single edit below, which keeps the same parse/show logic and all
# three BC_RSC26_TIER_VERIFY_* markers. Inserted between --prefix-cache-ttl and --lora.
CORE_CONFIG_CPP = FilePatch(path='core/config.cpp', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-config-1',
          '                &Config::prefix_cache_ttl, 0, INT32_MAX, "0 (never)"),\n        opt_bool("--prefix-cache-ttl-stop", "BOOL",\n',
          '                &Config::prefix_cache_ttl, 0, INT32_MAX, "0 (never)"),\n'
          '        opt_custom("--kv-tier-verify", "MODE",\n'
          '                "off (default), sample or all: sum each host-tier entry when its\\n"\n'
          '                "                                    copy lands and check it before a restore; a changed entry is\\n"\n'
          '                "                                    dropped and recomputed. sample checks one host slot in 16", /* BC_RSC26_TIER_VERIFY_HELP */\n'
          '                [](const char*, const char* v, Config* c, ParseCtx*) {   /* BC_RSC26_TIER_VERIFY_PARSE */\n'
          '                    const std::string m = v;\n'
          '                    if (m == "off") c->kv_tier_verify = 0;\n'
          '                    else if (m == "all") c->kv_tier_verify = 1;\n'
          '                    else if (m == "sample") c->kv_tier_verify = 16;\n'
          '                    else {\n'
          '                        RAD_ERR("--kv-tier-verify takes off, sample or all, not \'%s\'", v);\n'
          '                        return false;\n'
          '                    }\n'
          '                    return true;\n'
          '                },\n'
          '                [](const Config& c) {   /* BC_RSC26_TIER_VERIFY_EXPLAIN */\n'
          '                    return std::string(c.kv_tier_verify == 0 ? "off" : c.kv_tier_verify == 1 ? "all" : "sample");\n'
          '                }),\n'
          '        opt_bool("--prefix-cache-ttl-stop", "BOOL",\n',
          'BC_RSC26_TIER_VERIFY_HELP'),
))

CORE_ENGINE_BRINGUP_CPP = FilePatch(path='core/engine_kv.cpp', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-engine-bringup-1',
          '                        all = false;\n                        break;\n                    }\n                }\n                RAD_TRY(rad_dev_set(ranks_[0]->device));\n                if (!all) {\n',
          '                        all = false;\n                        break;\n                    }\n                    r->tierx.set_verify(cfg_.kv_tier_verify);   /* BC_RSC26_TIER_VERIFY_BRINGUP */\n                }\n                RAD_TRY(rad_dev_set(ranks_[0]->device));\n                if (!all) {\n',
          'BC_RSC26_TIER_VERIFY_BRINGUP'),
))

CORE_MEM_KVTIER_H = FilePatch(path='core/mem/kvtier.h', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-kvtier-1',
          "        /* BC_RSC26_REBIND_LOST_FIELD: restored entries the prefix cache could not take back (their copy\n         * landed and counted as promoted, the request recomputes them). */\n        int64_t rebind_lost = 0;\n        int64_t host_bytes = 0;\n        int64_t host_hits = 0;\n        /* Step-thread host time under the scheduler's lock: restores issued at admission, and\n",
          "        /* BC_RSC26_REBIND_LOST_FIELD: restored entries the prefix cache could not take back (their copy\n         * landed and counted as promoted, the request recomputes them). */\n        int64_t rebind_lost = 0;\n        /* BC_RSC26_TIER_VERIFY_TIERS: --kv-tier-verify. Each rank's check of its part of an entry before a\n         * restore counts once in `verify_checked`; a part that changed counts in `verify_failed`, and its\n         * entry is dropped. */\n        int64_t verify_checked = 0, verify_failed = 0;\n        int64_t host_bytes = 0;\n        int64_t host_hits = 0;\n        /* Step-thread host time under the scheduler's lock: restores issued at admission, and\n",
          'BC_RSC26_TIER_VERIFY_TIERS'),
    _edit('tier-verify-kvtier-2',
          '    void note_flush(int64_t ns)   { std::lock_guard lk(mu_); ++stats_.flushes;  stats_.flush_ns += ns; }\n',
          '    void note_verify(int64_t checked, int64_t failed) {   /* BC_RSC26_TIER_VERIFY_NOTE_TIERS */\n        std::lock_guard lk(mu_);\n        stats_.verify_checked += checked;\n        stats_.verify_failed += failed;\n    }\n    void note_flush(int64_t ns)   { std::lock_guard lk(mu_); ++stats_.flushes;  stats_.flush_ns += ns; }\n',
          '    void note_verify(int64_t checked, int64_t failed) {   /* BC_RSC26_TIER_VERIFY_NOTE_TIERS */\n        std::lock_guard lk(mu_);\n        stats_.verify_checked += checked;\n        stats_.verify_failed += failed;\n    }\n    void note_flush(int64_t ns)   { std::lock_guard lk(mu_); ++stats_.flushes;  stats_.flush_ns += ns; }'),
))

CORE_RAD_CORE_H = FilePatch(path='core/rad_core.h', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-rad-core-1',
          '    /* Seconds an unused conversation is kept in any tier (VRAM, host memory, its snapshots). 0\n     * keeps everything until the memory is needed. */\n    int64_t prefix_cache_ttl = 3600;\n    /* Older expired conversations are discarded as usual; when the last cached conversation would\n',
          '    /* Seconds an unused conversation is kept in any tier (VRAM, host memory, its snapshots). 0\n     * keeps everything until the memory is needed. */\n    int64_t prefix_cache_ttl = 3600;\n    /* BC_RSC26_TIER_VERIFY_CONFIG: --kv-tier-verify. 0 off, 1 every host-tier entry, n one host slot in n. */\n    int32_t kv_tier_verify = 0;\n    /* Older expired conversations are discarded as usual; when the last cached conversation would\n',
          'BC_RSC26_TIER_VERIFY_CONFIG'),
))

CORE_RUNTIME_TIEREXEC_CPP = FilePatch(path='core/runtime/tierexec.cpp', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-tierexec-1',
          '    verify_ = std::getenv("RADIANCE_DEBUG_TIER_VERIFY") != nullptr;\n    verify_rep_ = verify_ && !leader_ && rep_bytes_ > 0;\n',
          '    verify_ = verify_rep_ = false;   /* BC_RSC26_TIER_VERIFY_INIT: set_verify() */\n',
          'BC_RSC26_TIER_VERIFY_INIT'),
    _edit('tier-verify-tierexec-2',
          '    entry_bytes_ = 0;\n    rep_bytes_ = own_bytes_ = 0;\n    verify_ = verify_rep_ = false;\n    out_sum_.clear();\n    rep_sum_.clear();\n    enabled_ = false;\n    leader_ = false;\n',
          '    entry_bytes_ = 0;\n    rep_bytes_ = own_bytes_ = 0;\n    verify_ = verify_rep_ = false;\n    slot_sum_.clear();   /* BC_RSC26_TIER_VERIFY_CLOSE */\n    verify_every_ = 0;\n    verify_seen_ = 0;\n    rep_sum_.clear();\n    enabled_ = false;\n    leader_ = false;\n',
          'BC_RSC26_TIER_VERIFY_CLOSE'),
    _edit('tier-verify-tierexec-3',
          "/* One sum over the entry as the slot holds it: the replicated window, then this rank's own. */\nuint64_t TierExec::entry_sum(const char* slot) const {\n    const uint64_t h = tier_fnv(slot, rep_bytes_);\n    return tier_fnv_from(h, slot + slot_off_, own_bytes_);\n",
          '/* BC_RSC26_TIER_VERIFY_SUM: eight bytes a step (the byte-wise FNV above runs at about a byte a cycle,\n * too slow for a long conversation on the restore path), the tail byte-wise. */\nstatic uint64_t tier_sum_from(uint64_t h, const char* p, int64_t n) {\n    int64_t i = 0;\n    for (; i + 8 <= n; i += 8) {\n        uint64_t w;\n        std::memcpy(&w, p + i, 8);\n        h = (h ^ w) * 0x9E3779B97F4A7C15ull;\n        h ^= h >> 29;\n    }\n    return tier_fnv_from(h, p + i, n - i);\n',
          '/* BC_RSC26_TIER_VERIFY_SUM: eight bytes a step (the byte-wise FNV above runs at about a byte a cycle,\n * too slow for a long conversation on the restore path), the tail byte-wise. */\nstatic uint64_t tier_sum_from(uint64_t h, const char* p, int64_t n) {\n    int64_t i = 0;\n    for (; i + 8 <= n; i += 8) {\n        uint64_t w;\n        std::memcpy(&w, p + i, 8);\n        h = (h ^ w) * 0x9E3779B97F4A7C15ull;\n        h ^= h >> 29;\n    }\n    return tier_fnv_from(h, p + i, n - i);'),
    _edit('tier-verify-tierexec-3-part2',
          'void TierExec::verify_note(const BlockHash& key, const char* slot) {\n    if (!verify_ || !leader_ || !slot) return;\n    out_sum_[key] = entry_sum(slot);\n',
          "/* The part of the slot this rank wrote: the leader's is the replicated window and its own, a\n * follower's its own. */\nuint64_t TierExec::entry_sum(const char* slot) const {\n    const uint64_t h = leader_ ? tier_sum_from(1469598103934665603ull, slot, rep_bytes_)\n                               : 1469598103934665603ull;\n    return tier_sum_from(h, slot + slot_off_, own_bytes_);\n",
          "/* The part of the slot this rank wrote: the leader's is the replicated window and its own, a\n * follower's its own. */\nuint64_t TierExec::entry_sum(const char* slot) const {\n    const uint64_t h = leader_ ? tier_sum_from(1469598103934665603ull, slot, rep_bytes_)\n                               : 1469598103934665603ull;\n    return tier_sum_from(h, slot + slot_off_, own_bytes_);"),
    _edit('tier-verify-tierexec-3-part3',
          'void TierExec::verify_check(const BlockHash& key, const char* slot) {\n    if (!verify_ || !leader_ || !slot) return;\n    auto it = out_sum_.find(key);\n    if (it == out_sum_.end()) return;               /* never went out through this process */\n',
          'void TierExec::set_verify(int every) {\n    verify_every_ = every > 0 ? every : 0;\n    verify_ = verify_every_ > 0;\n    verify_rep_ = verify_ && !leader_ && rep_bytes_ > 0;\n    /* configure() has already allocated the buffers: a follower\'s scratch for the replicated\n     * groups is made here, or those groups are never compared. */\n    if (verify_rep_ && stage_ && !vrep_) {\n        (void)rad_dev_set(device_);\n        vrep_ = (char*)rad_dev_alloc(copy_idx_ * rep_bytes_, RAD_MEM_HOST_PINNED);\n        if (!vrep_) {\n            RAD_WARN("kv tiers: --kv-tier-verify: no pinned host memory (%s) for this rank\'s copy of "\n                     "the replicated groups, so they are not compared",\n                     humanb(copy_idx_ * rep_bytes_).c_str());\n            verify_rep_ = false;\n        }\n    }\n    slot_sum_.assign(verify_ && tiers_ ? (size_t)tiers_->arena().capacity() : 0, SlotSum{});\n}\n\nbool TierExec::verify_wants(int32_t host_slot) const {\n    return verify_ && host_slot >= 0 && (size_t)host_slot < slot_sum_.size() &&\n           host_slot % verify_every_ == 0;\n}\n\nvoid TierExec::verify_note(const BlockHash& key, int32_t host_slot) {\n    if (!verify_wants(host_slot)) return;\n    const char* slot = (const char*)tiers_->arena().at(host_slot);\n    SlotSum& s = slot_sum_[(size_t)host_slot];\n    s.set = slot != nullptr;\n    if (!slot) return;\n    s.key = key;\n    s.sum = entry_sum(slot);\n}\n\n/* False only when the slot holds a sum for this entry and the bytes no longer match it. */\nbool TierExec::verify_check(const BlockHash& key, int32_t host_slot) {\n    if (!verify_wants(host_slot)) return true;\n    const SlotSum& s = slot_sum_[(size_t)host_slot];\n    if (!s.set || !(s.key == key)) return true;     /* not copied out through this process */\n    const char* slot = (const char*)tiers_->arena().at(host_slot);\n    if (!slot) return true;\n    ++st_.verify_checked;\n',
          'void TierExec::set_verify(int every) {\n    verify_every_ = every > 0 ? every : 0;\n    verify_ = verify_every_ > 0;\n    verify_rep_ = verify_ && !leader_ && rep_bytes_ > 0;\n    /* configure() has already allocated the buffers: a follower\'s scratch for the replicated\n     * groups is made here, or those groups are never compared. */\n    if (verify_rep_ && stage_ && !vrep_) {\n        (void)rad_dev_set(device_);\n        vrep_ = (char*)rad_dev_alloc(copy_idx_ * rep_bytes_, RAD_MEM_HOST_PINNED);\n        if (!vrep_) {\n            RAD_WARN("kv tiers: --kv-tier-verify: no pinned host memory (%s) for this rank\'s copy of "\n                     "the replicated groups, so they are not compared",\n                     humanb(copy_idx_ * rep_bytes_).c_str());\n            verify_rep_ = false;\n        }\n    }\n    slot_sum_.assign(verify_ && tiers_ ? (size_t)tiers_->arena().capacity() : 0, SlotSum{});\n}\n\nbool TierExec::verify_wants(int32_t host_slot) const {\n    return verify_ && host_slot >= 0 && (size_t)host_slot < slot_sum_.size() &&\n           host_slot % verify_every_ == 0;\n}\n\nvoid TierExec::verify_note(const BlockHash& key, int32_t host_slot) {\n    if (!verify_wants(host_slot)) return;\n    const char* slot = (const char*)tiers_->arena().at(host_slot);\n    SlotSum& s = slot_sum_[(size_t)host_slot];\n    s.set = slot != nullptr;\n    if (!slot) return;\n    s.key = key;\n    s.sum = entry_sum(slot);\n}\n\n/* False only when the slot holds a sum for this entry and the bytes no longer match it. */\nbool TierExec::verify_check(const BlockHash& key, int32_t host_slot) {\n    if (!verify_wants(host_slot)) return true;\n    const SlotSum& s = slot_sum_[(size_t)host_slot];\n    if (!s.set || !(s.key == key)) return true;     /* not copied out through this process */\n    const char* slot = (const char*)tiers_->arena().at(host_slot);\n    if (!slot) return true;\n    ++st_.verify_checked;'),
    _edit('tier-verify-tierexec-3-part4',
          '    if (back == it->second) return;\n    RAD_ERR("kv tiers: the attention blocks for %s came back different (%016llx out, %016llx in); "\n            "the tier moved the wrong bytes",\n            key.str().c_str(), (unsigned long long)it->second, (unsigned long long)back);\n',
          '    if (back == s.sum) return true;\n    ++st_.verify_failed;\n    RAD_ERR("kv tiers: the part of host slot %d (%s) written from device %d changed after its copy "\n            "out landed (%016llx, now %016llx). The entry is dropped and the request recomputes it.",\n            (int)host_slot, key.str().c_str(), device_, (unsigned long long)s.sum,\n            (unsigned long long)back);\n    return false;\n',
          '    if (back == s.sum) return true;\n    ++st_.verify_failed;\n    RAD_ERR("kv tiers: the part of host slot %d (%s) written from device %d changed after its copy "\n            "out landed (%016llx, now %016llx). The entry is dropped and the request recomputes it.",\n            (int)host_slot, key.str().c_str(), device_, (unsigned long long)s.sum,\n            (unsigned long long)back);\n    return false;'),
    _edit('tier-verify-tierexec-4',
          '    if (q > 0 && verify_) {\n        for (const VerifyNote& v : verify_pending_) {\n            if (v.host_slot < 0) continue;\n            if (leader_)\n                verify_note(v.key, (const char*)tiers_->arena().at(v.host_slot));\n            else if (verify_rep_ && vrep_ && v.ord >= 0)\n                rep_sum_[v.key] = tier_fnv(vrep_ + v.ord * rep_bytes_, rep_bytes_);\n        }\n    }\n',
          '    if (q > 0 && verify_) {\n        for (const VerifyNote& v : verify_pending_) {\n            if (v.host_slot < 0) continue;\n            verify_note(v.key, v.host_slot);   /* BC_RSC26_TIER_VERIFY_NOTE: every rank, its own part */\n            if (!leader_ && verify_rep_ && vrep_ && v.ord >= 0)\n                rep_sum_[v.key] = tier_fnv(vrep_ + v.ord * rep_bytes_, rep_bytes_);\n        }\n    }\n',
          'BC_RSC26_TIER_VERIFY_NOTE'),
    _edit('tier-verify-tierexec-5',
          '    if (!from && !p2p_in && arena)\n        for (size_t i = 0; i < m; ++i)\n            verify_check(jobs[i].key, (const char*)arena->at(jobs[i].host_slot));\n',
          '    /* BC_RSC26_TIER_VERIFY_CHECK: before anything reads the slots. A failed entry still moves with\n     * its chain (the blocks are reserved and the followers go by them) and is failed below. */\n    std::vector<char> bad(m, 0);\n    if (!from && !p2p_in && arena)\n        for (size_t i = 0; i < m; ++i) bad[i] = !verify_check(jobs[i].key, jobs[i].host_slot);\n',
          'BC_RSC26_TIER_VERIFY_CHECK'),
    _edit('tier-verify-tierexec-6',
          '        if (st == RAD_OK) done = s + (size_t)c;\n    }\n    if (st != RAD_OK) warn_once("the restore into the pool", st);\n    for (size_t i = 0; i < done; ++i) (*ok)[i] = 1;\n    st_.bytes_in += (int64_t)done * entry_bytes_;\n\n    /* The reading step waits on the device; if the event cannot be enqueued, fall back to a host\n     * wait. */\n',
          '        if (st == RAD_OK) done = s + (size_t)c;\n    }\n    if (st != RAD_OK) warn_once("the restore into the pool", st);\n    for (size_t i = 0; i < done; ++i) (*ok)[i] = bad[i] ? 0 : 1;   /* BC_RSC26_TIER_VERIFY_FAIL */\n    st_.bytes_in += (int64_t)done * entry_bytes_;\n    /* BC_RSC26_TIER_VERIFY_COUNT: every rank\'s checks, into the shared policy\'s counters (/sessions). */\n    if (verify_) {\n        int64_t failed = 0;\n        for (size_t i = 0; i < m; ++i) failed += bad[i];\n        tiers_->note_verify(st_.verify_checked - verify_seen_, failed);\n        verify_seen_ = st_.verify_checked;\n    }\n\n    /* The reading step waits on the device; if the event cannot be enqueued, fall back to a host\n     * wait. */\n',
          'BC_RSC26_TIER_VERIFY_FAIL'),
))

CORE_RUNTIME_TIEREXEC_H = FilePatch(path='core/runtime/tierexec.h', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-tierexec-1',
          '    /* ---------------- RADIANCE_DEBUG_TIER_VERIFY, the replicated window ----------------\n',
          '    /* BC_RSC26_TIER_VERIFY_API: --kv-tier-verify. 0 is off, 1 checks every entry, n checks the entries\n     * in host slots that are a multiple of n. Set after configure() and before the first transfer. Each rank\n     * sums the part of a host slot it wrote once the copy has landed, and checks it again before a restore\n     * reads the slot; an entry whose bytes changed fails on that rank, so the engine drops it (the request\n     * recomputes) and never serves it. The sum is a 64-bit hash: a check of the host copy, not of the\n     * transfer back into the pool. */\n    void set_verify(int every);\n\n    /* ---------------- --kv-tier-verify, the replicated window ----------------\n',
          '    /* BC_RSC26_TIER_VERIFY_API: --kv-tier-verify. 0 is off, 1 checks every entry, n checks the entries\n     * in host slots that are a multiple of n. Set after configure() and before the first transfer. Each rank\n     * sums the part of a host slot it wrote once the copy has landed, and checks it again before a restore\n     * reads the slot; an entry whose bytes changed fails on that rank, so the engine drops it (the request\n     * recomputes) and never serves it. The sum is a 64-bit hash: a check of the host copy, not of the\n     * transfer back into the pool. */\n    void set_verify(int every);\n\n    /* ---------------- --kv-tier-verify, the replicated window ----------------'),
    _edit('tier-verify-tierexec-1-part2',
          "     * A replicated group's bytes are the plugin's claim. Under the variable a follower gathers the\n",
          "     * A replicated group's bytes are the plugin's claim. While verifying a follower gathers the\n",
          "     * A replicated group's bytes are the plugin's claim. While verifying a follower gathers the"),
    _edit('tier-verify-tierexec-2',
          "    struct Stats {\n        int64_t passes = 0, jobs = 0, bytes_out = 0, bytes_in = 0;\n        int64_t rep_checked = 0, rep_mismatch = 0;   /* verify_replicated's tallies */\n    };\n    const Stats& stats() const { return st_; }\n\n",
          "    struct Stats {\n        int64_t passes = 0, jobs = 0, bytes_out = 0, bytes_in = 0;\n        int64_t rep_checked = 0, rep_mismatch = 0;   /* verify_replicated's tallies */\n        int64_t verify_checked = 0, verify_failed = 0;   /* BC_RSC26_TIER_VERIFY_STATS: this rank's restore checks */\n    };\n    const Stats& stats() const { return st_; }\n\n",
          'BC_RSC26_TIER_VERIFY_STATS'),
    _edit('tier-verify-tierexec-3',
          '    std::unordered_map<BlockHash, uint64_t, BlockHashHash> out_sum_;\n',
          "    /* BC_RSC26_TIER_VERIFY_SLOTS: one sum per host slot (the arena's capacity), with the entry it was taken\n     * for, so the record is bounded and a slot reused by another entry is not compared. */\n    int       verify_every_ = 0;\n    int64_t   verify_seen_ = 0;       /* st_.verify_checked already passed to the policy */\n    struct SlotSum { BlockHash key; uint64_t sum = 0; bool set = false; };\n    std::vector<SlotSum> slot_sum_;\n",
          "    /* BC_RSC26_TIER_VERIFY_SLOTS: one sum per host slot (the arena's capacity), with the entry it was taken\n     * for, so the record is bounded and a slot reused by another entry is not compared. */\n    int       verify_every_ = 0;\n    int64_t   verify_seen_ = 0;       /* st_.verify_checked already passed to the policy */\n    struct SlotSum { BlockHash key; uint64_t sum = 0; bool set = false; };\n    std::vector<SlotSum> slot_sum_;"),
    _edit('tier-verify-tierexec-3-part2',
          '    void      verify_note(const BlockHash& key, const char* slot);\n    void      verify_check(const BlockHash& key, const char* slot);\n',
          '    bool      verify_wants(int32_t host_slot) const;   /* BC_RSC26_TIER_VERIFY_DECL */\n    void      verify_note(const BlockHash& key, int32_t host_slot);\n    bool      verify_check(const BlockHash& key, int32_t host_slot);\n',
          '    bool      verify_wants(int32_t host_slot) const;   /* BC_RSC26_TIER_VERIFY_DECL */\n    void      verify_note(const BlockHash& key, int32_t host_slot);\n    bool      verify_check(const BlockHash& key, int32_t host_slot);'),
))

CORE_SERVER_ADAPTERS_H = FilePatch(path='core/server/bridges.h', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-adapters-1',
          '        c.host_drops = s.host_drops; c.failures = s.failures;\n        c.held_back = s.held_back;\n        c.rebind_lost = s.rebind_lost;   /* BC_RSC26_REBIND_LOST_ADAPTER */\n        c.host_bytes = s.host_bytes;\n        c.restores = s.restores; c.restore_ns = s.restore_ns;\n        c.flushes = s.flushes; c.flush_ns = s.flush_ns;\n',
          '        c.host_drops = s.host_drops; c.failures = s.failures;\n        c.held_back = s.held_back;\n        c.rebind_lost = s.rebind_lost;   /* BC_RSC26_REBIND_LOST_ADAPTER */\n        c.verify_checked = s.verify_checked; c.verify_failed = s.verify_failed;   /* BC_RSC26_TIER_VERIFY_ADAPTER */\n        c.host_bytes = s.host_bytes;\n        c.restores = s.restores; c.restore_ns = s.restore_ns;\n        c.flushes = s.flushes; c.flush_ns = s.flush_ns;\n',
          'BC_RSC26_TIER_VERIFY_ADAPTER'),
))

CORE_SERVER_DASHBOARD_CPP = FilePatch(path='core/server/dashboard.cpp', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-dashboard-1',
          '                   { "rebind_lost", c.rebind_lost } };   /* BC_RSC26_REBIND_LOST_SESSIONS */\n',
          '                   { "rebind_lost", c.rebind_lost },   /* BC_RSC26_REBIND_LOST_SESSIONS */\n                   { "verify_checked", c.verify_checked },   /* BC_RSC26_TIER_VERIFY_SESSIONS */\n                   { "verify_failed", c.verify_failed } };\n',
          '                   { "rebind_lost", c.rebind_lost },   /* BC_RSC26_REBIND_LOST_SESSIONS */\n                   { "verify_checked", c.verify_checked },   /* BC_RSC26_TIER_VERIFY_SESSIONS */\n                   { "verify_failed", c.verify_failed } };'),
))

CORE_SERVER_IFACE_H = FilePatch(path='core/server/iface.h', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-iface-1',
          '        int64_t held_back = 0;\n        int64_t host_bytes = 0;\n        int64_t rebind_lost = 0;   /* BC_RSC26_REBIND_LOST_IFACE: IdleTiers::Stats::rebind_lost */\n        /* The snapshot store, in host memory; it moves nothing. */\n        int64_t ck_bytes = 0;      /* one snapshot; 0 on a model with no recurrent state */\n        int64_t ck_slots = 0;\n',
          '        int64_t held_back = 0;\n        int64_t host_bytes = 0;\n        int64_t rebind_lost = 0;   /* BC_RSC26_REBIND_LOST_IFACE: IdleTiers::Stats::rebind_lost */\n        int64_t verify_checked = 0, verify_failed = 0;   /* BC_RSC26_TIER_VERIFY_IFACE: --kv-tier-verify */\n        /* The snapshot store, in host memory; it moves nothing. */\n        int64_t ck_bytes = 0;      /* one snapshot; 0 on a model with no recurrent state */\n        int64_t ck_slots = 0;\n',
          'BC_RSC26_TIER_VERIFY_IFACE'),
))

DOCS_GUIDE_MD = FilePatch(path='docs/GUIDE.md', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-GUIDE-1',
          '| `prefix-cache-mib` | auto | Host RAM budget for evicted prefix-cache blocks & checkpoints |\n',
          '| `prefix-cache-mib` | auto | Host RAM budget for evicted prefix-cache blocks & checkpoints |\n| `kv-tier-verify` | `off` | `sample` checks one host slot in 16; `all` checks every slot before restore. Changed entries are dropped and recomputed; /sessions counts moved.verify_checked and moved.verify_failed. Checks host bytes, not the transfer back into the pool; a 64-bit sum can miss changes. |\n',
          '| `kv-tier-verify` | `off` | `sample` checks one host slot in 16; `all` checks every slot before restore. Changed entries are dropped and recomputed; /sessions counts moved.verify_checked and moved.verify_failed. Checks host bytes, not the transfer back into the pool; a 64-bit sum can miss changes. |\n',
    ),
))

SPEC_MD = FilePatch(path='spec.md', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-spec-1',
          'window and, under `RADIANCE_DEBUG_TIER_VERIFY`, also gathers the replicated groups so the leader\n',
          'window and, under `--kv-tier-verify`, also gathers the replicated groups so the leader\n',
          'window and, under `--kv-tier-verify`, also gathers the replicated groups so the leader'),
))

TESTS_CONFIG_TEST_CPP = FilePatch(path='tests/config_test.cpp', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-config-test-1',
          '        { "--checkpoint-dtype", { "bf16" } },\n        { "--prefix-resume", { "nearest" } },\n        { "--num-speculative-tokens", { "2" } }, { "--spec-ngram", { "4" } },\n',
          '        { "--checkpoint-dtype", { "bf16" } },\n        { "--prefix-resume", { "nearest" } },\n        { "--kv-tier-verify", { "sample" } },   /* BC_RSC26_TIER_VERIFY_CONFIG_TEST */\n        { "--num-speculative-tokens", { "2" } }, { "--spec-ngram", { "4" } },\n',
          'BC_RSC26_TIER_VERIFY_CONFIG_TEST'),
))

TESTS_MEM_TEST_CPP = FilePatch(path='tests/mem_test.cpp', language="none", description="--kv-tier-verify", edits=(
    _edit('tier-verify-mem-test-1',
          "    bool replicated = false;\n    bool alike = false;\n    bool verify = false;\n    /* The key cache at 8-token blocks: an entry is one attention block and two key blocks, and\n     * the slot, the staging entry and the jobs all go by the entry's blocks. */\n    bool mixed = false;\n",
          "    bool replicated = false;\n    bool alike = false;\n    bool verify = false;\n    /* BC_RSC26_TIER_VERIFY_CASE: one rank's part of one entry's host slot is changed between the copy out\n     * and the restore (rank `corrupt_rank`, -1 none), under --kv-tier-verify every `verify_every`. */\n    int  corrupt_rank = -1;\n    int  verify_every = 1;\n    /* The key cache at 8-token blocks: an entry is one attention block and two key blocks, and\n     * the slot, the staging entry and the jobs all go by the entry's blocks. */\n    bool mixed = false;\n",
          'BC_RSC26_TIER_VERIFY_CASE'),
    _edit('tier-verify-mem-test-2',
          'static void run_transfer(const TransferCase& tc) {\n    const int world = tc.world;\n    const bool fragment = tc.fragment, zero_last = tc.zero_last;\n    if (tc.verify) setenv("RADIANCE_DEBUG_TIER_VERIFY", "1", 1);\n    else unsetenv("RADIANCE_DEBUG_TIER_VERIFY");\n    /* Host backend only: the stand-in kernels copy rows on the CPU, where host-backend "device"\n     * memory lives; on a card the staging buffer is VRAM and production kernels apply. */\n    if (!device_is_host())\n',
          'static void run_transfer(const TransferCase& tc) {\n    const int world = tc.world;\n    const bool fragment = tc.fragment, zero_last = tc.zero_last;\n    /* BC_RSC26_TIER_VERIFY_NO_ENV: --kv-tier-verify is set on each rank\'s TierExec below. */\n    /* Host backend only: the stand-in kernels copy rows on the CPU, where host-backend "device"\n     * memory lives; on a card the staging buffer is VRAM and production kernels apply. */\n    if (!device_is_host())\n',
          'BC_RSC26_TIER_VERIFY_NO_ENV'),
    _edit('tier-verify-mem-test-3',
          "                                       /*max_copy=*/64, /*max_chain=*/64, /*leader=*/r == 0,\n                                       /*device=*/0, /*slot_off=*/win_off[(size_t)r],\n                                       /*shared=*/nullptr, /*code_rank, BC_RSC21_TIER_RANK_TEST=*/r), RAD_OK);\n    }\n\n    RadStream shared = nullptr;\n",
          "                                       /*max_copy=*/64, /*max_chain=*/64, /*leader=*/r == 0,\n                                       /*device=*/0, /*slot_off=*/win_off[(size_t)r],\n                                       /*shared=*/nullptr, /*code_rank, BC_RSC21_TIER_RANK_TEST=*/r), RAD_OK);\n        x.back()->set_verify(tc.verify ? tc.verify_every : 0);   /* BC_RSC26_TIER_VERIFY_SET */\n    }\n\n    RadStream shared = nullptr;\n",
          'BC_RSC26_TIER_VERIFY_SET'),
    _edit('tier-verify-mem-test-4',
          '        REQUIRE(x[0]->plan_promote(k, &j));\n        up.push_back(j);\n    }\n    std::vector<char> ok(up.size(), 1);\n    for (int r = 0; r < world; ++r) {\n        std::vector<char> mine;\n        CHECK_OK(x[(size_t)r]->issue_restore(up, compute[(size_t)r], &mine));\n        for (size_t i = 0; i < ok.size(); ++i) ok[i] = ok[i] && i < mine.size() && mine[i];\n    }\n    for (char c : ok) CHECK(c);\n    x[0]->report_pass(up, ok, 0);\n    for (const TierJob& j : up) CHECK_OK(f.pc.rebind(j.key, j.blocks));\n',
          "        REQUIRE(x[0]->plan_promote(k, &j));\n        up.push_back(j);\n    }\n    /* BC_RSC26_TIER_VERIFY_CORRUPT: one byte of the chosen rank's part of the sixth entry's slot. */\n    const size_t bad_at = 5;\n    if (tc.corrupt_rank >= 0) {\n        char* host = (char*)t.arena().at(up[bad_at].host_slot);\n        REQUIRE(host != nullptr);\n        host[win_off[(size_t)tc.corrupt_rank]] ^= 0x5a;\n    }\n    std::vector<char> ok(up.size(), 1);\n    for (int r = 0; r < world; ++r) {\n        std::vector<char> mine;\n        CHECK_OK(x[(size_t)r]->issue_restore(up, compute[(size_t)r], &mine));\n        for (size_t i = 0; i < ok.size(); ++i) ok[i] = ok[i] && i < mine.size() && mine[i];\n    }\n    if (tc.verify) {\n        int64_t wanted = 0, all_checked = 0;\n        for (const TierJob& j : up) wanted += j.host_slot % tc.verify_every == 0;\n        for (int r = 0; r < world; ++r) {\n            CHECK_EQ(x[(size_t)r]->stats().verify_checked, wanted);\n            all_checked += x[(size_t)r]->stats().verify_checked;\n        }\n        const bool seen = tc.corrupt_rank >= 0 && up[bad_at].host_slot % tc.verify_every == 0;\n        CHECK_EQ(t.stats().verify_checked, all_checked);\n        CHECK_EQ(t.stats().verify_failed, seen ? 1ll : 0ll);\n        if (seen) {\n            for (size_t i = 0; i < ok.size(); ++i) CHECK_EQ((int)ok[i], i == bad_at ? 0 : 1);\n            /* The engine's order: the failed entry is dropped with what hangs from it, never rebound. */\n            x[0]->report_pass(up, ok, 0);\n            CHECK_EQ(t.stats().failures, 1);\n            for (int r = 0; r < world; ++r) CHECK_OK(rad_stream_sync(compute[(size_t)r]));\n            CHECK_EQ(f.pc.restorable_from(prompt, {}).size(), 0u);\n            for (auto& xp : x) xp->close();\n            for (RadStream s : compute) rad_stream_destroy(s);\n            f.pc.set_tiers(nullptr);\n            return;\n        }\n    }\n    for (char c : ok) CHECK(c);\n    x[0]->report_pass(up, ok, 0);\n    for (const TierJob& j : up) CHECK_OK(f.pc.rebind(j.key, j.blocks));\n",
          'BC_RSC26_TIER_VERIFY_CORRUPT'),
    _edit('tier-verify-mem-test-5',
          '    int64_t moved = 0;\n    for (size_t k = 0; k < was[0].size(); ++k) moved += was[0][k] != now[0][k];\n    CHECK(moved > 0);\n    for (int r = 0; r < world; ++r)\n        CHECK_EQ(same_bytes(*fx[(size_t)r], r, was, now), 20);\n    /* The host copy stays, so the entries are clean on landing. */\n    CHECK_EQ(t.arena().used_slots(), held_before + 20);\n    for (const BlockHash& k : keys) CHECK(t.droppable(k));\n',
          '    int64_t moved = 0;\n    for (size_t k = 0; k < was[0].size(); ++k) moved += was[0][k] != now[0][k];\n    CHECK(moved > 0);\n    for (int r = 0; r < world; ++r)   /* an unsampled changed slot comes back as it now is */\n        CHECK_EQ(same_bytes(*fx[(size_t)r], r, was, now), r == tc.corrupt_rank ? 19 : 20);\n    /* The host copy stays, so the entries are clean on landing. */\n    CHECK_EQ(t.arena().used_slots(), held_before + 20);\n    for (const BlockHash& k : keys) CHECK(t.droppable(k));\n',
          '        CHECK_EQ(same_bytes(*fx[(size_t)r], r, was, now), r == tc.corrupt_rank ? 19 : 20);'),
    _edit('tier-verify-mem-test-6',
          '    for (RadStream s : compute) rad_stream_destroy(s);\n    f.pc.set_tiers(nullptr);\n    unsetenv("RADIANCE_DEBUG_TIER_VERIFY");\n}\n\nTEST(host_prefix_reuse_survives_a_follower_with_only_zero_groups) {\n',
          '    for (RadStream s : compute) rad_stream_destroy(s);\n    f.pc.set_tiers(nullptr);\n}\n\nTEST(host_prefix_reuse_survives_a_follower_with_only_zero_groups) {\n',
          '    for (RadStream s : compute) rad_stream_destroy(s);\n    f.pc.set_tiers(nullptr);\n}\n\nTEST(host_prefix_reuse_survives_a_follower_with_only_zero_groups) {\n'),
    _edit('tier-verify-mem-test-7',
          '/* RADIANCE_DEBUG_TIER_VERIFY: a follower hashes the replicated bytes it would have written and\n * the leader compares them with its window. Alike, nothing is reported (seven followers at eight\n * ranks); differing, every entry, which the two-rank arm logs twenty times. */\nTEST(tier_verify_catches_a_follower_whose_replicated_group_differs) {\n    run_transfer({ 2, /*fragment=*/false, false, /*replicated=*/true, /*alike=*/true, /*verify=*/true });\n    run_transfer({ 8, /*fragment=*/true, false, /*replicated=*/true, /*alike=*/true, /*verify=*/true });\n',
          "/* RADIANCE_DEBUG_TIER_VERIFY: a follower hashes the replicated bytes it would have written and\n * the leader compares them with its window. Alike, nothing is reported (seven followers at eight\n * ranks); differing, every entry, which the two-rank arm logs twenty times. */\n/* BC_RSC26_TIER_VERIFY_TESTS: --kv-tier-verify fails an entry whose host copy changed on any rank, and\n * only that entry; off, or a slot the sample skips, the transfer is as before. */\nTEST(kv_tier_verify_fails_an_entry_whose_host_copy_changed) {\n    for (int world : { 1, 2, 3 })\n        for (int rank = 0; rank < world; ++rank) {\n            TransferCase tc;\n            tc.world = world;\n            tc.verify = true;\n            tc.corrupt_rank = rank;\n            run_transfer(tc);\n        }\n    TransferCase tc;\n    tc.world = 2;\n    tc.verify = true;\n    tc.fragment = true;\n    tc.replicated = true;\n    tc.alike = true;\n    tc.corrupt_rank = 0;          /* the replicated window and rank 0's own sit before rank 1's */\n    run_transfer(tc);\n}\nTEST(kv_tier_verify_passes_unchanged_entries_and_samples_by_slot) {\n    TransferCase tc;\n    tc.world = 2;\n    tc.verify = true;\n    run_transfer(tc);              /* every slot checked, nothing fails */\n    tc.verify_every = 16;\n    run_transfer(tc);              /* slots 0 and 16 */\n    tc.corrupt_rank = 1;\n    run_transfer(tc);              /* slot 5 is not sampled: nothing is caught */\n}\nTEST(tier_verify_catches_a_follower_whose_replicated_group_differs) {\n    run_transfer({ 2, /*fragment=*/false, false, /*replicated=*/true, /*alike=*/true, /*verify=*/true });\n    run_transfer({ 8, /*fragment=*/true, false, /*replicated=*/true, /*alike=*/true, /*verify=*/true });\n",
          'BC_RSC26_TIER_VERIFY_TESTS'),
))

PATCHES = (CORE_CONFIG_CPP, CORE_ENGINE_BRINGUP_CPP, CORE_MEM_KVTIER_H, CORE_RAD_CORE_H, CORE_RUNTIME_TIEREXEC_CPP, CORE_RUNTIME_TIEREXEC_H, CORE_SERVER_ADAPTERS_H, CORE_SERVER_DASHBOARD_CPP, CORE_SERVER_IFACE_H, DOCS_GUIDE_MD, SPEC_MD, TESTS_CONFIG_TEST_CPP, TESTS_MEM_TEST_CPP)
