"""RSC44: the host tier gives a ranking cache method the conversations to choose from. For a method that ranks (none is
registered), the host entry given up is the deepest host-only leaf of the conversation ranked lowest; every other
method takes the path it did."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale="long-anchor: the hunk's whole old text, the shortest unique context")


CORE_MEM_KVTIER_H = FilePatch(path="core/mem/kvtier.h", language="none", description="ranked host victims", edits=(
    _edit('kv-ranked-kvtier-h-1',
          '#include <map>\n#include <mutex>\n#include <string>\n#include <thread>\n#include <unordered_map>\n#include <vector>\n\nnamespace rad {\n',
          '#include <map>\n#include <mutex>\n#include <optional>\n#include <string>\n#include <thread>\n#include <unordered_map>\n#include <vector>\n#include "conversation_order.h"\n/* This tier can rank conversations (components/kv-cache/tests look for it). */\n#define BC_KV_RANKED_CUTS 1\n\nnamespace rad {\n',
          '/* This tier can rank conversations (components/kv-cache/tests look for it). */'),
    _edit('kv-ranked-kvtier-h-2',
          '    /* Never null: a tier that is off, or not yet configured, has the default method. */\n    bc::kv_cache::CacheMethod& method() const { return *method_; }\n    /* The contract test puts a scripted method in (components/kv-cache/tests). */\n    friend struct CacheMethodTestAccess;\n',
          "    /* Never null: a tier that is off, or not yet configured, has the default method. */\n    bc::kv_cache::CacheMethod& method() const { return *method_; }\n    /* ---- a method that ranks conversations (CacheMethod::ranks_conversations) ----\n     * One more entry took a place in the host: the clock the newest return's protection lapses by. */\n    void note_admitted() { std::lock_guard lk(mu_); ++admissions_; }\n    /* What the prefix cache says of a block: no longer indexed, a leaf it could remove now, or neither. */\n    enum class Tail { Gone, Removable, Held };\n    /* The deepest block of the conversation the method ranks lowest, if it is host-only with no job out and `of`\n     * calls it removable. `arriving` (or nullptr) is the entry asking for the place: its own conversation is passed\n     * over. `of` runs under the tiers' lock and must not call back into them. False: nothing may be removed. */\n    bool ranked_victim(const BlockHash* arriving, const std::function<Tail(const BlockHash&)>& of, BlockHash* out);\n    /* The block stands on no conversation's row (published ahead of one, or its row was dropped). */\n    bool unrowed(const BlockHash& key) const;\n    /* The contract test puts a scripted method in (components/kv-cache/tests). */\n    friend struct CacheMethodTestAccess;\n",
          '     * calls it removable. `arriving` (or nullptr) is the entry asking for the place: its own conversation is passed'),
    _edit('kv-ranked-kvtier-h-3',
          '        bool     listed  = false;   /* on host_lru_; `it` is valid */\n        uint8_t  wb_fails = 0;      /* consecutive WriteBack failures (capped to avoid spin-storm) */\n        std::vector<int32_t> blocks;\n        std::vector<int32_t> reborn_blocks;\n',
          '        bool     listed  = false;   /* on host_lru_; `it` is valid */\n        uint8_t  wb_fails = 0;      /* consecutive WriteBack failures (capped to avoid spin-storm) */\n        uint32_t owners  = 0;       /* conversation rows that walk this block (counted only for a ranking method) */\n        std::vector<int32_t> blocks;\n        std::vector<int32_t> reborn_blocks;\n',
          '        uint32_t owners  = 0;       /* conversation rows that walk this block (counted only for a ranking method) */'),
    _edit('kv-ranked-kvtier-h-4',
          '        /* The runtime LoRA slot the newest turn ran under, -1 for the base. */\n        int32_t  last_lora_slot = -1;\n    };\n\n    /* Erase one row and its root index entry together. */\n    void drop_session(uint64_t id);\n    /* Every row whose chain starts at `key`, which has gone for good. */\n    void drop_rooted(const BlockHash& key);\n',
          '        /* The runtime LoRA slot the newest turn ran under, -1 for the base. */\n        int32_t  last_lora_slot = -1;\n        /* For a ranking method: the admission count at its last use, and whether a later turn has come back to it. */\n        uint64_t admitted_at_use = 0;\n        bool     returned = false;\n    };\n\n    /* Puts the row where its last use ranks it. */\n    void rank(uint64_t id, const Session& s) { order_.update({ id, s.last_used_ns, s.admitted_at_use, s.returned }, 1); }\n\n    /* Erase one row and its root index entry together. */\n    void drop_session(uint64_t id);\n    /* A ranking method: one row fewer walks the blocks of `chain` from `from` on. */\n    void disown(const std::vector<BlockHash>& chain, size_t from);\n    /* Every row whose chain starts at `key`, which has gone for good. */\n    void drop_rooted(const BlockHash& key);\n',
          '    void rank(uint64_t id, const Session& s) { order_.update({ id, s.last_used_ns, s.admitted_at_use, s.returned }, 1); }'),
    _edit('kv-ranked-kvtier-h-5',
          "    std::vector<bc::kv_cache::EntryValue> room_;\n    std::unique_ptr<bc::kv_cache::CacheMethod> method_ = bc::kv_cache::make_cache_method({});\n    /* The method's two cursors (kvtier.cpp) and the answer, reused from plan to plan. */\n    struct WaitingWalk;\n",
          "    std::vector<bc::kv_cache::EntryValue> room_;\n    std::unique_ptr<bc::kv_cache::CacheMethod> method_ = bc::kv_cache::make_cache_method({});\n    /* A ranking method's index over sessions_, and the entries that have taken a host place. */\n    bc::kv_cache::ConversationOrder order_;\n    uint64_t admissions_ = 0;\n    /* The method's two cursors (kvtier.cpp) and the answer, reused from plan to plan. */\n    struct WaitingWalk;\n",
          "    /* A ranking method's index over sessions_, and the entries that have taken a host place. */"),
))

CORE_MEM_KVTIER_CPP = FilePatch(path="core/mem/kvtier.cpp", language="none", description="ranked host victims", edits=(
    _edit('kv-ranked-kvtier-cpp-1',
          '    recs_.clear();\n    sessions_.clear();\n    roots_.clear();\n    host_lru_.clear();\n',
          '    recs_.clear();\n    sessions_.clear();\n    order_ = {};\n    roots_.clear();\n    host_lru_.clear();\n',
          '    order_ = {};'),
    _edit('kv-ranked-kvtier-cpp-2',
          '    std::string kept_label = label;\n    bool absorbed = false;\n    std::vector<uint64_t>& at_root = roots_[chain[0]];\n    for (size_t i = 0; i < at_root.size();) {\n',
          "    std::string kept_label = label;\n    bool absorbed = false;\n    const bool ranks = method_->ranks_conversations();\n    bool returned = false;\n    std::vector<std::vector<BlockHash>> before;      /* the absorbed rows' chains, for a ranking method */\n    std::vector<uint64_t>& at_root = roots_[chain[0]];\n    for (size_t i = 0; i < at_root.size();) {\n",
          "    std::vector<std::vector<BlockHash>> before;      /* the absorbed rows' chains, for a ranking method */"),
    _edit('kv-ranked-kvtier-cpp-3',
          '            first_seen = it->second.first_seen_ns;\n        if (kept_label.empty()) kept_label = it->second.label;\n        sessions_.erase(it);\n        at_root.erase(at_root.begin() + (long)i);\n',
          '            first_seen = it->second.first_seen_ns;\n        if (kept_label.empty()) kept_label = it->second.label;\n        if (ranks) {\n            returned = returned || it->second.returned;\n            before.push_back(std::move(it->second.chain));\n            order_.erase(it->first);\n        }\n        sessions_.erase(it);\n        at_root.erase(at_root.begin() + (long)i);\n',
          '            before.push_back(std::move(it->second.chain));'),
    _edit('kv-ranked-kvtier-cpp-4',
          '            newest->last_lora_slot = lora_slot;\n            if (!label.empty()) newest->label = label;\n            return;\n        }\n',
          '            newest->last_lora_slot = lora_slot;\n            if (!label.empty()) newest->label = label;\n            if (ranks) {\n                newest->admitted_at_use = admissions_;\n                for (uint64_t sid : at_root)\n                    if (&sessions_[sid] == newest) rank(sid, *newest);\n            }\n            return;\n        }\n',
          '                    if (&sessions_[sid] == newest) rank(sid, *newest);'),
    _edit('kv-ranked-kvtier-cpp-5',
          '    s.chain = chain;\n    s.label = std::move(kept_label);\n    at_root.push_back(id);\n    /* Rows under one root are pruned only when the root block goes, and a prompt every request\n',
          '    s.chain = chain;\n    s.label = std::move(kept_label);\n    if (ranks) {\n        /* A return: the chain carries on from a row that reached past what the other conversations share with it. */\n        for (const std::vector<BlockHash>& old : before) {\n            size_t shared = 0;\n            for (uint64_t sid : at_root) {\n                if (sid == id) continue;\n                const std::vector<BlockHash>& o = sessions_[sid].chain;\n                size_t n = 0;\n                while (n < old.size() && n < o.size() && old[n] == o[n]) ++n;\n                shared = std::max(shared, n);\n            }\n            returned = returned || (chain.size() > old.size() && old.size() > shared);\n        }\n        s.returned = returned;\n        s.admitted_at_use = admissions_;\n        rank(id, s);\n        /* The absorbed rows were prefixes of this chain, so with one of them only the new tail changes. */\n        for (size_t i = before.size() == 1 ? before[0].size() : 0; i < s.chain.size(); ++i) {\n            const auto r = recs_.find(s.chain[i]);\n            if (r == recs_.end()) continue;\n            uint32_t had = 0;\n            for (const std::vector<BlockHash>& old : before) had += i < old.size();\n            r->second.owners = r->second.owners + 1 > had ? r->second.owners + 1 - had : 0;\n        }\n    }\n    at_root.push_back(id);\n    /* Rows under one root are pruned only when the root block goes, and a prompt every request\n',
          '        /* A return: the chain carries on from a row that reached past what the other conversations share with it. */'),
    _edit('kv-ranked-kvtier-cpp-6',
          '    auto it = sessions_.find(id);\n    if (it == sessions_.end()) return;\n    if (!it->second.chain.empty()) {\n        auto ri = roots_.find(it->second.chain[0]);\n',
          '    auto it = sessions_.find(id);\n    if (it == sessions_.end()) return;\n    if (method_->ranks_conversations()) {\n        order_.erase(id);\n        disown(it->second.chain, 0);\n    }\n    if (!it->second.chain.empty()) {\n        auto ri = roots_.find(it->second.chain[0]);\n',
          '    if (method_->ranks_conversations()) {'),
    _edit('kv-ranked-kvtier-cpp-7',
          '    Session& s = it->second;\n    if ((int64_t)s.chain.size() <= keep_blocks) return;\n    s.chain.resize((size_t)keep_blocks);\n    s.n_tokens = keep_tokens;\n}\n\nint64_t IdleTiers::session_count() const {\n    std::lock_guard lk(mu_);\n',
          '    Session& s = it->second;\n    if ((int64_t)s.chain.size() <= keep_blocks) return;\n    if (method_->ranks_conversations()) disown(s.chain, (size_t)keep_blocks);\n    s.chain.resize((size_t)keep_blocks);\n    s.n_tokens = keep_tokens;\n}\n\nvoid IdleTiers::disown(const std::vector<BlockHash>& chain, size_t from) {\n    for (size_t i = from; i < chain.size(); ++i) {\n        const auto r = recs_.find(chain[i]);\n        if (r != recs_.end() && r->second.owners > 0) --r->second.owners;\n    }\n}\n\nbool IdleTiers::unrowed(const BlockHash& key) const {\n    std::lock_guard lk(mu_);\n    const auto it = recs_.find(key);\n    return it != recs_.end() && it->second.owners == 0;\n}\n\nbool IdleTiers::ranked_victim(const BlockHash* arriving, const std::function<Tail(const BlockHash&)>& of,\n                              BlockHash* out) {\n    std::lock_guard lk(mu_);\n    int64_t arriving_at = -1;\n    if (arriving) {\n        const auto r = recs_.find(*arriving);\n        if (r != recs_.end()) arriving_at = r->second.depth;\n    }\n    /* Rows that can give nothing now leave the candidates for this decision and go back after it. */\n    std::vector<uint64_t> passed;\n    bool found = false;\n    while (!found) {\n        const auto cut = order_.victim(admissions_, (uint64_t)arena_.capacity());\n        if (!cut) break;\n        Session& s = sessions_.at(cut->id);\n        /* Blocks that have gone are cut off the row, as the dead pass would. */\n        while (!s.chain.empty() && of(s.chain.back()) == Tail::Gone) {\n            disown(s.chain, s.chain.size() - 1);\n            s.chain.pop_back();\n            s.n_tokens = std::min(s.n_tokens, (int64_t)s.chain.size() * cfg_.block_tokens);\n        }\n        if (s.chain.empty()) { drop_session(cut->id); continue; }\n        const bool own = arriving_at >= 0 && arriving_at < (int64_t)s.chain.size() &&\n                         s.chain[(size_t)arriving_at] == *arriving;\n        const auto r = recs_.find(s.chain.back());\n        if (!own && r != recs_.end() && r->second.listed && !arena_.is_pinned(r->second.host_slot) &&\n            of(s.chain.back()) == Tail::Removable) {\n            *out = s.chain.back();\n            found = true;\n            break;\n        }\n        passed.push_back(cut->id);\n        order_.update({ cut->id, s.last_used_ns, s.admitted_at_use, s.returned }, std::nullopt);\n    }\n    for (uint64_t id : passed) rank(id, sessions_.at(id));\n    return found;\n}\n\nint64_t IdleTiers::session_count() const {\n    std::lock_guard lk(mu_);\n',
          'bool IdleTiers::ranked_victim(const BlockHash* arriving, const std::function<Tail(const BlockHash&)>& of,'),
))

CORE_MEM_PREFIX_H = FilePatch(path="core/mem/prefix.h", language="none", description="ranked host victims", edits=(
    _edit('kv-ranked-prefix-h-1',
          "    /* The host-only leaf that left VRAM longest ago and that nothing waiting or restoring holds. */\n    bool oldest_host_leaf(BlockHash* key) const;\n    /* An exclusive method's host-only entries by when they left VRAM: those without a child, where the search above\n     * looks, and those with one. An entry's node is taken when it leaves and moves between the two as its first child\n",
          "    /* The host-only leaf that left VRAM longest ago and that nothing waiting or restoring holds. */\n    bool oldest_host_leaf(BlockHash* key) const;\n    bool ranked_leaf(const BlockHash* arriving, BlockHash* key);\n    /* An exclusive method's host-only entries by when they left VRAM: those without a child, where the search above\n     * looks, and those with one. An entry's node is taken when it leaves and moves between the two as its first child\n",
          '    bool ranked_leaf(const BlockHash* arriving, BlockHash* key);'),
))

CORE_MEM_PREFIX_CPP = FilePatch(path="core/mem/prefix.cpp", language="none", description="ranked host victims", edits=(
    _edit('kv-ranked-prefix-cpp-1',
          '};\n\nbool PrefixCache::oldest_host_leaf(BlockHash* key) const {\n    /* Passed over: only leaves with a job out or protected just now, as many as there are such. */\n',
          "};\n\n/* The host entry a ranking method gives up: the oldest leaf standing on no conversation's row, else the deepest\n * block of the conversation ranked lowest. */\nbool PrefixCache::ranked_leaf(const BlockHash* arriving, BlockHash* key) {\n    if (oldest_host_leaf(key) && tiers_->unrowed(*key) && (!arriving || !(*key == *arriving))) return true;\n    return tiers_->ranked_victim(arriving, [&](const BlockHash& h) {\n        const auto it = map_.find(h);\n        if (it == map_.end()) return IdleTiers::Tail::Gone;\n        const Entry& e = it->second;\n        return e.in_lru || e.first_child.valid() || held_.count(h) || (reclaim_spare_ && reclaim_spare_->count(h)) ||\n                       handed(h) || reserved(h)\n                   ? IdleTiers::Tail::Held\n                   : IdleTiers::Tail::Removable;\n    }, key);\n}\n\nbool PrefixCache::oldest_host_leaf(BlockHash* key) const {\n    /* Passed over: only leaves with a job out or protected just now, as many as there are such. */\n",
          '        return e.in_lru || e.first_child.valid() || held_.count(h) || (reclaim_spare_ && reclaim_spare_->count(h)) ||'),
    _edit('kv-ranked-prefix-cpp-2',
          '    bool next(bc::kv_cache::Candidate* out) override {\n        BlockHash h;\n        if (!yielded.empty() || !c.oldest_host_leaf(&h)) return false;\n        *out = { 0, c.value_of(c.map_.find(h)->second), true };\n        yielded.push_back(h);\n',
          '    bool next(bc::kv_cache::Candidate* out) override {\n        BlockHash h;\n        if (!yielded.empty()) return false;\n        if (c.method().ranks_conversations()) {\n            if (!c.ranked_leaf(c.cursor_ == c.lru_.end() ? nullptr : &*c.cursor_, &h)) return false;\n        } else if (!c.oldest_host_leaf(&h)) return false;\n        *out = { 0, c.value_of(c.map_.find(h)->second), true };\n        yielded.push_back(h);\n',
          '            if (!c.ranked_leaf(c.cursor_ == c.lru_.end() ? nullptr : &*c.cursor_, &h)) return false;'),
    _edit('kv-ranked-prefix-cpp-3',
          '    const int64_t cap = tiers_->host_capacity(), permanent = cap - std::min(cap, overlap_target());\n    BlockHash old;\n    if (tiers_->host_only_entries() >= permanent &&\n        oldest_host_leaf(&old) && old != k) {\n        if (method().admits(value_of(e), value_of(map_.find(old)->second))) {\n            tiers_->note_host_drop();\n            (void)discard(old, nullptr);\n',
          '    const int64_t cap = tiers_->host_capacity(), permanent = cap - std::min(cap, overlap_target());\n    BlockHash old;\n    const bool ranks = method().ranks_conversations();\n    if (tiers_->host_only_entries() >= permanent &&\n        (ranks || (oldest_host_leaf(&old) && old != k))) {\n        /* A ranking method with nothing it may remove keeps what it has and shortens the arrival. */\n        if (ranks ? ranked_leaf(&k, &old) : method().admits(value_of(e), value_of(map_.find(old)->second))) {\n            tiers_->note_host_drop();\n            (void)discard(old, nullptr);\n',
          '        if (ranks ? ranked_leaf(&k, &old) : method().admits(value_of(e), value_of(map_.find(old)->second))) {'),
    _edit('kv-ranked-prefix-cpp-4',
          '    }\n    ++admitted_;\n    return true;\n}\n',
          '    }\n    ++admitted_;\n    tiers_->note_admitted();\n    return true;\n}\n',
          '    tiers_->note_admitted();'),
))

PATCHES = (CORE_MEM_KVTIER_H, CORE_MEM_KVTIER_CPP, CORE_MEM_PREFIX_H, CORE_MEM_PREFIX_CPP,)
