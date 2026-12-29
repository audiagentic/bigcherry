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
          '#include "engine/tier_members.inc"     // BigCherry: the kv-cache component\'s members\n',
          '    /* ---- a method that ranks conversations (CacheMethod::ranks_conversations), rad0133 ---- */\npublic:\n    /* One more entry took a place in the host: the clock the newest return\'s protection lapses by. */\n    void note_admitted() { std::lock_guard lk(mu_); ++admissions_; }\n    /* What the prefix cache says of a block: no longer indexed, a leaf it could remove now, or neither. */\n    enum class Tail { Gone, Removable, Held };\n    /* The deepest block of the conversation the method ranks lowest, if it is host-only with no job out and `of`\n     * calls it removable. `arriving` (or nullptr) is the entry asking for the place: its own conversation is passed\n     * over. `of` runs under the tiers\' lock and must not call back into them. False: nothing may be removed. */\n    bool ranked_victim(const BlockHash* arriving, const std::function<Tail(const BlockHash&)>& of, BlockHash* out);\n    /* The block stands on no conversation\'s row (published ahead of one, or its row was dropped). */\n    bool unrowed(const BlockHash& key) const;\nprivate:\n    /* A ranking method\'s index over sessions_, and the entries that have taken a host place. */\n    bc::kv_cache::ConversationOrder order_;\n    uint64_t admissions_ = 0;\n#include "engine/tier_members.inc"     // BigCherry: the kv-cache component\'s members\n',
          '     * calls it removable. `arriving` (or nullptr) is the entry asking for the place: its own conversation is passed'),
    _edit('kv-ranked-kvtier-h-3',
          '        bool     listed  = false;   /* on host_lru_; `it` is valid */\n        uint8_t  wb_fails = 0;      /* consecutive WriteBack failures (capped to avoid spin-storm) */\n        std::vector<int32_t> blocks;\n        std::vector<int32_t> reborn_blocks;\n',
          '        bool     listed  = false;   /* on host_lru_; `it` is valid */\n        uint8_t  wb_fails = 0;      /* consecutive WriteBack failures (capped to avoid spin-storm) */\n        uint32_t owners  = 0;       /* conversation rows that walk this block (counted only for a ranking method) */\n        std::vector<int32_t> blocks;\n        std::vector<int32_t> reborn_blocks;\n',
          '        uint32_t owners  = 0;       /* conversation rows that walk this block (counted only for a ranking method) */'),
    _edit('kv-ranked-kvtier-h-4',
          '        /* The runtime LoRA slot the newest turn ran under, -1 for the base. */\n        int32_t  last_lora_slot = -1;\n    };\n\n    /* Erase one row and its root index entry together. */\n    void drop_session(uint64_t id);\n    /* Every row whose chain starts at `key`, which has gone for good. */\n    void drop_rooted(const BlockHash& key);\n',
          '        /* The runtime LoRA slot the newest turn ran under, -1 for the base. */\n        int32_t  last_lora_slot = -1;\n        /* For a ranking method: the admission count at its last use, and whether a later turn has come back to it. */\n        uint64_t admitted_at_use = 0;\n        bool     returned = false;\n    };\n\n    /* Puts the row where its last use ranks it. */\n    void rank(uint64_t id, const Session& s) { order_.update({ id, s.last_used_ns, s.admitted_at_use, s.returned }, 1); }\n\n    /* Erase one row and its root index entry together. */\n    void drop_session(uint64_t id);\n    /* A ranking method: one row fewer walks the blocks of `chain` from `from` on. */\n    void disown(const std::vector<BlockHash>& chain, size_t from);\n    /* Every row whose chain starts at `key`, which has gone for good. */\n    void drop_rooted(const BlockHash& key);\n',
          '    void rank(uint64_t id, const Session& s) { order_.update({ id, s.last_used_ns, s.admitted_at_use, s.returned }, 1); }'),
))

CORE_MEM_PREFIX_H = FilePatch(path="core/mem/prefix.h", language="none", description="ranked host victims", edits=(
    _edit('kv-ranked-prefix-h-1',
          '#include "engine/prefix_members.inc"   // BigCherry: the kv-cache component\'s members\n',
          '    /* rad0133: the host entry a ranking method gives up (prefix_bc.cpp). */\n    bool ranked_leaf(const BlockHash* arriving, BlockHash* key);\n#include "engine/prefix_members.inc"   // BigCherry: the kv-cache component\'s members\n',
          '    bool ranked_leaf(const BlockHash* arriving, BlockHash* key);'),
))

PATCHES = (CORE_MEM_KVTIER_H, CORE_MEM_PREFIX_H)
