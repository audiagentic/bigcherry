"""RSC30 early prefix publication, stage 1 (--prefix-cache-early-publish, off by default): a request still
prefilling indexes its prompt's whole entries up to each checkpoint it commits, so a request with the same head adopts
them before it ends. VRAM index only; the close publishes as before."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale=("long-anchor: the hunk's whole old text, the shortest unique context: early publication "
                           "hooks the commit, the step loop and the prefix cache, so any upstream change there must "
                           "be looked at"))


CORE_RAD_CORE_H = FilePatch(path="core/rad_core.h", language="none", description="Config.prefix_cache_early_publish", edits=(
    _edit('early-publish-rad-core-h-1',
          '    bool    checkpoint_draft_window = false;\n',
          "    bool    checkpoint_draft_window = false;\n    /* --prefix-cache-early-publish: a request still prefilling indexes its prompt's whole entries up\n     * to each checkpoint it commits (only those: below no snapshot an entry saves a hybrid model no\n     * work), so a request with the same head can adopt them before it closes. VRAM index only: no\n     * host copies until the close. Off by default. Needs the prefix cache. */\n    bool    prefix_cache_early_publish = false;\n",
          "    /* --prefix-cache-early-publish: a request still prefilling indexes its prompt's whole entries up"),
))

CORE_CONFIG_CPP = FilePatch(path="core/config.cpp", language="none", description="--prefix-cache-early-publish: parse, explain, help", edits=(
    _edit('early-publish-config-cpp-1',
          '    "                                    auto slots). Needs the prefix cache" },\n',
          '    "                                    auto slots). Needs the prefix cache" },\n    { "--prefix-cache-early-publish", nullptr, "while a prompt is still prefilling, index its whole entries\\n"\n    "                                    up to each checkpoint it commits, so a request with the\\n"\n    "                                    same head adopts them before it ends (VRAM only). Off by\\n"\n    "                                    default. Needs the prefix cache" },\n',
          '    { "--prefix-cache-early-publish", nullptr, "while a prompt is still prefilling, index its whole entries\\n"'),
    _edit('early-publish-config-cpp-2',
          '        else if (S("--checkpoint-draft-window")) c->checkpoint_draft_window = true;\n',
          '        else if (S("--checkpoint-draft-window")) c->checkpoint_draft_window = true;\n        else if (S("--prefix-cache-early-publish")) c->prefix_cache_early_publish = true;\n',
          '        else if (S("--prefix-cache-early-publish")) c->prefix_cache_early_publish = true;'),
    _edit('early-publish-config-cpp-3',
          '    { "--checkpoint-draft-window", [](const Config& c) { return onoff(c.checkpoint_draft_window); } },\n',
          '    { "--checkpoint-draft-window", [](const Config& c) { return onoff(c.checkpoint_draft_window); } },\n    { "--prefix-cache-early-publish", [](const Config& c) { return onoff(c.prefix_cache_early_publish); } },\n',
          '    { "--prefix-cache-early-publish", [](const Config& c) { return onoff(c.prefix_cache_early_publish); } },'),
))

CORE_ENGINE_CPP = FilePatch(path="core/engine.cpp", language="none", description="after the step's draft passes and before the tier tick, the scheduler publishes committed prefill", edits=(
    _edit('early-publish-engine-cpp-1',
          '        sched_.step_finished();\n',
          "        sched_.step_finished();\n        /* --prefix-cache-early-publish: after the step's draft passes, before the tier tick. */\n        if (cfg_.prefix_cache_early_publish) sched_.publish_committed_prefill();\n",
          "        /* --prefix-cache-early-publish: after the step's draft passes, before the tier tick. */"),
))

CORE_SCHED_MEM_IFACE_H = FilePatch(path="core/sched/mem_iface.h", language="none", description="IPrefixCache::append_prompt and EarlyCounts, and their binding", edits=(
    _edit('early-publish-mem-iface-h-1',
          '\n    /* Release the least recently used entries and their KV references. The scheduler tries this\n',
          "\n    /* --prefix-cache-early-publish: index the whole prompt entries over tokens [from, upto) a\n     * request still prefilling has computed, from the entry `parent` (generation `parent_gen`) it\n     * indexed before, or from the start. `blocks[i]` is cached_groups()[i]'s block table. Fills the\n     * tokens now indexed in a row, the entries this call made, and the last entry's key and\n     * generation (PrefixCache::append_prompt). */\n    struct Appended {\n        int64_t indexed = 0, added = 0;\n        BlockHash tail;\n        uint64_t tail_gen = 0;\n    };\n    virtual int append_prompt(const Request&, const std::vector<std::vector<int32_t>>&, int64_t, int64_t,\n                              const BlockHash&, uint64_t, Appended*) {\n        return RAD_E_UNSUPPORTED;\n    }\n\n    /* Release the least recently used entries and their KV references. The scheduler tries this\n",
          '    /* --prefix-cache-early-publish: index the whole prompt entries over tokens [from, upto) a'),
    _edit('early-publish-mem-iface-h-2',
          '    virtual int64_t evictions() const = 0;\n',
          "    virtual int64_t evictions() const = 0;\n    /* --prefix-cache-early-publish: entries indexed early; admissions that adopted at least one\n     * entry a still-running request published, and those entries' tokens. */\n    struct EarlyCounts { int64_t published = 0, admissions = 0, adopted_tokens = 0; };\n    virtual EarlyCounts early_counts() const { return {}; }\n",
          '    /* --prefix-cache-early-publish: entries indexed early; admissions that adopted at least one'),
    _edit('early-publish-mem-iface-h-3',
          '    }\n    /* Installed by the engine when the idle tiers are on: lands every pending host copy now and\n',
          '    }\n    int append_prompt(const Request& r, const std::vector<std::vector<int32_t>>& blocks, int64_t from,\n                      int64_t upto, const BlockHash& parent, uint64_t parent_gen, Appended* out) override {\n        media_keys(r, &mm_, salt_id);\n        typename PC::Appended got;\n        const int rc = m->append_prompt(r.id, r.prompt.data(), (int64_t)r.prompt.size(), mm_, blocks, from, upto,\n                                        parent, parent_gen, &got);\n        *out = { got.indexed, got.added, got.tail, got.tail_gen };\n        return rc;\n    }\n    /* Installed by the engine when the idle tiers are on: lands every pending host copy now and\n',
          '    int append_prompt(const Request& r, const std::vector<std::vector<int32_t>>& blocks, int64_t from,'),
    _edit('early-publish-mem-iface-h-4',
          '    int64_t evictions() const override { return m->stats().evictions; }\n',
          '    int64_t evictions() const override { return m->stats().evictions; }\n    EarlyCounts early_counts() const override {\n        const auto& s = m->stats();\n        return { s.early_published, s.early_admissions, s.early_adopted_tokens };\n    }\n',
          '    EarlyCounts early_counts() const override {'),
))

CORE_SCHED_METRICS_H = FilePatch(path="core/sched/metrics.h", language="none", description="the early-publication counters", edits=(
    _edit('early-publish-metrics-h-1',
          '    int64_t prefix_evictions = 0;\n',
          '    int64_t prefix_evictions = 0;\n    /* --prefix-cache-early-publish (IPrefixCache::EarlyCounts). */\n    int64_t prefix_early_published = 0, prefix_early_admissions = 0, prefix_early_adopted_tokens = 0;\n',
          '    /* --prefix-cache-early-publish (IPrefixCache::EarlyCounts). */'),
))

CORE_SCHED_SCHEDULER_H = FilePatch(path="core/sched/scheduler.h", language="none", description="a request's early-publication cursor; the checkpoints a step committed", edits=(
    _edit('early-publish-scheduler-h-1',
          '    int32_t  n_draft = 0;\n',
          '    int32_t  n_draft = 0;\n    /* --prefix-cache-early-publish: the prompt entries this request has indexed in a row from the\n     * start (IPrefixCache::append_prompt), the last of them and its generation; `early_off` once its\n     * chain left the card or changed under it (the close publishes as usual). */\n    int64_t   early_indexed = 0;\n    BlockHash early_tail;\n    uint64_t  early_gen = 0;\n    bool      early_off = false;\n',
          '    /* --prefix-cache-early-publish: the prompt entries this request has indexed in a row from the'),
    _edit('early-publish-scheduler-h-2',
          '    void            step_finished();\n',
          "    void            step_finished();\n    /* --prefix-cache-early-publish: after step_finished (the step's draft passes are done with its\n     * buffers), each request whose prefill committed a checkpoint this step indexes its prompt's\n     * whole entries up to it. A no-op when the option is off. */\n    void            publish_committed_prefill();\n",
          "    /* --prefix-cache-early-publish: after step_finished (the step's draft passes are done with its"),
    _edit('early-publish-scheduler-h-3',
          '    std::vector<uint64_t> last_prefill_ids_;\n',
          "    std::vector<uint64_t> last_prefill_ids_;\n    /* --prefix-cache-early-publish: (slot, request id, checkpoint position) for each prefill whose\n     * checkpoint this step's commit made valid; read by publish_committed_prefill. */\n    struct EarlyMark { int32_t slot; uint64_t id; int64_t pos; };\n    std::vector<EarlyMark> early_marks_;\n",
          '    /* --prefix-cache-early-publish: (slot, request id, checkpoint position) for each prefill whose'),
))

CORE_SCHED_SCHEDULER_CPP = FilePatch(path="core/sched/scheduler.cpp", language="none", description="the commit marks a running prefill's committed checkpoint; publish_committed_prefill indexes up to it", edits=(
    _edit('early-publish-scheduler-cpp-1',
          '        }\n    }\n    return false;\n}\n\n',
          '        }\n    }\n    return false;\n}\n\nvoid Scheduler::publish_committed_prefill() {\n    if (!cfg_.prefix_cache_early_publish || !cfg_.prefix_cache || !pc_) return;\n    std::lock_guard<std::mutex> lk(mu_);\n    if (early_marks_.empty()) return;\n    const std::vector<int32_t>& cg = pc_->cached_groups();\n    for (const EarlyMark& mk : early_marks_) {\n        if (mk.slot < 0 || (size_t)mk.slot >= reqs_.size() || !reqs_[(size_t)mk.slot]) continue;\n        SchedReq& s = *reqs_[(size_t)mk.slot];\n        Request& r = *s.req;\n        /* Only the request that committed it, still running, still holding its prefix from position 0. */\n        if (r.id != mk.id || r.state != ReqState::Running || s.early_off || cg.empty() ||\n            !kv_->has_sequence(r.id) || kv_->has_runtime_window(r.id) || mk.pos > r.n_computed)\n            continue;\n        /* A preemption recomputes from the start: the chain is walked again from there. */\n        if (s.early_indexed > r.n_computed) {\n            s.early_indexed = 0;\n            s.early_tail = BlockHash{};\n            s.early_gen = 0;\n        }\n        if (mk.pos <= s.early_indexed) continue;\n        pub_blocks_.assign(cg.size(), {});\n        bool ok = true;\n        for (size_t i = 0; i < cg.size() && ok; ++i) {\n            ok = kv_->first_block_pos(r.id, cg[i]) == 0;\n            if (ok) pub_blocks_[i] = kv_->block_table(r.id, cg[i]);\n        }\n        if (!ok) continue;\n        IPrefixCache::Appended got;\n        const int rc = pc_->append_prompt(r, pub_blocks_, s.early_indexed, mk.pos, s.early_tail, s.early_gen, &got);\n        if (rc == RAD_E_STATE) { s.early_off = true; continue; }\n        if (rc < 0) continue;\n        s.early_indexed = got.indexed;\n        s.early_tail = got.tail;\n        s.early_gen = got.tail_gen;\n        /* What it indexed is its own: an adoption of it after a preemption is no reuse. */\n        r.cache_counted = (int32_t)std::max<int64_t>(r.cache_counted, got.indexed);\n        if (got.indexed < mk.pos) s.early_off = true;\n    }\n    early_marks_.clear();\n}\n\n',
          'void Scheduler::publish_committed_prefill() {'),
    _edit('early-publish-scheduler-cpp-2',
          '    last_prefill_ids_.clear();\n',
          '    last_prefill_ids_.clear();\n    early_marks_.clear();\n',
          '    last_prefill_ids_.clear();\n    early_marks_.clear();'),
    _edit('early-publish-scheduler-cpp-3',
          '            else pc_->commit_checkpoint(r, cpos);\n',
          '            else {\n                pc_->commit_checkpoint(r, cpos);\n                /* A prompt checkpoint of a request still prefilling: its entries up to it can be\n                 * indexed once the step is done (publish_committed_prefill). */\n                if (cfg_.prefix_cache_early_publish && cfg_.prefix_cache && e.is_prefill &&\n                    cpos <= (int64_t)r.prompt.size())\n                    early_marks_.push_back({ e.slot, r.id, cpos });\n            }\n',
          '                pc_->commit_checkpoint(r, cpos);'),
    _edit('early-publish-scheduler-cpp-4',
          '    if (pc_) { m.prefix_evictions = pc_->evictions();\n',
          '    if (pc_) { m.prefix_evictions = pc_->evictions();\n               const IPrefixCache::EarlyCounts ec = pc_->early_counts();\n               m.prefix_early_published = ec.published;\n               m.prefix_early_admissions = ec.admissions;\n               m.prefix_early_adopted_tokens = ec.adopted_tokens;\n',
          '               const IPrefixCache::EarlyCounts ec = pc_->early_counts();'),
))

CORE_MEM_PREFIX_H = FilePatch(path="core/mem/prefix.h", language="none", description="PrefixCache::append_prompt, the publisher of an early entry, and the early counters", edits=(
    _edit('early-publish-prefix-h-1',
          '    /* A request adopted the entries covering tokens [from, upto): each counts one reuse. */\n    void note_adopted(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm, int64_t from,\n                      int64_t upto);\n',
          "    /* A request adopted the entries covering tokens [from, upto): each counts one reuse. Adopted\n     * entries a still-running request published early are counted too (Stats::early_*). */\n    void note_adopted(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm, int64_t from,\n                      int64_t upto);\n\n    /* ---------------- early publication (--prefix-cache-early-publish) ----------------\n     * A request still prefilling indexes the whole entries [from, upto) of its prompt, so another\n     * request can adopt them before this one closes. Only up to a committed, valid checkpoint at\n     * upto * block_size() where the model has recurrent state: an entry below no snapshot saves no\n     * work. O(upto - from): the chain is hashed on from `parent` (the entry at from - 1, or none at\n     * 0, with its generation), and nothing else is touched. Existing entries are kept as they are\n     * (never rebound or overwritten); an entry off the card or not this content ends the append.\n     * No tier note, session or reuse count: the close's insert() does those once. `blocks[i]` is the\n     * block table of cached_groups()[i]. Positions are in tokens, whole entries (from, upto, indexed). */\n    struct Appended {\n        int64_t indexed = 0;         /* tokens of the prompt now indexed in a row from the start */\n        int64_t added = 0;           /* of them, entries this call made */\n        BlockHash tail;              /* the entry at indexed - 1 */\n        uint64_t tail_gen = 0;\n    };\n    int append_prompt(uint64_t session, const int32_t* tokens, int64_t n_tokens,\n                      const std::vector<MMContentKey>& mm, const std::vector<std::vector<int32_t>>& blocks,\n                      int64_t from_tokens, int64_t upto_tokens, const BlockHash& parent, uint64_t parent_gen,\n                      Appended* out);\n\n",
          '    /* A request adopted the entries covering tokens [from, upto): each counts one reuse. Adopted'),
    _edit('early-publish-prefix-h-2',
          '        int64_t subtree = 0, evict_blocked = 0;\n',
          '        int64_t subtree = 0, evict_blocked = 0;\n        /* Early publication: entries made by append_prompt; admissions that adopted at least one\n         * entry whose publisher was still running, and the tokens of those entries. */\n        int64_t early_published = 0, early_admissions = 0, early_adopted_tokens = 0;\n',
          '        /* Early publication: entries made by append_prompt; admissions that adopted at least one'),
    _edit('early-publish-prefix-h-3',
          "        uint64_t lru_seq = 0;           /* when it last went to the LRU's back: larger is later in the list */\n",
          "        uint64_t lru_seq = 0;           /* when it last went to the LRU's back: larger is later in the list */\n        uint64_t early_from = 0;        /* the request that published it early (append_prompt), or 0 */\n",
          '        uint64_t early_from = 0;        /* the request that published it early (append_prompt), or 0 */'),
    _edit('early-publish-prefix-h-4',
          '     * found with no copy. */\n',
          '     * found with no copy. */\n    /* Requests that published early and are still running: from their first append_prompt to their\n     * insert() or release() (a close or a preemption). */\n    std::unordered_set<uint64_t> early_live_;\n',
          '    /* Requests that published early and are still running: from their first append_prompt to their'),
    _edit('early-publish-prefix-h-5',
          "    std::vector<BlockHash> walk_;                          /* remove_subtree's scratch */\n",
          "    std::vector<BlockHash> walk_;                          /* remove_subtree's scratch */\n    std::vector<BlockHash> append_keys_;                   /* append_prompt's scratch */\n",
          "    std::vector<BlockHash> append_keys_;                   /* append_prompt's scratch */"),
))

CORE_MEM_PREFIX_CPP = FilePatch(path="core/mem/prefix.cpp", language="none", description="append_prompt: O(new entries), from a checked parent, up to a committed snapshot; early adoptions counted", edits=(
    _edit('early-publish-prefix-cpp-1',
          '    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;\n',
          '    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;\n    if (!early_live_.empty()) early_live_.erase(session);\n',
          '    if (!early_live_.empty()) early_live_.erase(session);'),
    _edit('early-publish-prefix-cpp-2',
          '    if (!enabled_ || !tiers_ || block_size_ <= 0) return;\n    const int64_t n = std::min<int64_t>(upto, (int64_t)tokens.size()) / block_size_;\n    const std::vector<BlockHash> hs = chain_all(tokens, mm, n);\n    for (int64_t b = std::max<int64_t>(0, from) / block_size_; b < n; ++b) {\n        const auto it = map_.find(hs[(size_t)b]);\n        if (it != map_.end()) set_reuse(it->second, reuse_of(it->second) + 1u);\n    }\n',
          "    if (!enabled_ || (!tiers_ && early_live_.empty()) || block_size_ <= 0) return;\n    const int64_t n = std::min<int64_t>(upto, (int64_t)tokens.size()) / block_size_;\n    const std::vector<BlockHash> hs = chain_all(tokens, mm, n);\n    int64_t early = 0;\n    for (int64_t b = std::max<int64_t>(0, from) / block_size_; b < n; ++b) {\n        const auto it = map_.find(hs[(size_t)b]);\n        if (it == map_.end()) continue;\n        if (tiers_) set_reuse(it->second, reuse_of(it->second) + 1u);\n        early += it->second.early_from != 0 && early_live_.count(it->second.early_from) != 0;\n    }\n    if (early > 0) {\n        ++stats_.early_admissions;\n        stats_.early_adopted_tokens += early * block_size_;\n    }\n}\n\nint PrefixCache::append_prompt(uint64_t session, const int32_t* tokens, int64_t n_tokens,\n                               const std::vector<MMContentKey>& mm, const std::vector<std::vector<int32_t>>& blocks,\n                               int64_t from_tokens, int64_t upto_tokens, const BlockHash& parent,\n                               uint64_t parent_gen,\n                               Appended* out) {\n    *out = Appended{};\n    out->indexed = from_tokens;\n    out->tail = parent;\n    out->tail_gen = parent_gen;\n    if (!enabled_ || block_size_ <= 0) return RAD_E_UNSUPPORTED;\n    if (from_tokens < 0 || from_tokens % block_size_ != 0 || upto_tokens > n_tokens || blocks.size() != groups_.size())\n        return RAD_E_INVAL;\n    const int64_t from = from_tokens / block_size_, upto = upto_tokens / block_size_;\n    if (upto <= from) return RAD_OK;\n    for (size_t g = 0; g < blocks.size(); ++g)\n        if ((int64_t)blocks[g].size() < upto * per_[g]) return RAD_E_INVAL;\n    /* The parent must still be the one this request indexed, in VRAM: one removed (with its subtree,\n     * by closure), demoted, or replaced by a new publication of the key ends early publication for\n     * the request rather than leave an entry whose parent is elsewhere. */\n    if (from > 0) {\n        const auto p = map_.find(parent);\n        if (p == map_.end() || !p->second.in_lru || p->second.gen != parent_gen || p->second.depth != from - 1)\n            return RAD_E_STATE;\n    } else if (parent.valid()) {\n        return RAD_E_INVAL;\n    }\n    /* The keys first, so that with recurrent state nothing is indexed below no snapshot. */\n    append_keys_.clear();\n    BlockHash h = parent;\n    for (int64_t b = from; b < upto; ++b) {\n        h = chain_block_hash(h, tokens + b * block_size_, (int32_t)block_size_, mm.data(), (int32_t)mm.size(),\n                             b * block_size_);\n        append_keys_.push_back(h);\n    }\n    if (has_linear_) {\n        const auto ck = ck_by_prefix_.find(h);\n        if (ck == ck_by_prefix_.end() || !ck->second.valid || ck->second.dead || ck->second.pos != upto * block_size_)\n            return RAD_E_NOTFOUND;\n    }\n    const uint64_t now = rad_mono_ns();\n    Entry* prev = from > 0 ? &map_.find(parent)->second : nullptr;\n    BlockHash prev_key = parent;\n    for (int64_t b = from; b < upto; ++b) {\n        const BlockHash& k = append_keys_[(size_t)(b - from)];\n        const int32_t* src = tokens + b * block_size_;\n        auto it = map_.find(k);\n        if (it != map_.end()) {\n            /* Already indexed: kept as it is. Off the card, or not this content and place, it ends the\n             * append; the close's insert() handles what follows. */\n            if (!it->second.in_lru || it->second.depth != b || !same_tokens(it->second, src)) break;\n        } else {\n            Entry e;\n            if (!retain_entry(blocks, b, &e.blocks)) break;\n            e.tokens.assign(src, src + block_size_);\n            e.used_ns = now;\n            e.depth = b;\n            e.gen = ++gen_;\n            e.early_from = session;\n            /* A key that was removed before keeps the count it had, gaining nothing for coming back\n             * from its own request. */\n            const auto ghost = ghost_.find(k);\n            if (ghost != ghost_.end()) {\n                set_reuse(e, aged(ghost->second.reuse, ghost->second.epoch));\n                ghost_.erase(ghost);\n            }\n            if (orphans_.capacity() - orphans_.size() <= map_.size())\n                orphans_.reserve(orphans_.size() + 2 * map_.size() + 16);\n            it = map_.emplace(k, std::move(e)).first;\n            lru_push(k, it->second);\n            if (prev) {\n                if (prev->n_children < 255) ++prev->n_children;\n                link(k, it->second, prev_key);\n            }\n            ++out->added;\n            ++stats_.early_published;\n        }\n        prev = &it->second;\n        prev_key = k;\n        out->indexed = (b + 1) * block_size_;\n        out->tail = k;\n        out->tail_gen = it->second.gen;\n    }\n    if (out->added > 0) early_live_.insert(session);\n    return RAD_OK;\n",
          '    if (!enabled_ || (!tiers_ && early_live_.empty()) || block_size_ <= 0) return;'),
    _edit('early-publish-prefix-cpp-3',
          '    surplus_.clear();\n    cursor_ = lru_.end();\n',
          '    surplus_.clear();\n    early_live_.clear();\n    cursor_ = lru_.end();\n',
          '    early_live_.clear();'),
    _edit('early-publish-prefix-cpp-4',
          'void PrefixCache::release(uint64_t req) {\n',
          'void PrefixCache::release(uint64_t req) {\n    if (!early_live_.empty()) early_live_.erase(req);\n',
          '    if (!early_live_.empty()) early_live_.erase(req);'),
))

CORE_SERVER_IFACE_H = FilePatch(path="core/server/iface.h", language="none", description="the early-publication counters", edits=(
    _edit('early-publish-iface-h-1',
          '    int64_t prefix_evictions = 0;\n',
          "    int64_t prefix_evictions = 0;\n    /* --prefix-cache-early-publish: entries indexed while their request prefilled; admissions that\n     * adopted such an entry while its publisher still ran, and those entries' tokens. */\n    int64_t prefix_early_published = 0, prefix_early_admissions = 0, prefix_early_adopted_tokens = 0;\n",
          '    /* --prefix-cache-early-publish: entries indexed while their request prefilled; admissions that'),
))

CORE_SERVER_ADAPTERS_H = FilePatch(path="core/server/adapters.h", language="none", description="the early-publication counters", edits=(
    _edit('early-publish-adapters-h-1',
          '    o.prefix_evictions = m.prefix_evictions;\n',
          '    o.prefix_evictions = m.prefix_evictions;\n    o.prefix_early_published = m.prefix_early_published;\n    o.prefix_early_admissions = m.prefix_early_admissions;\n    o.prefix_early_adopted_tokens = m.prefix_early_adopted_tokens;\n',
          '    o.prefix_early_published = m.prefix_early_published;'),
))

CORE_SERVER_METRICS_H = FilePatch(path="core/server/metrics.h", language="none", description="the early-publication counters", edits=(
    _edit('early-publish-metrics-h-1',
          '    Counter c_prefix_evict_, c_prefix_ckpt_evict_;\n',
          '    Counter c_prefix_evict_, c_prefix_ckpt_evict_;\n    Counter c_early_published_, c_early_admissions_, c_early_adopted_;\n',
          '    Counter c_early_published_, c_early_admissions_, c_early_adopted_;'),
))

CORE_SERVER_METRICS_CPP = FilePatch(path="core/server/metrics.cpp", language="none", description="radiance:prefix_cache_early_{published,admissions,adopted_tokens}_total", edits=(
    _edit('early-publish-metrics-cpp-1',
          '    c_prefix_evict_.advance_to(m.prefix_evictions);\n',
          '    c_prefix_evict_.advance_to(m.prefix_evictions);\n    c_early_published_.advance_to(m.prefix_early_published);\n    c_early_admissions_.advance_to(m.prefix_early_admissions);\n    c_early_adopted_.advance_to(m.prefix_early_adopted_tokens);\n',
          '    c_early_published_.advance_to(m.prefix_early_published);'),
    _edit('early-publish-metrics-cpp-2',
          '              "Prefix-cache entries evicted (attention blocks).", L, c_prefix_evict_.get());\n',
          '              "Prefix-cache entries evicted (attention blocks).", L, c_prefix_evict_.get());\n    w.counter("radiance:prefix_cache_early_published_total",\n              "Prefix-cache entries indexed while their request was still prefilling "\n              "(--prefix-cache-early-publish).", L, c_early_published_.get());\n    w.counter("radiance:prefix_cache_early_admissions_total",\n              "Admissions that adopted at least one entry a still-running request had published.", L,\n              c_early_admissions_.get());\n    w.counter("radiance:prefix_cache_early_adopted_tokens_total",\n              "Tokens of those adopted entries.", L, c_early_adopted_.get());\n',
          '    w.counter("radiance:prefix_cache_early_published_total",'),
))

TESTS_MEM_TEST_CPP = FilePatch(path="tests/mem_test.cpp", language="none", description="a running prefill is indexed only up to a committed snapshot", edits=(
    _edit('early-publish-mem-test-cpp-tests-1',
          '/* ================================================================== the split lookup */\n',
          "/* ================================================================== the split lookup */\n\n/* --prefix-cache-early-publish on a model with recurrent state: a running prefill's entries are\n * indexed only up to a committed snapshot, so what a follower finds always resumes there. */\nTEST(early_publish_indexes_a_running_prefill_only_up_to_a_committed_snapshot) {\n    Fixture f;\n    CHECK_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/4));\n    const auto prompt = tok_run(9000, 320);     /* 20 blocks, still prefilling */\n    const std::vector<BlockHash> hs = chain_of(prompt);\n    CHECK_OK(f.kv.add_sequence(1));\n    CHECK_OK(f.kv.ensure(1, (int64_t)prompt.size()));\n    std::vector<std::vector<int32_t>> bt;\n    for (int32_t g : f.pc.cached_groups()) bt.push_back(f.kv.block_table(1, g));\n    PrefixCache::Appended got;\n    /* computed to 128 with no snapshot there: nothing is indexed */\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),\n             RAD_E_NOTFOUND);\n    CHECK_EQ(f.pc.size(), 0ll);\n    /* reserved is not saved: still nothing */\n    int32_t slot = -1;\n    CHECK_OK(f.pc.reserve_checkpoint(1, 128, hs[128 / 16 - 1], &slot));\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),\n             RAD_E_NOTFOUND);\n    f.pc.commit_checkpoint(hs[128 / 16 - 1]);\n    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got));\n    CHECK_EQ(got.indexed, 128ll);\n    CHECK_EQ(got.added, 8ll);\n    /* a follower with the same head resumes at the snapshot, before the publisher ends */\n    auto longer = prompt;\n    longer.push_back(1);\n    const CacheHit h = f.pc.lookup(longer, {});\n    CHECK_EQ(h.n_attn_tokens, 128);\n    CHECK_EQ(h.n_linear_tokens, 128);\n    CHECK_EQ(h.checkpoint_slot, slot);\n    /* the next snapshot at 192 extends it from where it ended, only once committed */\n    PrefixCache::Appended more;\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,\n                                got.tail_gen, &more), RAD_E_NOTFOUND);\n    ckpt_at(f, 1, hs, 192);\n    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,\n                                got.tail_gen, &more));\n    CHECK_EQ(more.indexed, 192ll);\n    CHECK_EQ(more.added, 4ll);\n    CHECK_EQ(f.pc.stats().early_published, 12ll);\n    f.kv.free_sequence(1);\n}\n",
          "/* --prefix-cache-early-publish on a model with recurrent state: a running prefill's entries are"),
))

TESTS_SCHED_FAKES_H = FilePatch(path="tests/sched_fakes.h", language="none", description="the fake prefix cache records early appends", edits=(
    _edit('early-publish-sched-fakes-h-tests-1',
          '    void commit_checkpoint(const Request&, int64_t pos) override { committed.push_back(pos); }\n',
          '    void commit_checkpoint(const Request&, int64_t pos) override { committed.push_back(pos); }\n    /* append_prompt: (request, from, upto) for each call; every one indexes all it is asked. */\n    struct Append { uint64_t id; int64_t from, upto; };\n    std::vector<Append> appends;\n    int append_prompt(const Request& r, const std::vector<std::vector<int32_t>>&, int64_t from, int64_t upto,\n                      const BlockHash&, uint64_t gen, Appended* out) override {\n        appends.push_back({ r.id, from, upto });\n        *out = { upto, (upto - from) / 16, BlockHash{}, gen + 1 };\n        return RAD_OK;\n    }\n',
          '    /* append_prompt: (request, from, upto) for each call; every one indexes all it is asked. */'),
))

TESTS_SCHED_TEST_CPP = FilePatch(path="tests/sched_test.cpp", language="none", description="a running prefill publishes its prompt up to each committed checkpoint, nothing with the option off", edits=(
    _edit('early-publish-sched-test-cpp-tests-1',
          '    CHECK_EQ(f.sch.metrics().checkpoints_written, 1ll);\n',
          '    CHECK_EQ(f.sch.metrics().checkpoints_written, 1ll);\n}\n\n/* --prefix-cache-early-publish: after each step, a prefill whose step committed a checkpoint in its\n * prompt indexes its entries up to it, from where the last ended; nothing with the option off, and\n * the request counts what it indexed as its own (Request::cache_counted). */\nTEST(a_running_prefill_publishes_its_prompt_up_to_each_committed_checkpoint) {\n    for (const bool on : { false, true }) {\n        Fixture f;\n        f.build();\n        f.cfg.prefix_cache_early_publish = on;\n        CHECK_OK(f.start());\n        const uint64_t a = f.submit(1100, 1);\n        for (int i = 0; i < 12 && f.sch.step(); ++i) {\n            f.commit_plain();\n            f.sch.publish_committed_prefill();\n        }\n        CHECK(!f.pc.committed.empty());\n        if (!on) {\n            CHECK(f.pc.appends.empty());\n            continue;\n        }\n        std::vector<int64_t> want;\n        for (const int64_t p : f.pc.committed) if (p <= 1100) want.push_back(p);\n        REQUIRE_EQ(f.pc.appends.size(), want.size());\n        int64_t from = 0;\n        for (size_t k = 0; k < want.size(); ++k) {\n            CHECK_EQ(f.pc.appends[k].id, a);\n            CHECK_EQ(f.pc.appends[k].from, from);\n            CHECK_EQ(f.pc.appends[k].upto, want[k]);\n            from = want[k];\n        }\n        const Request* r = f.sch.find(a);\n        if (r) CHECK(r->cache_counted >= want.back());\n    }\n',
          '/* --prefix-cache-early-publish: after each step, a prefill whose step committed a checkpoint in its'),
))

PATCHES = (CORE_RAD_CORE_H, CORE_CONFIG_CPP, CORE_ENGINE_CPP, CORE_SCHED_MEM_IFACE_H, CORE_SCHED_METRICS_H, CORE_SCHED_SCHEDULER_H, CORE_SCHED_SCHEDULER_CPP, CORE_MEM_PREFIX_H, CORE_MEM_PREFIX_CPP, CORE_SERVER_IFACE_H, CORE_SERVER_ADAPTERS_H, CORE_SERVER_METRICS_H, CORE_SERVER_METRICS_CPP, TESTS_MEM_TEST_CPP, TESTS_SCHED_FAKES_H, TESTS_SCHED_TEST_CPP)
