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
    # v2.5.0 draft: the 2.4.1 static-table help row (early-publish-config-cpp-1), the S()
    # parse branch (early-publish-config-cpp-2) and the explain lambda
    # (early-publish-config-cpp-3) are one declarative kOpts entry in 2.5.0's rewritten
    # CLI; they merge into this single edit. opt_flag() gives exactly the old parse
    # (c->prefix_cache_early_publish = true) and the old explain (onoff(...)). Inserted
    # where the old rows sat: after --checkpoint-draft-window, before --prefix-resume.
    # early-publish-config-cpp-2 and -3 are dropped: 2.5.0's option table already does
    # exactly what they did (one ConfigOpt per flag drives --help, parsing and the
    # startup report, core/config.cpp:193-194).
    Edit(id='early-publish-config-cpp-1',
         anchor=re.escape('        opt_bool("--prefix-resume", "MODE",\n'),
         mode="replace",
         text=('        opt_flag("--prefix-cache-early-publish",\n'
               '                "while a prompt is still prefilling, index its whole entries\\n"\n'
               '                "                                    up to each checkpoint it commits, so a request with the\\n"\n'
               '                "                                    same head adopts them before it ends (VRAM only). Off by\\n"\n'
               '                "                                    default. Needs the prefix cache",\n'
               '                &Config::prefix_cache_early_publish),\n'
               '        opt_bool("--prefix-resume", "MODE",\n'),
         guard=re.escape('opt_flag("--prefix-cache-early-publish",'),
         expect_matches=1,
         max_span_lines=2,
         rationale="v2.5.0 declarative option table (config_opts()'s kOpts): --prefix-cache-early-publish's "
                   "help, parse and show as one opt_flag entry after --checkpoint-draft-window"),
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
          "\n    /* --prefix-cache-early-publish: index the whole prompt entries over tokens [from, upto) a\n     * request still prefilling has computed, from the entry `parent` (generation `parent_gen`) it\n     * indexed before, or from the start. `tables[i]` points at cached_groups()[i]'s block table. Fills the\n     * tokens now indexed in a row, the entries this call made, and the last entry's key and\n     * generation (PrefixCache::append_prompt). */\n    struct Appended {\n        int64_t indexed = 0, added = 0;\n        BlockHash tail;\n        uint64_t tail_gen = 0;\n    };\n    virtual int append_prompt(const Request&, const std::vector<const std::vector<int32_t>*>&, int64_t, int64_t,\n                              const BlockHash&, uint64_t, Appended*) {\n        return RAD_E_UNSUPPORTED;\n    }\n    /* The request's run ended by preemption: what it indexed early is ordinary from here on\n     * (PrefixCache::end_append). release() does the same for a request that ends. */\n    virtual void end_append(const Request&) {}\n\n    /* Release the least recently used entries and their KV references. The scheduler tries this\n",
          '    /* --prefix-cache-early-publish: index the whole prompt entries over tokens [from, upto) a'),
    _edit('early-publish-mem-iface-h-2',
          '    virtual int64_t evictions() const = 0;\n',
          "    virtual int64_t evictions() const = 0;\n    /* --prefix-cache-early-publish: entries indexed early; admissions that adopted at least one\n     * entry a still-running request published, and those entries' tokens. */\n    struct EarlyCounts { int64_t published = 0, admissions = 0, adopted_tokens = 0; };\n    virtual EarlyCounts early_counts() const { return {}; }\n",
          '    /* --prefix-cache-early-publish: entries indexed early; admissions that adopted at least one'),
    _edit('early-publish-mem-iface-h-3',
          '    const std::vector<int32_t>& cached_groups() const override { return m->cached_groups(); }\n    void set_drafter_floor(int64_t tokens) override { m->set_drafter_floor(tokens); }\n\n    /* Indexes prompt ++ output: the next turn sends the reply back in its prompt, so indexing the\n     * prompt alone would stop hitting at the first assistant token. */\n    int insert(const Request& r, const std::vector<std::vector<int32_t>>& blocks,\n               int64_t n_tokens) override {\n        const std::vector<int32_t> toks = sequence_tokens(r);\n        if (n_tokens > (int64_t)toks.size()) n_tokens = (int64_t)toks.size();\n        /* r.id is the session, the same id reserve_checkpoint keys its snapshots by.\n         * The slot rides along so the session row knows which adapter answered last. */\n        media_keys(r, &mm_, salt_id);\n        return m->insert(r.id, toks, mm_, blocks, n_tokens, r.session_label, r.lora_slot, r.cache_counted);\n',
          '    void end_append(const Request& r) override { m->end_append(r.id); }\n    const std::vector<int32_t>& cached_groups() const override { return m->cached_groups(); }\n    void set_drafter_floor(int64_t tokens) override { m->set_drafter_floor(tokens); }\n\n    /* Indexes prompt ++ output: the next turn sends the reply back in its prompt, so indexing the\n     * prompt alone would stop hitting at the first assistant token. */\n    int insert(const Request& r, const std::vector<std::vector<int32_t>>& blocks,\n               int64_t n_tokens) override {\n        const std::vector<int32_t> toks = sequence_tokens(r);\n        if (n_tokens > (int64_t)toks.size()) n_tokens = (int64_t)toks.size();\n        /* r.id is the session, the same id reserve_checkpoint keys its snapshots by.\n         * The slot rides along so the session row knows which adapter answered last. */\n        media_keys(r, &mm_, salt_id);\n        return m->insert(r.id, toks, mm_, blocks, n_tokens, r.session_label, r.lora_slot, r.cache_counted);\n    }\n    int append_prompt(const Request& r, const std::vector<const std::vector<int32_t>*>& tables, int64_t from,\n                      int64_t upto, const BlockHash& parent, uint64_t parent_gen, Appended* out) override {\n        media_keys(r, &mm_, salt_id);\n        typename PC::Appended got;\n        const int rc = m->append_prompt(r.id, r.prompt.data(), (int64_t)r.prompt.size(), mm_, tables, from, upto,\n                                        parent, parent_gen, &got);\n        *out = { got.indexed, got.added, got.tail, got.tail_gen };\n        return rc;\n',
          '    void end_append(const Request& r) override { m->end_append(r.id); }'),
    _edit('early-publish-mem-iface-h-4',
          '    int64_t evictions() const override { return m->stats().evictions; }\n',
          '    int64_t evictions() const override { return m->stats().evictions; }\n    EarlyCounts early_counts() const override {\n        const auto& s = m->stats();\n        return { s.early_published, s.early_admissions, s.early_adopted_tokens };\n    }\n',
          '    EarlyCounts early_counts() const override {'),
))

# v2.5.0 draft: the prefix counters moved from core/sched/metrics.h into
# core/sched/metrics_common.h's SchedMetricsCommon (2.5.0 split: SchedMetrics in
# sched/metrics.h and the server's SchedMetrics in server/iface.h both inherit it,
# and bridge_metrics copies the common half whole). The anchor and the inserted
# text are unchanged; only the file moved.
CORE_SCHED_METRICS_H = FilePatch(path="core/sched/metrics_common.h", language="none", description="the early-publication counters", edits=(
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
          "    std::vector<uint64_t> last_prefill_ids_;\n    /* --prefix-cache-early-publish: (slot, request id, checkpoint position) for each prefill whose\n     * checkpoint this step's commit made valid; read by publish_committed_prefill. */\n    struct EarlyMark { int32_t slot; uint64_t id; int64_t pos; };\n    std::vector<EarlyMark> early_marks_;\n    std::vector<const std::vector<int32_t>*> early_tables_;   /* publish_committed_prefill's, kept for capacity */\n",
          '    /* --prefix-cache-early-publish: (slot, request id, checkpoint position) for each prefill whose'),
))

CORE_SCHED_SCHEDULER_CPP = FilePatch(path="core/sched/scheduler.cpp", language="none", description="the commit marks a running prefill's committed checkpoint; publish_committed_prefill indexes up to it", edits=(
    _edit('early-publish-scheduler-cpp-1',
          '\nvoid Scheduler::close_request(SchedReq& s, ReqState st, const char* reason, bool defer_free,\n',
          "\nvoid Scheduler::publish_committed_prefill() {\n    if (!cfg_.prefix_cache_early_publish || !cfg_.prefix_cache || !pc_) return;\n    std::lock_guard<std::mutex> lk(mu_);\n    if (early_marks_.empty()) return;\n    const std::vector<int32_t>& cg = pc_->cached_groups();\n    for (const EarlyMark& mk : early_marks_) {\n        if (mk.slot < 0 || (size_t)mk.slot >= reqs_.size() || !reqs_[(size_t)mk.slot]) continue;\n        SchedReq& s = *reqs_[(size_t)mk.slot];\n        Request& r = *s.req;\n        /* Only the request that committed it, still running, still holding its prefix from position 0. */\n        if (r.id != mk.id || r.state != ReqState::Running || s.early_off || cg.empty() ||\n            !kv_->has_sequence(r.id) || kv_->has_runtime_window(r.id) || mk.pos > r.n_computed)\n            continue;\n        /* A preemption recomputes from the start: the chain is walked again from there. */\n        if (s.early_indexed > r.n_computed) {\n            s.early_indexed = 0;\n            s.early_tail = BlockHash{};\n            s.early_gen = 0;\n        }\n        if (mk.pos <= s.early_indexed) continue;\n        /* The tables are read in place: no copy of a long prompt's blocks at every checkpoint. */\n        early_tables_.assign(cg.size(), nullptr);\n        bool ok = true;\n        for (size_t i = 0; i < cg.size() && ok; ++i) {\n            ok = kv_->first_block_pos(r.id, cg[i]) == 0;\n            if (ok) early_tables_[i] = &kv_->block_table(r.id, cg[i]);\n        }\n        if (!ok) continue;\n        IPrefixCache::Appended got;\n        const int rc = pc_->append_prompt(r, early_tables_, s.early_indexed, mk.pos, s.early_tail, s.early_gen, &got);\n        if (rc == RAD_E_STATE) { s.early_off = true; continue; }\n        if (rc < 0) continue;\n        s.early_indexed = got.indexed;\n        s.early_tail = got.tail;\n        s.early_gen = got.tail_gen;\n        /* What it indexed is its own: an adoption of it after a preemption is no reuse. */\n        r.cache_counted = (int32_t)std::max<int64_t>(r.cache_counted, got.indexed);\n        if (got.indexed < mk.pos) s.early_off = true;\n    }\n    early_marks_.clear();\n}\n\nvoid Scheduler::close_request(SchedReq& s, ReqState st, const char* reason, bool defer_free,\n",
          'void Scheduler::publish_committed_prefill() {'),
    _edit('early-publish-scheduler-cpp-2',
          '    const bool published = publish_prefix(s);\n',
          '    const bool published = publish_prefix(s);\n    if (cfg_.prefix_cache && pc_) pc_->end_append(r);   /* also when nothing was published */\n',
          '    if (cfg_.prefix_cache && pc_) pc_->end_append(r);   /* also when nothing was published */'),
    _edit('early-publish-scheduler-cpp-3',
          '    last_prefill_ids_.clear();\n',
          '    last_prefill_ids_.clear();\n    early_marks_.clear();\n',
          '    last_prefill_ids_.clear();\n    early_marks_.clear();'),
    _edit('early-publish-scheduler-cpp-4',
          '                pc_->commit_checkpoint(r, cpos);\n            }\n',
          '                pc_->commit_checkpoint(r, cpos);\n                /* A prompt checkpoint of a request still prefilling: its entries up to it can be\n                 * indexed once the step is done (publish_committed_prefill). */\n                if (cfg_.prefix_cache_early_publish && cfg_.prefix_cache && e.is_prefill &&\n                    cpos <= (int64_t)r.prompt.size())\n                    early_marks_.push_back({ e.slot, r.id, cpos });\n            }\n',
          '                    early_marks_.push_back({ e.slot, r.id, cpos });'),
    _edit('early-publish-scheduler-cpp-5',
          '    if (pc_) { m.prefix_evictions = pc_->evictions();\n',
          '    if (pc_) { m.prefix_evictions = pc_->evictions();\n               const IPrefixCache::EarlyCounts ec = pc_->early_counts();\n               m.prefix_early_published = ec.published;\n               m.prefix_early_admissions = ec.admissions;\n               m.prefix_early_adopted_tokens = ec.adopted_tokens;\n',
          '               const IPrefixCache::EarlyCounts ec = pc_->early_counts();'),
))

CORE_MEM_PREFIX_H = FilePatch(path="core/mem/prefix.h", language="none", description="PrefixCache::append_prompt, the publisher of an early entry, and the early counters", edits=(
    _edit('early-publish-prefix-h-1',
          '    /* A request adopted the entries covering tokens [from, upto): each counts one reuse. */\n    void note_adopted(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm, int64_t from,\n                      int64_t upto);\n',
          "    /* A request adopted the entries covering tokens [from, upto): each counts one reuse. Adopted\n     * entries a still-running request published early are counted too (Stats::early_*). */\n    void note_adopted(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm, int64_t from,\n                      int64_t upto);\n\n    /* ---------------- early publication (--prefix-cache-early-publish) ----------------\n     * A request still prefilling indexes the whole entries [from, upto) of its prompt, so another\n     * request can adopt them before this one closes. Only up to a committed, valid checkpoint at\n     * upto * block_size() where the model has recurrent state: an entry below no snapshot saves no\n     * work. O(upto - from): the chain is hashed on from `parent` (the entry at from - 1, or none at\n     * 0, with its generation), and nothing else is touched. Existing entries are kept as they are\n     * (never rebound or overwritten); an entry off the card or not this content ends the append.\n     * No tier note, session or reuse count: the close's insert() does those once, and the entries stay off the LRU\n     * until then (Entry::unlisted). `tables[i]` is the block table of cached_groups()[i], read in place. Positions\n     * are in tokens, whole entries (from, upto, indexed). */\n    struct Appended {\n        int64_t indexed = 0;         /* tokens of the prompt now indexed in a row from the start */\n        int64_t added = 0;           /* of them, entries this call made */\n        BlockHash tail;              /* the entry at indexed - 1 */\n        uint64_t tail_gen = 0;\n    };\n    int append_prompt(uint64_t session, const int32_t* tokens, int64_t n_tokens,\n                      const std::vector<MMContentKey>& mm, const std::vector<const std::vector<int32_t>*>& tables,\n                      int64_t from_tokens, int64_t upto_tokens, const BlockHash& parent, uint64_t parent_gen,\n                      Appended* out);\n\n",
          '    /* A request adopted the entries covering tokens [from, upto): each counts one reuse. Adopted'),
    _edit('early-publish-prefix-h-2',
          '    int64_t resident() const { return (int64_t)lru_.size(); }\n',
          '    int64_t resident() const { return (int64_t)lru_.size() + unlisted_; }\n',
          '    int64_t resident() const { return (int64_t)lru_.size() + unlisted_; }'),
    _edit('early-publish-prefix-h-3',
          '    void release(uint64_t req);\n',
          '    void release(uint64_t req);\n    /* The run that was publishing early ended (a preemption): its entries join the list whether or\n     * not anything was published for it. */\n    void end_append(uint64_t session) {\n        if (!early_owned_.empty() || !early_live_.empty()) early_join(session);\n    }\n',
          '    /* The run that was publishing early ended (a preemption): its entries join the list whether or'),
    _edit('early-publish-prefix-h-4',
          '        int64_t subtree = 0, evict_blocked = 0;\n',
          '        int64_t subtree = 0, evict_blocked = 0;\n        /* Early publication: entries made by append_prompt; admissions that adopted at least one\n         * entry whose publisher was still running, and the tokens of those entries. */\n        int64_t early_published = 0, early_admissions = 0, early_adopted_tokens = 0;\n',
          '        /* Early publication: entries made by append_prompt; admissions that adopted at least one'),
    _edit('early-publish-prefix-h-5',
          "        uint64_t lru_seq = 0;           /* when it last went to the LRU's back: larger is later in the list */\n",
          "        uint64_t lru_seq = 0;           /* when it last went to the LRU's back: larger is later in the list */\n        uint64_t early_from = 0;        /* the request that published it early (append_prompt), or 0 */\n        uint32_t early_epoch = 0;       /* which of that request's runs (early_live_) */\n        /* Published early by a request still running: resident and found by lookup, but on no list, so eviction,\n         * demotion and the copy front never reach it while its publisher's sequence holds it. It joins the LRU when\n         * that request publishes or is released (early_join). */\n        bool unlisted = false;\n",
          '        uint64_t early_from = 0;        /* the request that published it early (append_prompt), or 0 */'),
    _edit('early-publish-prefix-h-6',
          '     * found with no copy. */\n',
          "     * found with no copy. */\n    /* Requests that published early and are still running: from their first append_prompt to their\n     * insert() or release() (a close or a preemption). */\n    std::unordered_map<uint64_t, uint32_t> early_live_;   /* request -> the epoch of its current run */\n    uint32_t early_epoch_ = 0;\n    /* Each running publisher's unlisted entries, in chain order, by key and generation: a key removed since,\n     * even one another publisher has made again, is skipped. */\n    std::unordered_map<uint64_t, std::vector<std::pair<BlockHash, uint64_t>>> early_owned_;\n    mutable int64_t unlisted_ = 0;\n    /* The request's early entries join the LRU (deepest first, as insert() orders a chain) and its run ends. */\n    /* Out of memory in here ends the process: a join half done would leave an entry off the list for good, or listed\n     * with no tier record, which stops an exclusive method's copies at it. noexcept keeps a caller that catches\n     * exceptions, as the HTTP threads do, from serving on in that state. */\n    void early_join(uint64_t session) noexcept;\n",
          '    /* Requests that published early and are still running: from their first append_prompt to their'),
    _edit('early-publish-prefix-h-7',
          "    std::vector<int64_t> reserve_;                         /* note_reserve, per cached group (groups_ order) */\n    std::vector<std::pair<BlockHash, uint64_t>> orphans_;  /* drop_offdevice -> settle, with the gen dropped */\n    std::vector<BlockHash> ck_orphans_;                    /* snapshots whose prefix went while they were in use */\n    uint64_t gen_ = 0;\n    /* A live sequence also holds one of this entry's blocks, so releasing it frees nothing. */\n    bool shared_with_live(const Entry& e) const;\n    /* Whether `e` holds the block_size_ token ids at `src`, so a hash collision is a miss. */\n    bool same_tokens(const Entry& e, const int32_t* src) const;\n    /* Gives the entry's blocks in every group back to the KV manager. */\n    void release_blocks(const Entry& e);\n    /* Takes the cache's reference on the blocks of entry `b` of a sequence's tables `bt` (one per\n     * cached group) into `out`, entry_groups_ order; on a refusal releases exactly what it took\n     * and returns false. */\n",
          "    std::vector<BlockHash> append_keys_;                   /* append_prompt's scratch */\n    std::vector<int64_t> reserve_;                         /* note_reserve, per cached group (groups_ order) */\n    std::vector<std::pair<BlockHash, uint64_t>> orphans_;  /* drop_offdevice -> settle, with the gen dropped */\n    std::vector<BlockHash> ck_orphans_;                    /* snapshots whose prefix went while they were in use */\n    uint64_t gen_ = 0;\n    /* A live sequence also holds one of this entry's blocks, so releasing it frees nothing. */\n    bool shared_with_live(const Entry& e) const;\n    /* Whether `e` holds the block_size_ token ids at `src`, so a hash collision is a miss. */\n    bool same_tokens(const Entry& e, const int32_t* src) const;\n    /* Gives the entry's blocks in every group back to the KV manager. */\n    void release_blocks(const Entry& e);\n    /* Takes the cache's reference on the blocks of entry `b` of a sequence's tables `bt` (one per\n     * cached group) into `out`, entry_groups_ order; on a refusal releases exactly what it took\n     * and returns false. */\n    bool retain_tables(const std::vector<const std::vector<int32_t>*>& tables, int64_t b, std::vector<int32_t>* out);\n",
          "    std::vector<BlockHash> append_keys_;                   /* append_prompt's scratch */"),
))

CORE_MEM_PREFIX_CPP = FilePatch(path="core/mem/prefix.cpp", language="none", description="append_prompt: O(new entries), from a checked parent, up to a committed snapshot; early adoptions counted", edits=(
    _edit('early-publish-prefix-cpp-1',
          '    surplus_leave(e);\n    if (e.in_front) {\n        e.in_front = false;\n        --clean_front_;\n    } else if (cursor_ == e.lru) {\n        ++cursor_;\n    }\n}\n\nvoid PrefixCache::lru_remove(Entry& e) const {\n    lru_leave_front(e);\n    lru_.erase(e.lru);\n    e.in_lru = false;\n}\n\nvoid PrefixCache::lru_to_back(Entry& e) const {\n',
          "    if (e.unlisted) return;\n    surplus_leave(e);\n    if (e.in_front) {\n        e.in_front = false;\n        --clean_front_;\n    } else if (cursor_ == e.lru) {\n        ++cursor_;\n    }\n}\n\nvoid PrefixCache::lru_remove(Entry& e) const {\n    if (e.unlisted) {\n        e.unlisted = false;\n        --unlisted_;\n        e.in_lru = false;\n        return;\n    }\n    lru_leave_front(e);\n    lru_.erase(e.lru);\n    e.in_lru = false;\n}\n\nvoid PrefixCache::lru_to_back(Entry& e) const {\n    if (e.unlisted) return;   /* a follower's hit: it stays off the list until its publisher ends */\n",
          "    if (e.unlisted) return;   /* a follower's hit: it stays off the list until its publisher ends */"),
    _edit('early-publish-prefix-cpp-2',
          '    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;\n',
          '    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;\n    if (!early_owned_.empty() || !early_live_.empty()) early_join(session);\n',
          '    if (!early_owned_.empty() || !early_live_.empty()) early_join(session);'),
    _edit('early-publish-prefix-cpp-3',
          '        for (int64_t b = 0; b < n_full; ++b)\n            tiers_->note_used(hs[(size_t)b], entries[(size_t)b]->blocks, now, b);\n',
          "        for (int64_t b = 0; b < n_full; ++b) {\n            /* Another request's, still publishing early: the tiers learn it when that one ends (early_join). */\n            if (entries[(size_t)b]->unlisted) continue;\n            tiers_->note_used(hs[(size_t)b], entries[(size_t)b]->blocks, now, b);\n        }\n",
          '        for (int64_t b = 0; b < n_full; ++b) {'),
    _edit('early-publish-prefix-cpp-4',
          '    if (!enabled_ || !tiers_ || block_size_ <= 0) return;\n    const int64_t n = std::min<int64_t>(upto, (int64_t)tokens.size()) / block_size_;\n    const std::vector<BlockHash> hs = chain_all(tokens, mm, n);\n    for (int64_t b = std::max<int64_t>(0, from) / block_size_; b < n; ++b) {\n        const auto it = map_.find(hs[(size_t)b]);\n        if (it != map_.end()) set_reuse(it->second, reuse_of(it->second) + 1u);\n    }\n',
          '    if (!enabled_ || (!tiers_ && early_live_.empty()) || block_size_ <= 0) return;\n    const int64_t n = std::min<int64_t>(upto, (int64_t)tokens.size()) / block_size_;\n    const std::vector<BlockHash> hs = chain_all(tokens, mm, n);\n    int64_t early = 0;\n    for (int64_t b = std::max<int64_t>(0, from) / block_size_; b < n; ++b) {\n        const auto it = map_.find(hs[(size_t)b]);\n        if (it == map_.end()) continue;\n        if (tiers_) set_reuse(it->second, reuse_of(it->second) + 1u);\n        if (it->second.early_from != 0) {\n            const auto live = early_live_.find(it->second.early_from);\n            early += live != early_live_.end() && live->second == it->second.early_epoch;\n        }\n    }\n    if (early > 0) {\n        ++stats_.early_admissions;\n        stats_.early_adopted_tokens += early * block_size_;\n    }\n}\n\nint PrefixCache::append_prompt(uint64_t session, const int32_t* tokens, int64_t n_tokens,\n                               const std::vector<MMContentKey>& mm,\n                               const std::vector<const std::vector<int32_t>*>& tables,\n                               int64_t from_tokens, int64_t upto_tokens, const BlockHash& parent,\n                               uint64_t parent_gen,\n                               Appended* out) {\n    *out = Appended{};\n    out->indexed = from_tokens;\n    out->tail = parent;\n    out->tail_gen = parent_gen;\n    if (!enabled_ || block_size_ <= 0) return RAD_E_UNSUPPORTED;\n    if (from_tokens < 0 || from_tokens % block_size_ != 0 || upto_tokens > n_tokens || tables.size() != groups_.size())\n        return RAD_E_INVAL;\n    const int64_t from = from_tokens / block_size_, upto = upto_tokens / block_size_;\n    if (upto <= from) return RAD_OK;\n    for (size_t g = 0; g < tables.size(); ++g)\n        if (!tables[g] || (int64_t)tables[g]->size() < upto * per_[g]) return RAD_E_INVAL;\n    /* The parent must still be the one this request indexed, in VRAM: one removed (with its subtree,\n     * by closure), demoted, or replaced by a new publication of the key ends early publication for\n     * the request rather than leave an entry whose parent is elsewhere. */\n    if (from > 0) {\n        const auto p = map_.find(parent);\n        if (p == map_.end() || !p->second.in_lru || p->second.gen != parent_gen || p->second.depth != from - 1)\n            return RAD_E_STATE;\n    } else if (parent.valid()) {\n        return RAD_E_INVAL;\n    }\n    /* The keys first, so that with recurrent state nothing is indexed below no snapshot. */\n    append_keys_.clear();\n    BlockHash h = parent;\n    for (int64_t b = from; b < upto; ++b) {\n        h = chain_block_hash(h, tokens + b * block_size_, (int32_t)block_size_, mm.data(), (int32_t)mm.size(),\n                             b * block_size_);\n        append_keys_.push_back(h);\n    }\n    if (has_linear_) {\n        const auto ck = ck_by_prefix_.find(h);\n        if (ck == ck_by_prefix_.end() || !ck->second.valid || ck->second.dead || ck->second.pos != upto * block_size_)\n            return RAD_E_NOTFOUND;\n    }\n    const uint64_t now = rad_mono_ns();\n    Entry* prev = from > 0 ? &map_.find(parent)->second : nullptr;\n    BlockHash prev_key = parent;\n    for (int64_t b = from; b < upto; ++b) {\n        const BlockHash& k = append_keys_[(size_t)(b - from)];\n        const int32_t* src = tokens + b * block_size_;\n        auto it = map_.find(k);\n        if (it != map_.end()) {\n            /* Already indexed: kept as it is. Off the card, or not this content and place, it ends the\n             * append; the close\'s insert() handles what follows. */\n            if (!it->second.in_lru || it->second.depth != b || !same_tokens(it->second, src)) break;\n        } else {\n            Entry e;\n            e.tokens.assign(src, src + block_size_);\n            e.used_ns = now;\n            e.depth = b;\n            e.gen = ++gen_;\n            e.early_from = session;\n            auto live = early_live_.find(session);\n            if (live == early_live_.end()) live = early_live_.emplace(session, ++early_epoch_).first;\n            e.early_epoch = live->second;\n            if (orphans_.capacity() - orphans_.size() <= map_.size())\n                orphans_.reserve(orphans_.size() + 2 * map_.size() + 16);\n            /* Listed as the publisher\'s first: should anything after this fail, an entry that is not made is\n             * skipped when it ends. */\n            early_owned_[session].emplace_back(k, e.gen);\n            /* The entry takes its blocks only once it is in the index: retain_tables gives back what it took\n             * when it cannot take all. Its list of them is made here, so that nothing between here and the entry\n             * being whole allocates for it. */\n            e.blocks.assign(entry_groups_.size(), -1);\n            it = map_.emplace(k, std::move(e)).first;\n            if (!retain_tables(tables, b, &it->second.blocks)) { map_.erase(it); break; }\n            /* A key that was removed before keeps the count it had, gaining nothing for coming back\n             * from its own request. */\n            const auto ghost = ghost_.find(k);\n            if (ghost != ghost_.end()) {\n                set_reuse(it->second, aged(ghost->second.reuse, ghost->second.epoch));\n                ghost_.erase(ghost);\n            }\n            it->second.in_lru = true;\n            it->second.unlisted = true;\n            ++unlisted_;\n            if (prev) {\n                if (prev->n_children < 255) ++prev->n_children;\n                link(k, it->second, prev_key);\n            }\n            ++out->added;\n            ++stats_.early_published;\n        }\n        prev = &it->second;\n        prev_key = k;\n        out->indexed = (b + 1) * block_size_;\n        out->tail = k;\n        out->tail_gen = it->second.gen;\n    }\n    return RAD_OK;\n}\n\nvoid PrefixCache::early_join(uint64_t session) noexcept try {\n    early_live_.erase(session);\n    const auto found = early_owned_.find(session);\n    if (found == early_owned_.end()) return;\n    const std::vector<std::pair<BlockHash, uint64_t>> mine = std::move(found->second);\n    early_owned_.erase(found);\n    const uint64_t now = rad_mono_ns();\n    /* The tiers first, in chain order as a publication reports it; then the list, deepest first. */\n    auto owned = [&](const std::pair<BlockHash, uint64_t>& k) -> Entry* {\n        const auto it = map_.find(k.first);\n        return it != map_.end() && it->second.unlisted && it->second.gen == k.second ? &it->second : nullptr;\n    };\n    if (tiers_ && demotable_)\n        for (const auto& k : mine)\n            if (const Entry* e = owned(k)) tiers_->note_used(k.first, e->blocks, now, e->depth);\n    for (auto k = mine.rbegin(); k != mine.rend(); ++k) {\n        Entry* e = owned(*k);\n        if (!e) continue;\n        e->unlisted = false;\n        --unlisted_;\n        lru_.push_back(k->first);\n        e->lru = std::prev(lru_.end());\n        e->lru_seq = ++lru_seq_;\n        if (cursor_ == lru_.end()) cursor_ = e->lru;\n        surplus_join(k->first, *e);\n    }\n} catch (const std::exception& e) {\n    RAD_ERR("kv prefix cache: %s while an early publication ended; stopping, as its entries cannot be left half joined",\n            e.what());\n    std::terminate();\n}\n\nbool PrefixCache::retain_tables(const std::vector<const std::vector<int32_t>*>& tables, int64_t b,\n                                std::vector<int32_t>* out) {\n    out->assign(entry_groups_.size(), -1);\n    size_t k = 0;\n    for (size_t g = 0; g < groups_.size(); ++g)\n        for (int32_t j = 0; j < per_[g]; ++j, ++k) {\n            const int32_t blk = (*tables[g])[(size_t)(b * per_[g] + j)];\n            if (kv_->retain_block(groups_[g], blk) >= 0) { (*out)[k] = blk; continue; }\n            for (size_t i = 0; i < k; ++i) kv_->release_block(entry_groups_[i], (*out)[i]);\n            out->clear();\n            return false;\n        }\n    return true;\n',
          '    if (!enabled_ || (!tiers_ && early_live_.empty()) || block_size_ <= 0) return;'),
    _edit('early-publish-prefix-cpp-5',
          '    surplus_.clear();\n    cursor_ = lru_.end();\n',
          '    surplus_.clear();\n    early_live_.clear();\n    early_owned_.clear();\n    unlisted_ = 0;\n    cursor_ = lru_.end();\n',
          '    early_live_.clear();'),
    _edit('early-publish-prefix-cpp-6',
          'void PrefixCache::release(uint64_t req) {\n',
          'void PrefixCache::release(uint64_t req) {\n    if (!early_owned_.empty() || !early_live_.empty()) early_join(req);\n',
          '    if (!early_owned_.empty() || !early_live_.empty()) early_join(req);'),
))

# v2.5.0 draft: early-publish-iface-h-1 (add the three counters to the server's
# SchedMetrics) and early-publish-adapters-h-1 (bridge them in bridge_metrics)
# are DROPPED as whole FilePatches: in 2.5.0 the server's SchedMetrics inherits
# rad::SchedMetricsCommon (core/server/iface.h:41) and bridge_metrics copies the
# common half whole (core/server/bridges.h:52
# `static_cast<rad::SchedMetricsCommon&>(o) = m;`), so the counters the retargeted
# early-publish-metrics-h-1 adds to SchedMetricsCommon are exported and bridged
# with no per-field line -- 2.5.0 already does exactly what those edits did.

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
          "/* ================================================================== the split lookup */\n\n/* --prefix-cache-early-publish on a model with recurrent state: a running prefill's entries are\n * indexed only up to a committed snapshot, so what a follower finds always resumes there. */\nTEST(early_publish_indexes_a_running_prefill_only_up_to_a_committed_snapshot) {\n    Fixture f;\n    CHECK_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/4));\n    const auto prompt = tok_run(9000, 320);     /* 20 blocks, still prefilling */\n    const std::vector<BlockHash> hs = chain_of(prompt);\n    CHECK_OK(f.kv.add_sequence(1));\n    CHECK_OK(f.kv.ensure(1, (int64_t)prompt.size()));\n    std::vector<const std::vector<int32_t>*> bt;\n    for (int32_t g : f.pc.cached_groups()) bt.push_back(&f.kv.block_table(1, g));\n    PrefixCache::Appended got;\n    /* computed to 128 with no snapshot there: nothing is indexed */\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),\n             RAD_E_NOTFOUND);\n    CHECK_EQ(f.pc.size(), 0ll);\n    /* reserved is not saved: still nothing */\n    int32_t slot = -1;\n    CHECK_OK(f.pc.reserve_checkpoint(1, 128, hs[128 / 16 - 1], &slot));\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),\n             RAD_E_NOTFOUND);\n    f.pc.commit_checkpoint(hs[128 / 16 - 1]);\n    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got));\n    CHECK_EQ(got.indexed, 128ll);\n    CHECK_EQ(got.added, 8ll);\n    /* a follower with the same head resumes at the snapshot, before the publisher ends */\n    auto longer = prompt;\n    longer.push_back(1);\n    const CacheHit h = f.pc.lookup(longer, {});\n    CHECK_EQ(h.n_attn_tokens, 128);\n    CHECK_EQ(h.n_linear_tokens, 128);\n    CHECK_EQ(h.checkpoint_slot, slot);\n    /* the next snapshot at 192 extends it from where it ended, only once committed */\n    PrefixCache::Appended more;\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,\n                                got.tail_gen, &more), RAD_E_NOTFOUND);\n    ckpt_at(f, 1, hs, 192);\n    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,\n                                got.tail_gen, &more));\n    CHECK_EQ(more.indexed, 192ll);\n    CHECK_EQ(more.added, 4ll);\n    CHECK_EQ(f.pc.stats().early_published, 12ll);\n    f.kv.free_sequence(1);\n}\n",
          "/* --prefix-cache-early-publish on a model with recurrent state: a running prefill's entries are"),
))

TESTS_SCHED_FAKES_H = FilePatch(path="tests/sched_fakes.h", language="none", description="the fake prefix cache records early appends", edits=(
    _edit('early-publish-sched-fakes-h-tests-1',
          '    void commit_checkpoint(const Request&, int64_t pos) override { committed.push_back(pos); }\n',
          '    void commit_checkpoint(const Request&, int64_t pos) override { committed.push_back(pos); }\n    std::vector<uint64_t> ended_runs;\n    void end_append(const Request& r) override { ended_runs.push_back(r.id); }\n    /* append_prompt: (request, from, upto) for each call; every one indexes all it is asked. */\n    struct Append { uint64_t id; int64_t from, upto; };\n    std::vector<Append> appends;\n    int append_prompt(const Request& r, const std::vector<const std::vector<int32_t>*>&, int64_t from, int64_t upto,\n                      const BlockHash&, uint64_t gen, Appended* out) override {\n        appends.push_back({ r.id, from, upto });\n        *out = { upto, (upto - from) / 16, BlockHash{}, gen + 1 };\n        return RAD_OK;\n    }\n',
          '    std::vector<uint64_t> ended_runs;'),
))

TESTS_SCHED_TEST_CPP = FilePatch(path="tests/sched_test.cpp", language="none", description="a running prefill publishes its prompt up to each committed checkpoint, nothing with the option off", edits=(
    _edit('early-publish-sched-test-cpp-tests-1',
          '    CHECK_EQ(f.sch.metrics().checkpoints_written, 1ll);\n',
          '    CHECK_EQ(f.sch.metrics().checkpoints_written, 1ll);\n}\n\n/* --prefix-cache-early-publish: after each step, a prefill whose step committed a checkpoint in its\n * prompt indexes its entries up to it, from where the last ended; nothing with the option off, and\n * the request counts what it indexed as its own (Request::cache_counted). */\nTEST(a_running_prefill_publishes_its_prompt_up_to_each_committed_checkpoint) {\n    for (const bool on : { false, true }) {\n        Fixture f;\n        f.build();\n        f.cfg.prefix_cache_early_publish = on;\n        CHECK_OK(f.start());\n        const uint64_t a = f.submit(1100, 1);\n        for (int i = 0; i < 12 && f.sch.step(); ++i) {\n            f.commit_plain();\n            f.sch.publish_committed_prefill();\n        }\n        CHECK(!f.pc.committed.empty());\n        if (!on) {\n            CHECK(f.pc.appends.empty());\n            continue;\n        }\n        std::vector<int64_t> want;\n        for (const int64_t p : f.pc.committed) if (p <= 1100) want.push_back(p);\n        REQUIRE_EQ(f.pc.appends.size(), want.size());\n        int64_t from = 0;\n        for (size_t k = 0; k < want.size(); ++k) {\n            CHECK_EQ(f.pc.appends[k].id, a);\n            CHECK_EQ(f.pc.appends[k].from, from);\n            CHECK_EQ(f.pc.appends[k].upto, want[k]);\n            from = want[k];\n        }\n        const Request* r = f.sch.find(a);\n        if (r) CHECK(r->cache_counted >= want.back());\n    }\n}\n\n/* A preemption ends the run that was publishing early, whether or not it publishes anything. */\nTEST(a_preemption_ends_the_early_publication_run) {\n    Fixture f;\n    f.build();\n    f.cfg.prefix_cache_early_publish = true;\n    CHECK_OK(f.start());\n    const uint64_t a = f.submit(1100, 1);\n    CHECK(f.sch.step() != nullptr);\n    f.commit_plain();\n    f.sch.publish_committed_prefill();\n    CHECK(f.pc.ended_runs.empty());\n    int asked = 0;\n    CHECK_EQ(f.sch.preempt_until([&] { return asked++ > 0; }), 1);\n    CHECK(f.pc.ended_runs == std::vector<uint64_t>{ a });\n',
          '/* --prefix-cache-early-publish: after each step, a prefill whose step committed a checkpoint in its'),
))

PATCHES = (CORE_RAD_CORE_H, CORE_CONFIG_CPP, CORE_ENGINE_CPP, CORE_SCHED_MEM_IFACE_H, CORE_SCHED_METRICS_H, CORE_SCHED_SCHEDULER_H, CORE_SCHED_SCHEDULER_CPP, CORE_MEM_PREFIX_H, CORE_MEM_PREFIX_CPP, CORE_SERVER_METRICS_H, CORE_SERVER_METRICS_CPP, TESTS_MEM_TEST_CPP, TESTS_SCHED_FAKES_H, TESTS_SCHED_TEST_CPP)
