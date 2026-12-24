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
          '\n        reclaim_tps_events();\n',
          "\n        reclaim_tps_events();\n        /* --prefix-cache-early-publish: after the step's draft passes, before the tier tick. */\n        if (cfg_.prefix_cache_early_publish) sched_.publish_committed_prefill();\n",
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
          '    void            step_finished(RadEvent done_ev = nullptr, bool synced = true);\n',
          "    void            step_finished(RadEvent done_ev = nullptr, bool synced = true);\n    /* --prefix-cache-early-publish: after step_finished (the step's draft passes are done with its\n     * buffers), each request whose prefill committed a checkpoint this step indexes its prompt's\n     * whole entries up to it. A no-op when the option is off. */\n    void            publish_committed_prefill();\n",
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
          '    int64_t resident() const { return (int64_t)lru_.size(); }\n',
          '    int64_t resident() const { return (int64_t)lru_.size() + unlisted_; }\n',
          '    int64_t resident() const { return (int64_t)lru_.size() + unlisted_; }'),
    _edit('early-publish-prefix-h-2',
          '        int64_t subtree = 0, evict_blocked = 0;\n',
          '        int64_t subtree = 0, evict_blocked = 0;\n        /* Early publication: entries made by append_prompt; admissions that adopted at least one\n         * entry whose publisher was still running, and the tokens of those entries. */\n        int64_t early_published = 0, early_admissions = 0, early_adopted_tokens = 0;\n',
          '        /* Early publication: entries made by append_prompt; admissions that adopted at least one'),
))

CORE_MEM_PREFIX_CPP = FilePatch(path="core/mem/prefix.cpp", language="none", description="append_prompt: O(new entries), from a checked parent, up to a committed snapshot; early adoptions counted", edits=(
    _edit('early-publish-prefix-cpp-2',
          '    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;\n',
          '    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;\n    if (!early_owned_.empty() || !early_live_.empty()) early_join(session);\n',
          '    if (!early_owned_.empty() || !early_live_.empty()) early_join(session);'),
    _edit('early-publish-prefix-cpp-3',
          '        for (int64_t b = 0; b < n_full; ++b)\n            tiers_->note_used(hs[(size_t)b], entries[(size_t)b]->blocks, now, b);\n',
          "        for (int64_t b = 0; b < n_full; ++b) {\n            /* Another request's, still publishing early: the tiers learn it when that one ends (early_join). */\n            if (entries[(size_t)b]->unlisted) continue;\n            tiers_->note_used(hs[(size_t)b], entries[(size_t)b]->blocks, now, b);\n        }\n",
          '        for (int64_t b = 0; b < n_full; ++b) {'),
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
          "/* ================================================================== the split lookup */\n\n/* --prefix-cache-early-publish on a model with recurrent state: a running prefill's entries are\n * indexed only up to a committed snapshot, so what a follower finds always resumes there. */\nTEST(early_publish_indexes_a_running_prefill_only_up_to_a_committed_snapshot) {\n    Fixture f;\n    CHECK_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/4));\n    const auto prompt = tok_run(9000, 320);     /* 20 blocks, still prefilling */\n    const std::vector<BlockHash> hs = chain_of(prompt);\n    CHECK_OK(f.kv.add_sequence(1));\n    CHECK_OK(f.kv.ensure(1, (int64_t)prompt.size()));\n    std::vector<const std::vector<int32_t>*> bt;\n    for (int32_t g : f.pc.cached_groups()) bt.push_back(&f.kv.block_table(1, g));\n    PrefixCache::Appended got;\n    /* computed to 128 with no snapshot there: nothing is indexed */\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),\n             RAD_E_NOTFOUND);\n    CHECK_EQ(f.pc.size(), 0ll);\n    /* reserved is not saved: still nothing */\n    int32_t slot = -1;\n    CHECK_OK(f.pc.reserve_checkpoint(1, 128, hs[128 / 16 - 1], &slot));\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),\n             RAD_E_NOTFOUND);\n    f.pc.commit_checkpoint(hs[128 / 16 - 1]);\n    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got));\n    CHECK_EQ(got.indexed, 128ll);\n    CHECK_EQ(got.added, 8ll);\n    /* a follower with the same head resumes at the snapshot, before the publisher ends */\n    auto longer = prompt;\n    longer.push_back(1);\n    const CacheHit h = f.pc.lookup(longer, {});\n    CHECK_EQ(h.n_attn_tokens, 128);\n    CHECK_EQ(h.n_linear_tokens, 128);\n    CHECK_EQ(h.checkpoint_slot, slot);\n    /* the next snapshot at 192 extends it from where it ended, only once committed */\n    PrefixCache::Appended more;\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,\n                                got.tail_gen, &more), RAD_E_NOTFOUND);\n    ckpt_at(f, 1, hs, 192);\n    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,\n                                got.tail_gen, &more));\n    CHECK_EQ(more.indexed, 192ll);\n    CHECK_EQ(more.added, 4ll);\n    CHECK_EQ(f.pc.stats().early_published, 12ll);\n    /* A mid-step reset leaves the handed checkpoint pinned, but it cannot be published again. */\n    f.pc.clear();\n    CHECK(f.kv.checkpoint_held(slot));\n    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),\n             RAD_E_NOTFOUND);\n    CHECK_EQ(f.pc.size(), 0ll);\n    f.pc.begin_step();\n    CHECK(!f.kv.checkpoint_held(slot));\n    f.kv.free_sequence(1);\n}\n",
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
