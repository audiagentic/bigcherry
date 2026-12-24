"""RSC17 step 3: start-up reports the most the KV cache holds, per rank and for one session."""
from __future__ import annotations
import re
from bigcherry.patcher import Edit, FilePatch

_REPORT_ANCHOR = r"""^                              : "nothing is lent: it is all the cache's"\);$"""

_REPORT = """
        /* BC_RSC17_KV_CAPACITY: the most the cache can really hold, per rank, in tokens: what the
         * ranks carved, with lent blocks. The pool is shared by all sequences, so one sequence
         * alone can reach it. */
        for (const auto& rank : ranks_) {
            auto& m = rank->bc_memory;
            m.experts_owned = m.experts_resident = m.host_weight_bytes = m.spill_bytes = 0;
            m.shadow_slots = rank->mover.bc_shadow_slots();
            m.host_experts = 0;
            for (const auto& u : rank->plan.units) {
                if (u.expert < 0 || u.bytes <= 0 || u.tier == Tier::Mapped) continue;
                ++m.experts_owned;
                if (u.tier == Tier::VRAM) ++m.experts_resident;
                if (u.tier == Tier::HostPinned || u.tier == Tier::HostPageable) {
                    m.host_weight_bytes += u.bytes;
                    if (!u.host_forced) {
                        ++m.host_experts;
                        m.spill_bytes += u.bytes;
                    }
                }
            }
        }
        if (bytes > 0 && tokens > 0) {
            for (size_t i = 0; i < ranks_.size(); ++i) {
                const KVManager& rk = ranks_[i]->kv;
                int64_t rank_bytes = 0, rank_tokens = 0;
                for (const KVGroupPlan& p : rk.plans()) {
                    rank_bytes += rk.pool_bytes_carved(p.index);
                    if (!p.paged() || (p.kind == RAD_KV_WINDOW && !p.runtime_win) ||
                        p.block_size <= 0)
                        continue;
                    const int64_t t = p.n_blocks * p.block_size;
                    if (rank_tokens == 0 || t < rank_tokens) rank_tokens = t;
                }
                RAD_INFO("kv capacity: rank %zu (card %d): %lld tokens in %s of KV cache", i,
                         ranks_[i]->device, (long long)rank_tokens, humanb(rank_bytes).c_str());
            }
            if (tokens < mlen)
                RAD_WARN("kv capacity: one session can hold up to %lld tokens (prompt plus reply), "
                         "below --max-model-len %lld: a longer prompt is refused and a longer "
                         "reply fails with kv_exhausted",
                         (long long)tokens, (long long)mlen);
            else
                RAD_INFO("kv capacity: %lld tokens in all, %.2f sessions of --max-model-len %lld; "
                         "one session is limited to --max-model-len",
                         (long long)tokens, (double)tokens / (double)mlen, (long long)mlen);
        }"""


def _insert(path, name, anchor, text):
    return FilePatch(path="core/" + path, language="none",
                     description="RSC55: " + name, edits=(
        Edit(id=name, anchor=anchor, mode="insert_after", text="\n" + text,
             guard=re.escape(text.splitlines()[0].strip()), expect_matches=1, max_span_lines=1,
             rationale="Report the post-load plan without consulting live mover state"),
    ))


PATCHES = (
    _insert("place/mover.h", "shadow-accessor", r"^    int64_t flex_capacity\(\) const;$", """
    int64_t bc_shadow_slots() const { return bc_shadow_slots_; }
private:
    int64_t bc_shadow_slots_ = 0;
public:""".strip("\n")),
    _insert("place/mover.cpp", "shadow-count", r"^    const int64_t n_records = std::max<int64_t>.*total_shadow.*;$",
            "    bc_shadow_slots_ = total_shadow;"),
    _insert("diag/diag.h", "rank-facts", r"^struct RunFacts \{$", """
        struct RankMemory {
            std::string card;
            int64_t experts_owned = 0, experts_resident = 0;
            int64_t host_weight_bytes = 0, spill_bytes = 0, host_pool_bytes = 0, kv_bytes = 0;
            int64_t claimable = -1, all_weights = -1, session_kv = -1, requested_kv = -1;
            int64_t host_experts = 0, shadow_slots = 0;
            bool spills() const { return host_experts > shadow_slots; }
            bool stated = false;
            bool fits(int64_t kv) const {
                return kv >= 0 && all_weights >= 0 && all_weights <= claimable && kv <= claimable - all_weights;
            }
        };
        std::vector<RankMemory> rank_memory;
        int64_t kv_cache_tokens = 0, max_model_len = 0, host_kv_mib = 0, checkpoint_slots = 0;
        bool avoidable_spill = false, stated_cache_spill = false, stated_tokens = false;
        int expert_cards = 0;
        void classify_spill() {
            expert_cards = 0;
            bool spill = false, session = true, requested = true;
            for (const auto& m : rank_memory) {
                stated_tokens = m.stated;
                expert_cards += m.experts_owned > 0;
                spill |= m.spills();
                session &= m.fits(m.session_kv);
                requested &= m.fits(m.requested_kv);
            }
            avoidable_spill = spill && requested;
            stated_cache_spill = spill && session && !requested;
        }""".strip("\n")),
    _insert("engine_priv.h", "rank-snapshot", r"^    Plan +plan;$",
            "    diag::RunFacts::RankMemory bc_memory;"),
    _insert("engine_diag.cpp", "rank-projection", r"^    r\.host_pool_mib += cfg_\.host_pool_mib;$", """
    r.max_model_len = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
    r.checkpoint_slots = std::max<int64_t>(0, cfg_.checkpoint_slots);
    if (!ranks_.empty() && ranks_[0]->tiers.host_on()) r.host_kv_mib = cfg_.prefix_cache_mib;
    for (const auto& rk : ranks_) {
        auto m = rk->bc_memory;
        m.card = dev_pci_address(rk->device);
        m.host_pool_bytes = rk->pools.host_pinned().bytes();
        int64_t tokens = 0;
        for (const auto& group : rk->kv.plans()) {
            m.kv_bytes += rk->kv.pool_bytes_carved(group.index);
            if (!group.paged() || (group.kind == RAD_KV_WINDOW && !group.runtime_win) ||
                group.block_size <= 0) continue;
            const int64_t t = group.n_blocks * group.block_size;
            if (tokens == 0 || t < tokens) tokens = t;
        }
        if (tokens > 0 && (!r.kv_cache_tokens || tokens < r.kv_cache_tokens)) r.kv_cache_tokens = tokens;
        r.rank_memory.push_back(m);
    }
    r.classify_spill();""".strip("\n")),
    _insert("diag/report.cpp", "rank-json", r'^    run\["host_weight_bytes"\] = r\.host_weight_bytes;$', """
    run["ranks"] = J::array();
    for (const auto& m : r.rank_memory)
        run["ranks"].push_back({{"card", m.card}, {"experts_owned", m.experts_owned},
            {"experts_resident", m.experts_resident}, {"host_weight_bytes", m.host_weight_bytes},
            {"spill_bytes", m.spill_bytes}, {"spills", m.spills()}, {"host_pool_bytes", m.host_pool_bytes}, {"kv_bytes", m.kv_bytes},
            {"claimable_bytes", m.claimable}, {"all_weights_bytes", m.all_weights},
            {"session_kv_bytes", m.session_kv}, {"requested_kv_bytes", m.requested_kv}});
    run["kv_cache_tokens"] = r.kv_cache_tokens;
    run["max_model_len"] = r.max_model_len;
    run["checkpoint_slots"] = r.checkpoint_slots;
    run["host_kv_mib"] = r.host_kv_mib;
    run["stated_tokens"] = r.stated_tokens;
    run["avoidable_spill"] = r.avoidable_spill;
    run["stated_cache_spill"] = r.stated_cache_spill;""".strip("\n")),
    FilePatch(path="core/diag/checks.cpp", language="none", description="Distinguish avoidable spill", edits=(
        Edit(id="spill-level", anchor=r'^        add\(out, Finding::Note, "experts-from-host",$',
             mode="replace", text='        add(out, r.avoidable_spill ? Finding::Warn : Finding::Note, "experts-from-host",',
             guard=r"r\.avoidable_spill \? Finding::Warn", expect_matches=1, max_span_lines=1,
             rationale="A larger stated pool or an unavoidable spill is informational"),
        Edit(id="spill-advice", anchor=r'^            "more VRAM for the experts: a shorter --max-model-len or fewer --max-num-seqs, "$',
             mode="insert_before", text="""            r.avoidable_spill
                ? (r.stated_tokens ? std::string(r.expert_cards > 1 ? "Check the split between cards."
                                                               : "Check the VRAM available for experts.")
                                   : fmt("Set kv-cache-tokens: %lld to reserve one session.",
                                         (long long)r.max_model_len))
                :
""", guard=r"Check the VRAM available for experts", expect_matches=1, max_span_lines=1,
             rationale="The one-session price is known to fit. Do not recommend lowering an already stated pool."),
    )),
    FilePatch(path="core/engine_bringup.cpp", language="none",
              description="report the KV capacity per rank and the largest session it holds", edits=(
        Edit(id="kv-capacity-report", anchor=_REPORT_ANCHOR, mode="insert_after", text=_REPORT,
             guard=re.escape("BC_RSC17_KV_CAPACITY"), expect_matches=1, max_span_lines=1,
             rationale="the end of the whole-pool capacity line, where tokens and the context limit are in scope"),
    )),
)
