"""RSC53/NCK27 experts first: a lending cache of unstated size takes what every expert leaves, on equal ranks by
the common split and on unequal ranks by sizing each rank alone."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, anchor, text, guard):
    return Edit(id="rsc53-experts-first-" + key, mode="replace", anchor=re.escape(anchor), text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=anchor.count("\n") + 1, rationale="one place seen whole")


TRIAL = "int vram_budget_trial(const Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out);\n"
RING = "        /* ---- uneven worlds: each rank's own prefill staging ring"
SPLIT = "        VramBudget vb;\n        RAD_TRY(vram_budget_resolve(cfg_, facts, &vb));\n"

HEADER = FilePatch(path="core/mem/vram_budget.h", language="none", description="the rule", edits=(
    edit("rule", TRIAL, TRIAL + r"""
/* BC_RSC53: experts first, one rule for equal and unequal ranks. all[i]: rank i's every expert with the
 * mover's spare slots; least[i]: the smallest cache that will do there (negative: it could not be sized). 2 MiB:
 * weights and cache round separately. `per_rank` says whether the step that sizes each rank alone may run.
 *
 * Experts and cache cost equal on all ranks: the joint trial of the common split decides, and the facts make that
 * split keep all experts (the cache takes the rest) or, when they do not fit, lend nothing (one session).
 *
 * Ranks that differ, where per_rank allows: each rank is judged by its own facts and its own card. Fit on all: the
 * facts stay, and the rule names the count every rank pages beside all its experts (tokens_in(rank, pool_mib), at
 * most `most`) with each rank's weights and cache pool. With a short card the common fallback is
 * provisional. Whole-expert worlds replace it with vram_partial_fit before resolving the budget.
 *
 * Ranks that differ without per_rank: equal experts take the joint trial, unequal experts are left alone. */
struct VramExpertsFirst {
    bool    fit = false;
    bool    per_rank = false;            /* tokens and the pools below are for the per-rank step */
    int64_t tokens = 0;
    std::vector<int64_t> weights_mib, pool_mib;
    std::string proposal, detail;
    int64_t short_rank = -1, limiting_rank = -1;
    bool partial = false;
};
/* NCK23. Counts are ownership across all routed layers, not individual slots.
 * Moving one pair changes both parity tables. Never strand an owner below top-k. */
inline std::string vram_move_pairs(std::vector<int64_t> owned, const std::vector<int64_t>& fit,
                                   int64_t top_k) {
    const int64_t floor = std::max<int64_t>(2, top_k + top_k % 2);
    if (owned.size() != fit.size()) return {};
    bool changed = false;
    for (size_t i = 0; i < owned.size(); ++i)
        if (owned[i] < floor || owned[i] % 2 || fit[i] < 0 || fit[i] % 2) return {};
    for (size_t i = 0; i < owned.size(); ++i) {
        while (owned[i] > std::max(fit[i], floor)) {
            size_t to = 0;
            for (size_t j = 1; j < owned.size(); ++j)
                if (fit[j] - owned[j] > fit[to] - owned[to]) to = j;
            if (fit[to] - owned[to] < 2) break;
            owned[to] += 2;
            owned[i] -= 2;
            changed = true;
        }
    }
    std::string out;
    if (changed)
        for (const auto n : owned) out += (out.empty() ? "" : ",") + std::to_string(n);
    return out;
}

/* Only after the existing trial falls short. Budget in whole MiB as the two pools do.
 * A rank unable to give away a pair still keeps every individual slot that fits. */
template <class TokensIn>
inline VramExpertsFirst vram_partial_fit(const Config& cfg, const std::vector<int64_t>& all,
                                         const std::vector<int64_t>& minimum, int64_t most,
                                         TokensIn tokens_in, std::vector<VramFacts>* facts) {
    constexpr int64_t MiB = int64_t{1} << 20;
    VramExpertsFirst r;
    r.tokens = most;
    std::vector<int64_t> owned, fit;
    int64_t top_k = 2;
    for (size_t i = 0; i < facts->size(); ++i) {
        VramFacts f = (*facts)[i];
        Config c = cfg;
        if (i < c.devices.size()) c.devices = {cfg.devices[i]};
        VramBudget b;
        f.kv_one = minimum[i];
        f.expert_floor = 0;  // size physical room independently of this round's host pool
        if (minimum[i] < 0 || vram_budget_trial(c, {f}, &b) != RAD_OK ||
            b.claimable / MiB < (f.statics + f.expert_spare + MiB - 1) / MiB + minimum[i] / MiB) {
            r.short_rank = i;
            r.detail = "claimable MiB " + std::to_string(b.claimable / MiB) +
                       ", static + spares MiB " + std::to_string((f.statics + f.expert_spare + MiB - 1) / MiB) +
                       ", minimum cache MiB " + std::to_string(minimum[i] / MiB);
            return r;
        }
        const int64_t room = (b.claimable / MiB - minimum[i] / MiB) * MiB - f.statics;
        const int64_t unit = (all[i] - f.expert_spare + f.expert_count - 1) / f.expert_count;
        top_k = std::max(top_k, f.expert_least);
        owned.push_back(f.expert_count);
        fit.push_back(vram_budget_suggested_experts(room - f.expert_spare, unit, f.expert_least));
        if (room < all[i])
            r.detail += " rank " + std::to_string(i) + " short " +
                        std::to_string((all[i] - room + MiB - 1) / MiB) + " MiB";
        const int64_t weights = (f.statics + std::min(room, all[i]) + MiB - 1) / MiB;
        r.weights_mib.push_back(weights);
        r.pool_mib.push_back(b.claimable / MiB - weights);
        const int64_t paged = tokens_in(i, r.pool_mib.back());
        if (paged < r.tokens) {
            r.tokens = paged;
            r.limiting_rank = i;
        }
    }
    r.per_rank = true;
    r.fit = r.detail.empty();
    r.partial = !r.fit;
    if (cfg.expert_split_fit == "spill" && cfg.effective_expert_split.empty())
        r.proposal = vram_move_pairs(owned, fit, top_k);
    for (size_t i = 0; i < facts->size(); ++i) {
        (*facts)[i].kv_one = minimum[i];
        (*facts)[i].lends = true;
    }
    return r;
}

template <class TokensIn>
inline VramExpertsFirst vram_experts_first(const Config& cfg, const std::vector<int64_t>& all,
                                           const std::vector<int64_t>& least, int64_t most, bool per_rank,
                                           TokensIn tokens_in, std::vector<VramFacts>* facts) {
    constexpr int64_t MiB = int64_t{1} << 20;
    VramExpertsFirst r;
    const size_t n = facts->size();
    if (!n || all.size() != n || least.size() != n) return r;
    bool same_experts = true, same_cache = true;
    int64_t all_max = 0, least_max = 0;
    for (size_t i = 0; i < n; ++i) {
        same_experts = same_experts && all[i] == all[0];
        same_cache = same_cache && (*facts)[i].kv_ceiling == (*facts)[0].kv_ceiling &&
                     (*facts)[i].kv_fixed == (*facts)[0].kv_fixed;
        all_max = std::max(all_max, all[i]);
        least_max = least[i] < 0 || least_max < 0 ? -1 : std::max(least_max, least[i]);
    }
    const auto holds = [](const VramBudget& b, int64_t a, int64_t l) {
        return l >= 0 && a <= b.elastic && l <= b.elastic - a - 2 * (int64_t{1} << 20);
    };
    if ((same_experts && same_cache) || !per_rank) {
        if (!same_experts) return r;
        VramBudget trial;
        if (vram_budget_trial(cfg, *facts, &trial) != RAD_OK) return r;
        r.fit = holds(trial, all_max, least_max);
        for (VramFacts& f : *facts) {
            if (r.fit) {
                f.expert_floor = all_max;
                f.kv_one = least_max;
            } else {
                f.lends = false;
            }
        }
        return r;
    }
    int64_t tokens = most;
    std::vector<int64_t> weights(n), pools(n);
    bool fit = true;
    for (size_t i = 0; i < n; ++i) {
        const VramFacts& f = (*facts)[i];
        Config c = cfg;
        if (i < c.devices.size()) c.devices = { cfg.devices[i] }; /* that card's own named headroom */
        VramBudget b;
        if (vram_budget_trial(c, { f }, &b) != RAD_OK) return r;
        if (!holds(b, all[i], least[i])) {
            fit = false;
            continue;
        }
        weights[i] = (b.statics + all[i] + MiB - 1) / MiB;
        pools[i] = b.claimable / MiB - weights[i];
        tokens = std::min<int64_t>(tokens, tokens_in(i, pools[i]));
    }
    if (!fit) {
        for (VramFacts& f : *facts) f.lends = false;
        return r;
    }
    r.fit = r.per_rank = true;
    r.tokens = tokens;
    r.weights_mib = std::move(weights);
    r.pool_mib = std::move(pools);
    return r;
}
""", "BC_RSC53: experts first"),
))

ENGINE = FilePatch(path="core/engine_bringup.cpp", language="none", description="where bc-serve starts it", edits=(
    edit("rank-order", "    pair_ranks_with_links(&devs);\n",
         "    pair_ranks_with_links(&devs);\n"
         "    // NCK23: pair on the requested ownership even on replay. Validate the new counts before declare().\n"
         "    cfg_.requested_expert_split = cfg_.expert_split;\n"
         "    if (!cfg_.effective_expert_split.empty()) cfg_.expert_split = cfg_.effective_expert_split;\n",
         "cfg_.expert_split = cfg_.effective_expert_split;"),
    edit("plan", SPLIT, r"""        /* BC_RSC53: a lending cache whose size nobody stated, in a start bc-serve makes (it refits the pools
         * afterwards). The least cache is one batch a session, or a stated max-model-len. */
        VramExpertsFirst bc_first;   /* unequal ranks: the pools the per-rank step below writes */
        const char* excluded = cfg_.kv_cache_tokens > 0 ? "kv-cache-tokens stated" :
            cfg_.kv_cache_priority == "kv-first" ? "kv-first" :
            broker_ || cfg_.vram_claim > 0 || cfg_.gpu_memory_mib > 0 ? "fleet claim or memory limit" :
            cfg_.vram_weights_mib > 0 || cfg_.vram_kv_mib > 0 ? "stated pools" :
            cfg_.expert_helpers ? "helper cards" : cfg_.copyless_residents ? "copyless residents" :
            cfg_.weights_disk_tier ? "disk tier" : cfg_.kv_streams ? "KV streams" :
            cfg_.placement != "expert_tiered" ? "placement" : facts.empty() ? "no ranks" : nullptr;
        int64_t total_owned = 0;
        std::string declared;
        if (!excluded && (wfs.size() != facts.size() || bc_kv_probes.size() != facts.size()))
            excluded = "rank measurements unavailable";
        for (size_t i = 0; !excluded && i < facts.size(); ++i) {
            const auto& f = facts[i];
            const int64_t n = wfs[i].owned_per_layer;
            total_owned += n;
            declared += (i ? "," : "") + std::to_string(n);
            if (f.unified) excluded = "unified memory";
            else if (!f.experts) excluded = "no routed experts";
            else if (!f.lends) excluded = "no cache lending";
            else if (n <= 0 || n % 2 || (f.expert_count && n != f.expert_count))
                excluded = "rank ownership unavailable";
        }
        if (!excluded && total_owned != meta_.n_expert) excluded = "experts not partitioned by rank";
        if (!cfg_.effective_expert_split.empty() && (excluded || declared != cfg_.effective_expert_split)) {
            RAD_ERR("expert split refused: measured %s but declared %s (%s)", cfg_.effective_expert_split.c_str(),
                    declared.c_str(), excluded ? excluded : "ownership mismatch");
            return RAD_E_INVAL;
        }
        if (!excluded && cfg_.requested_expert_split.empty() && cfg_.effective_expert_split.empty())
            cfg_.requested_expert_split = declared;
        if ((bc_plan::mode() != bc_plan::Mode::none || !excluded) && !broker_ && cfg_.kv_cache_tokens <= 0 &&
            cfg_.placement == "expert_tiered" && !facts.empty() && bc_kv_probes.size() == facts.size() &&
            wfs.size() == facts.size()) {
            const int64_t MiB = int64_t{1} << 20;
            const int64_t stated = cfg_.ctx_derived ? 0 : (int64_t)cfg_.max_ctx;
            const int64_t tokens = std::min<int64_t>(
                std::max<int64_t>((int64_t)cfg_.max_seqs * cfg_.max_tok, stated), (int64_t)cfg_.max_seqs * ctx);
            std::vector<int64_t> all, least;
            bool applies = tokens > 0;
            for (size_t i = 0; i < facts.size(); ++i) {
                applies = applies && facts[i].lends && wfs[i].experts > 0;
                all.push_back(cfg_.draft_expert_placement == "host" ? expert_vram_floor_draft_hosted(wfs[i], 0)
                                                                    : expert_vram_floor(wfs[i], 0));
                const int64_t mib = bc_kv_probes[i]->pool_mib_for_tokens(tokens, facts[i].capacity / MiB);
                least.push_back(mib < 0 ? -1 : std::max(mib * MiB, (facts[i].kv_fixed + MiB - 1) / MiB * MiB));
            }
            /* Where each rank may be sized alone: separate cards this engine splits itself. */
            const bool per_rank = cfg_.vram_claim <= 0 && cfg_.gpu_memory_mib <= 0 && !cfg_.copyless_residents &&
                                  !cfg_.weights_disk_tier && !cfg_.kv_streams;
            if (applies) {
                bc_first = vram_experts_first(
                    cfg_, all, least, (int64_t)cfg_.max_seqs * ctx, per_rank,
                    [&](size_t i, int64_t pool_mib) { return bc_kv_probes[i]->paged_tokens(pool_mib * MiB); },
                    &facts);
                if (!excluded && !bc_first.fit) {
                    const int64_t need = std::max<int64_t>(cfg_.max_tok, stated);
                    std::vector<int64_t> minimum;
                    for (size_t i = 0; i < facts.size(); ++i) {
                        const auto& f = facts[i];
                        const int64_t mib = bc_kv_probes[i]->pool_mib_for_tokens(need, f.capacity / MiB);
                        minimum.push_back(mib < 0 ? -1 : std::max(mib, (f.kv_fixed + MiB - 1) / MiB) * MiB);
                    }
                    for (size_t i = 0; i < facts.size(); ++i) facts[i].expert_count = wfs[i].owned_per_layer;
                    const auto trial = [&](const std::vector<int64_t>& floor) {
                        return vram_partial_fit(cfg_, all, floor, (int64_t)cfg_.max_seqs * ctx,
                            [&](size_t i, int64_t mib) { return bc_kv_probes[i]->paged_tokens(mib * MiB); }, &facts);
                    };
                    // Reserve a chunk per session first. Only an unstated length may fall to one chunk.
                    bc_first = trial(least);
                    if (!stated && (bc_first.short_rank >= 0 || bc_first.tokens < tokens)) {
                        bc_first = trial(minimum);
                        bc_first.detail += " WARNING only one prompt chunk reserved";
                    }
                    if (bc_first.short_rank >= 0 || bc_first.tokens < need) {
                        RAD_ERR("expert split refused: rank %lld needs %lld tokens (%s)",
                                (long long)(bc_first.short_rank >= 0 ? bc_first.short_rank : bc_first.limiting_rank),
                                (long long)need, bc_first.detail.c_str());
                        return RAD_E_NOMEM;
                    }
                    if (!bc_first.proposal.empty()) {
                        const auto why = rad_expert_split_kernel_refusal(meta_.n_expert, cfg_.tp, meta_.n_expert_used,
                            2, bc_first.proposal.c_str(), kRadExpertLimitsGroupedGemm);
                        if (why.empty()) bc_plan_memory_propose(bc_first.proposal, bc_first.detail);
                        else bc_first.detail += " move refused: " + why;
                    }
                }
                if (!bc_first.per_rank || !bc_first.fit) {
                    kv_floor = 0;
                    for (const VramFacts& f : facts) kv_floor = std::max(kv_floor, f.kv_one);
                }
            }
        }
""" + SPLIT + "        if (bc_first.per_rank) { vb.stage = 0; vb.stage_per_rank = bc_first.partial; }  /* NCK23: stage only actual spills */\n",
         "BC_RSC53: a lending cache whose size nobody stated"),
    edit("a2-note", '        VramExpertsFirst bc_first;   /* unequal ranks: the pools the per-rank step below writes */\n',
             '        VramExpertsFirst bc_first;   /* unequal ranks: the pools the per-rank step below writes */\n'
             '        {\n'
             '            const bool routed = std::any_of(wfs.begin(), wfs.end(), [](const auto& w) { return w.experts > 0; });\n'
             '            if (cfg_.kv_cache_tokens > 0 || !routed)\n'
             '                RAD_INFO("kv-cache-priority %s: no effect, %s", cfg_.kv_cache_priority.c_str(),\n'
             '                         cfg_.kv_cache_tokens > 0 ? "kv-cache-tokens is stated" : "the model has no routed experts");\n'
             '            else if (cfg_.kv_cache_priority == "kv-first")\n'
             '                RAD_INFO("kv-cache-priority kv-first: the cache takes what the experts\' floor leaves");\n'
             '        }\n',
         'kv-cache-priority %s: no effect'),
    edit("a2-applies", '            bool applies = tokens > 0;\n',
             '            bool applies = tokens > 0 && cfg_.kv_cache_priority != "kv-first";\n',
         'cfg_.kv_cache_priority != "kv-first"'),
    edit("decision", "            /* The pools are final here: the rank receipt says what they cache (NCK27). */",
         r"""            if (bc_plan::mode() != bc_plan::Mode::measure) {
                const bool short_ctx = !excluded && cfg_.ctx_derived && pool < cfg_.ctx_wanted;
                const auto& requested = cfg_.requested_expert_split;
                RAD_INFO("expert split %s -> %s (%s): %s%s%s, cache %lld tokens, session %lld",
                         requested.empty() ? "automatic" : requested.c_str(),
                         excluded ? cfg_.expert_split.c_str() : declared.c_str(), cfg_.expert_split_fit.c_str(),
                         excluded ? excluded : bc_first.partial ? "spilled" :
                         cfg_.effective_expert_split.empty() ? "fits as stated" : "moved",
                         (cfg_.expert_split_reason + bc_first.detail).c_str(), short_ctx ? " WARNING short context" : "",
                         (long long)pool, (long long)(cfg_.ctx_derived ? cfg_.ctx_wanted : ctx));
            }
            /* The pools are final here: the rank receipt says what they cache (NCK27). */""",
         "expert split %s -> %s"),
    edit("per-rank", RING, r"""        /* BC_RSC53: the per-rank step. The rule's own pools and count, whatever the re-splits above chose. */
        if (bc_first.per_rank) {
            for (size_t i = 0; i < ranks_.size(); ++i) {
                const int64_t kv = bc_kv_probes[i]->pool_mib_for_tokens(bc_first.tokens, bc_first.pool_mib[i]);
                if (kv < 0) {
                    RAD_ERR("experts first: rank %d does not page %lld tokens in %lld MiB beside all its experts",
                            ranks_[i]->index, (long long)bc_first.tokens, (long long)bc_first.pool_mib[i]);
                    return RAD_E_NOMEM;
                }
                rank_cfg_[i].vram_weights_mib = bc_first.weights_mib[i];
                rank_cfg_[i].vram_kv_mib      = std::max<int64_t>(kv, 1);   /* 0 would read as unset */
                RAD_INFO("experts first: rank %d: weights %lld MiB (%s experts, %s), KV %lld MiB, %lld tokens",
                         ranks_[i]->index, (long long)bc_first.weights_mib[i], bc_first.partial ? "tiered" : "all", humanb(wfs[i].experts).c_str(),
                         (long long)kv, (long long)bc_first.tokens);
            }
            kv_planned_tokens_ = bc_first.tokens;
        }
""" + RING, "BC_RSC53: the per-rank step"),
))

TESTS = FilePatch(path="tests/mem_test.cpp", language="none", description="the rule's table", edits=(
    edit("tests", "TEST(the_prefill_stage_is_two_layers_of_what_the_card_leaves_off) {\n",
         r"""/* BC_RSC53: experts first. hand_facts: 11,000 MiB for experts and cache, 8,000 MiB of cache at most. */
static VramFacts few_experts(bool lends) {
    VramFacts f = hand_facts(lends);
    f.experts = 6000ll << 20;
    return f;
}
/* One rank's rule on hand facts, as the common split's tests read it. */
static VramExpertsFirst first_of(const Config& c, int64_t all, int64_t least, std::vector<VramFacts>* facts) {
    return vram_experts_first(c, std::vector<int64_t>(facts->size(), all), std::vector<int64_t>(facts->size(), least),
                              int64_t{1} << 40, true,
                              [](size_t, int64_t) { return int64_t{0}; }, facts);
}
TEST(experts_first_loads_every_expert_and_the_cache_takes_the_rest) {
    constexpr int64_t MiB = 1 << 20;
    Config c = derive_config();
    VramBudget b;
    std::vector<VramFacts> today{ few_experts(true) };
    CHECK_OK(vram_budget_trial(c, today, &b));
    CHECK(b.experts < 6000 * MiB);
    for (size_t ranks : { size_t{1}, size_t{3} }) {
        std::vector<VramFacts> facts(ranks, few_experts(true));
        const VramExpertsFirst r = first_of(c, 6032 * MiB, 200 * MiB, &facts);
        CHECK(r.fit);
        CHECK(!r.per_rank);
        CHECK(facts[0].lends);
        CHECK_OK(vram_budget_trial(c, facts, &b));
        CHECK_EQ(b.experts, 6032 * MiB);   /* the mover's spare slots with them */
        CHECK_EQ(b.kv, 4968 * MiB);
        CHECK_EQ(b.stage, 0 * MiB);
    }
}
TEST(experts_first_without_room_for_them_keeps_one_session) {
    constexpr int64_t MiB = 1 << 20;
    Config c = derive_config();
    VramBudget b;
    std::vector<VramFacts> facts{ hand_facts(true) };
    CHECK(!first_of(c, 20032 * MiB, 200 * MiB, &facts).fit);
    CHECK(!facts[0].lends);
    CHECK_EQ(facts[0].kv_one, 1000 * MiB);
    CHECK_EQ(facts[0].expert_floor, 5000 * MiB);
    CHECK_OK(vram_budget_trial(c, facts, &b));
    CHECK_EQ(b.kv, 1000 * MiB);
    CHECK_EQ(b.experts, 9500 * MiB);
}
TEST(experts_first_asks_for_every_expert_and_the_least_cache_with_two_mib_over) {
    constexpr int64_t MiB = 1 << 20;
    const Config c = derive_config();
    const auto fits = [&](int64_t all, int64_t least) {
        std::vector<VramFacts> facts{ few_experts(true) };
        first_of(c, all, least, &facts);
        return facts[0].lends;
    };
    CHECK(fits(6032 * MiB, 4966 * MiB));
    CHECK(!fits(6032 * MiB, 4966 * MiB + 1));
    CHECK(!fits(6032 * MiB, -1));          /* a cache that could not be sized does not fit */
    CHECK(!fits(11001 * MiB, 0));
}
/* The shape of a three-card layout with unequal experts on 2130.4.0: an expert is 29 layers of 3,342,336 bytes, the third rank (the
 * R9700) has 30,778 MiB for weights and cache with 1,376 MiB of statics and spare, and a token costs 10,404 bytes.
 * The fixed bytes are fitted so the three measured counts come out: this tests the arithmetic, not the recording.
 * The proof is the card start. */
static std::vector<VramFacts> nemo_ranks(const Config& c) {
    constexpr int64_t MiB = 1 << 20;
    std::vector<VramFacts> facts(3, hand_facts(true));
    for (size_t i = 0; i < 3; ++i) {
        facts[i].statics = (i < 2 ? 1729 : 1376) * MiB;
        facts[i].kv_ceiling = (i < 2 ? 181 : 10477) * MiB;
        VramBudget b;
        CHECK_OK(vram_budget_trial(c, { facts[i] }, &b));
        const int64_t add = (i < 2 ? 22720 : 30778) * MiB - b.claimable / MiB * MiB;
        facts[i].capacity += add;
        facts[i].free += add;
    }
    return facts;
}
static int64_t nemo_tokens(size_t i, int64_t mib) {
    return i < 2 ? int64_t{1} << 40 : (mib * (int64_t{1} << 20) - 75770000) / 10404;
}
TEST(expert_pairs_keep_top_k_and_use_the_largest_spare_then_rank_order) {
    CHECK(vram_move_pairs({14,10}, {8,20}, 9) == "10,14");
    CHECK(vram_move_pairs({214,214,84}, {208,208,160}, 10) == "208,208,96");
    CHECK(vram_move_pairs({24,16,16,16}, {14,18,20,20}, 8) == "14,18,20,20");
    CHECK(vram_move_pairs({18,16,16}, {14,20,20}, 8) == "14,18,18");
    CHECK(vram_move_pairs({18,16,16}, {16,20,20}, 8) == "16,18,16");
    CHECK(vram_move_pairs({16,16}, {0,0}, 8).empty());
    CHECK(vram_move_pairs({18,16}, {12,18}, 8) == "16,18");
}
TEST(expert_overflow_keeps_the_largest_pool_and_only_spills_the_short_rank) {
    constexpr int64_t MiB = 1 << 20;
    for (const char* mode : {"fixed", "spill"}) {
        Config c = derive_config();
        c.expert_split_fit = mode;
        std::vector<VramFacts> facts(2, hand_facts(true));
        facts[0].expert_count = 60;
        facts[1].expert_count = 20;
        for (auto& f : facts) {
            f.experts = f.expert_count * 200 * MiB;
            f.expert_least = 10;
            f.expert_spare = 32 * MiB;
        }
        auto trial = [&](int64_t minimum) {
            return vram_partial_fit(c, {12032 * MiB, 4032 * MiB}, {minimum, 200 * MiB}, 100000,
                                    [](size_t, int64_t pool) { return pool * 16; }, &facts);
        };
        const auto r = trial(200 * MiB);
        CHECK(r.per_rank && r.partial && !r.fit);
        CHECK_EQ(r.pool_mib[0], 200);
        CHECK_EQ(r.weights_mib[0], 4096 + 10800);
        CHECK_EQ(r.weights_mib[1], 4096 + 4032);
        CHECK_EQ(r.tokens, 3200);
        CHECK(r.proposal == (c.expert_split_fit == "spill" ? "52,28" : ""));
        CHECK_EQ(trial(11000 * MiB).short_rank, 0);
        CHECK_EQ(trial(-1).short_rank, 0);
    }
}
TEST(experts_first_on_unequal_ranks_counts_from_the_rank_that_binds) {
    constexpr int64_t MiB = 1 << 20, expert = 29 * 3342336ll;
    Config c = derive_config();
    const std::vector<int64_t> least{ MiB, MiB, 200 * MiB };
    const struct { int64_t a, b, c, tokens; } splits[] = {
        { 164, 164, 184, 1241756 }, { 188, 188, 136, 1688943 }, { 214, 214, 84, 2173420 } };
    for (const auto& split : splits) {
        const std::vector<int64_t> all{ split.a * expert, split.b * expert, split.c * expert };
        for (int64_t host_pool : { int64_t{8192}, int64_t{18336}, int64_t{0} }) {
            c.host_pool_mib = host_pool;
            std::vector<VramFacts> facts = nemo_ranks(c);
            for (VramFacts& f : facts) f.expert_floor = host_pool ? 1000 * MiB : 6032 * MiB;
            const std::vector<VramFacts> before = facts;
            const VramExpertsFirst r = vram_experts_first(c, all, least, int64_t{8} << 20, true, nemo_tokens, &facts);
            CHECK(r.fit);
            CHECK(r.per_rank);
            CHECK_EQ(r.tokens, split.tokens);
            for (size_t i = 0; i < 3; ++i) {
                CHECK_EQ(r.weights_mib[i], (facts[i].statics + all[i] + MiB - 1) / MiB);
                CHECK_EQ(r.weights_mib[i] + r.pool_mib[i], i < 2 ? 22720 : 30778);
                CHECK(facts[i].lends);      /* the common split's facts are not touched */
                CHECK_EQ(facts[i].expert_floor, before[i].expert_floor);
                CHECK_EQ(facts[i].kv_one, before[i].kv_one);
            }
        }
        std::vector<VramFacts> facts = nemo_ranks(c);
        CHECK_EQ(vram_experts_first(c, all, least, 1000, true, nemo_tokens, &facts).tokens, 1000);
    }
}
TEST(experts_first_on_unequal_ranks_does_not_follow_a_staging_ring_of_the_common_split) {
    constexpr int64_t MiB = 1 << 20, expert = 29 * 3342336ll;
    Config c = derive_config();
    const std::vector<int64_t> all{ 164 * expert, 164 * expert, 184 * expert }, least{ MiB, MiB, 200 * MiB };
    std::vector<VramFacts> facts = nemo_ranks(c);
    for (VramFacts& f : facts) {
        f.experts = 184 * expert;
        f.expert_layer_max = 512 * MiB;
        f.expert_floor = 1000 * MiB;
    }
    c.host_pool_mib = 0;
    VramBudget common;
    CHECK_OK(vram_budget_trial(c, facts, &common));
    CHECK(common.stage > 0 || common.stage_per_rank);
    CHECK_EQ(vram_experts_first(c, all, least, int64_t{8} << 20, true, nemo_tokens, &facts).tokens, 1241756);
}
TEST(experts_first_one_rank_too_small_lends_nothing_anywhere) {
    constexpr int64_t MiB = 1 << 20;
    const Config c = derive_config();
    std::vector<VramFacts> facts = nemo_ranks(c);
    const VramExpertsFirst r = vram_experts_first(c, { 5000 * MiB, 5000 * MiB, 40000 * MiB }, { MiB, MiB, MiB },
                                                  int64_t{8} << 20, true, nemo_tokens, &facts);
    CHECK(!r.fit);
    CHECK(!r.per_rank);
    for (const VramFacts& f : facts) CHECK(!f.lends);
}
/* Equal experts and cache cost, one rank with larger statics on a larger card: each fits alone, the common split
 * (largest statics on the smallest card) does not. The joint trial decides, as before. */
TEST(experts_first_on_equal_ranks_takes_the_joint_trial) {
    constexpr int64_t MiB = 1 << 20;
    const Config c = derive_config();
    std::vector<VramFacts> facts{ few_experts(true), few_experts(true) };
    facts[0].statics += 1000 * MiB;
    facts[0].capacity += 1000 * MiB;
    facts[0].free += 1000 * MiB;
    const std::vector<int64_t> all(2, 6032 * MiB), least(2, 4000 * MiB);
    for (size_t i = 0; i < 2; ++i) {
        std::vector<VramFacts> one{ facts[i] };
        CHECK(first_of(c, all[i], least[i], &one).fit);
    }
    const VramExpertsFirst r = vram_experts_first(c, all, least, int64_t{1} << 40, true, nemo_tokens, &facts);
    CHECK(!r.fit);
    CHECK(!r.per_rank);
    CHECK(!facts[0].lends && !facts[1].lends);
}
TEST(experts_first_without_the_per_rank_step) {
    constexpr int64_t MiB = 1 << 20;
    const Config c = derive_config();
    /* Equal experts, unequal cache cost: the common form. */
    std::vector<VramFacts> facts{ few_experts(true), few_experts(true) };
    facts[0].kv_ceiling = 181 * MiB;
    VramExpertsFirst r = vram_experts_first(c, { 6032 * MiB, 6032 * MiB }, { 200 * MiB, 200 * MiB },
                                            int64_t{1} << 40, false, nemo_tokens, &facts);
    CHECK(r.fit && !r.per_rank);
    CHECK_EQ(facts[0].expert_floor, 6032 * MiB);
    /* Unequal experts: left alone. */
    facts = { few_experts(true), few_experts(true) };
    const int64_t floor = facts[0].expert_floor;
    r = vram_experts_first(c, { 5000 * MiB, 6032 * MiB }, { MiB, MiB }, int64_t{1} << 40, false, nemo_tokens, &facts);
    CHECK(!r.fit && !r.per_rank);
    CHECK(facts[0].lends && facts[0].expert_floor == floor);
}
TEST(the_prefill_stage_is_two_layers_of_what_the_card_leaves_off) {
""", "BC_RSC53: experts first. hand_facts"),
))

CONFIG = FilePatch(path="core/rad_core.h", language="none", description="NCK27: the setting's field", edits=(
    edit("a2-field", '    std::string per_card_budget = "off";\n',
             '    std::string per_card_budget = "off";\n'
             '    bool expert_helpers = false;\n'
             '    std::string expert_split_fit = "spill", effective_expert_split, requested_expert_split, expert_split_reason; /* NCK23: authored mode and measured override */\n'
             '    std::string kv_cache_priority = "experts-first"; /* NCK27: who gets the card when no cache size is stated */\n',
         'std::string kv_cache_priority = "experts-first";'),
))
OPTION = FilePatch(path="core/config.cpp", language="none", description="NCK27: --kv-cache-priority", edits=(
    edit("a2-option", '        opt_str_enum("--per-card-budget", "MODE",\n',
             '        opt_str_enum("--expert-split-fit", "MODE", "whole expert ownership: spill pairs to a card with room or keep fixed",\n'
             '                &Config::expert_split_fit, { "spill", "fixed" }, "spill or fixed"),\n'
             '        opt_str_enum("--kv-cache-priority", "MODE",\n'
             '                "routed models with no --kv-cache-tokens: `experts-first` (default) keeps every expert on its\\n"\n'
             '                "                                    card if possible; --expert-split-fit controls overflow. With\\n"\n'
             '                "                                    `kv-first` the cache takes what the experts\' floor leaves",\n'
             '                &Config::kv_cache_priority, { "experts-first", "kv-first" }, "experts-first or kv-first"),\n'
             '        opt_str_enum("--per-card-budget", "MODE",\n',
         'opt_str_enum("--kv-cache-priority"'),
))
PARSE = FilePatch(path="tests/config_test.cpp", language="none", description="NCK27: the setting is parsed", edits=(
    edit("a2-legal", '        { "--per-card-budget", { "on" } },\n',
             '        { "--per-card-budget", { "on" } },\n'
             '        { "--expert-split-fit", { "fixed" } },\n'
             '        { "--kv-cache-priority", { "kv-first" } },\n',
         '{ "--kv-cache-priority", { "kv-first" } },'),
    edit("a2-test", '/* A whole-number option refuses what is not one',
             'TEST(kv_cache_priority_is_experts_first_unless_kv_first_is_asked_for) {\n'
             '    for (const auto& [value, want] : { std::pair<const char*, int>{ nullptr, RAD_OK }, { "kv-first", RAD_OK },\n'
             '                                       { "experts-first", RAD_OK }, { "cache", RAD_E_INVAL } }) {\n'
             '        std::vector<std::string> args{ "--model", "/m/x" };\n'
             '        if (value) args.insert(args.end(), { "--kv-cache-priority", value });\n'
             '        Config c;\n'
             '        Argv a(args);\n'
             '        int st = RAD_OK;\n'
             '        stderr_of([&] { st = config_parse(a.argc(), a.argv.data(), &c); });\n'
             '        CHECK_EQ(st, want);\n'
             '        if (want == RAD_OK) CHECK(c.kv_cache_priority == (value ? value : "experts-first"));\n'
             '    }\n'
             '}\n'
             '/* A whole-number option refuses what is not one',
         'TEST(kv_cache_priority_is_experts_first'),
))

# The block decides how to partition an unstated list. Observe that declaration instead
# of assuming n_expert / tp. One footprint unit groups every tensor of (layer, expert).
FOOTPRINT = FilePatch(path="core/place/planner.h", language="none", description="declared ownership", edits=(
    edit("ownership", "    int64_t expert_unit_max  = 0;",
         "    int64_t owned_per_layer = 0;   /* NCK23: -1 when routed layers disagree */\n"
         "    int64_t expert_unit_max  = 0;", "int64_t owned_per_layer = 0;"),
))
COUNTS = FilePatch(path="core/place/planner.cpp", language="none", description="count each owned group once", edits=(
    edit("counts", "    std::map<int32_t, int64_t> layer_experts;",
         "    std::map<int32_t, int64_t> layer_experts, owned_units;", "layer_experts, owned_units;"),
    edit("count", "            layer_experts[mu.layer] += b;",
         "            layer_experts[mu.layer] += b;\n"
         "            if (mu.layer >= 0 && (prog.meta.n_layers <= 0 || mu.layer < prog.meta.n_layers))\n"
         "                ++owned_units[mu.layer];", "++owned_units[mu.layer];"),
    edit("agree", "    out->n_units = (int64_t)units.size();",
         "    for (const auto& entry : owned_units)\n"
         "        out->owned_per_layer = !out->owned_per_layer || out->owned_per_layer == entry.second ? entry.second : -1;\n"
         "    out->n_units = (int64_t)units.size();", "for (const auto& entry : owned_units)"),
))

PATCHES = (FOOTPRINT, COUNTS, HEADER, CONFIG, OPTION, ENGINE, TESTS, PARSE)
