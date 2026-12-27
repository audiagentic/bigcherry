"""RSC53/NCK27 experts first: a lending cache of unstated size takes what every expert leaves, on equal or unequal
ranks. rad0126's per-rank step takes the count this rule names."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, anchor, text, guard):
    return Edit(id="rsc53-experts-first-" + key, mode="replace", anchor=re.escape(anchor), text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=anchor.count("\n") + 1, rationale="one place seen whole")


TRIAL = "int vram_budget_trial(const Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out);\n"
SPLIT = "        VramBudget vb;\n        RAD_TRY(vram_budget_resolve(cfg_, facts, &vb));\n"

HEADER = FilePatch(path="core/mem/vram_budget.h", language="none", description="the rule", edits=(
    edit("rule", TRIAL, TRIAL + r"""
/* BC_RSC53: experts first, one rule for equal and unequal ranks. all[i]: rank i's every expert with the
 * mover's spare slots; least[i]: the smallest cache that will do there (negative: it could not be sized). Each rank
 * is judged by its own elastic memory, the shared terms charged as the common split charges them. 2 MiB: weights
 * and cache round separately.
 *
 * Does not fit on some rank: nothing is lent in the plan, so the experts come first and the cache keeps one session.
 * Fits, equal ranks: the facts make the common split keep all experts, and the cache takes the rest.
 * Fits, unequal ranks: the common split cannot say it. The facts stay, and `tokens` is the count every rank pages
 * beside all its experts (tokens_in(rank, pool_mib)), at most `most`; the per-rank step takes it. */
struct VramExpertsFirst {
    bool    fit = false;
    bool    uneven = false;
    int64_t tokens = 0;
};
template <class TokensIn>
inline VramExpertsFirst vram_experts_first(const Config& cfg, const std::vector<int64_t>& all,
                                           const std::vector<int64_t>& least, int64_t most, TokensIn tokens_in,
                                           std::vector<VramFacts>* facts) {
    constexpr int64_t MiB = int64_t{1} << 20;
    VramExpertsFirst r;
    const size_t n = facts->size();
    if (!n || all.size() != n || least.size() != n) return r;
    VramFacts shared = (*facts)[0];
    for (const VramFacts& f : *facts) {
        shared.staging = std::max(shared.staging, f.staging);
        shared.prefetch = std::max(shared.prefetch, f.prefetch);
        shared.held_out = std::max(shared.held_out, f.held_out);
        if ((int64_t)f.n_queues * f.queue_bytes + f.queue_scratch >
            (int64_t)shared.n_queues * shared.queue_bytes + shared.queue_scratch) {
            shared.n_queues = f.n_queues;
            shared.queue_bytes = f.queue_bytes;
            shared.queue_scratch = f.queue_scratch;
        }
    }
    r.fit = true;
    int64_t tokens = most, all_max = 0, least_max = 0;
    for (size_t i = 0; i < n; ++i) {
        const VramFacts& f = (*facts)[i];
        r.uneven = r.uneven || all[i] != all[0] || f.kv_ceiling != (*facts)[0].kv_ceiling ||
                   f.kv_fixed != (*facts)[0].kv_fixed;
        all_max = std::max(all_max, all[i]);
        least_max = std::max(least_max, least[i]);
        VramFacts one = f;
        one.staging = shared.staging;
        one.prefetch = shared.prefetch;
        one.held_out = shared.held_out;
        one.n_queues = shared.n_queues;
        one.queue_bytes = shared.queue_bytes;
        one.queue_scratch = shared.queue_scratch;
        Config c = cfg;
        if (i < c.devices.size()) c.devices = { cfg.devices[i] }; /* that card's own named headroom */
        VramBudget b;
        if (vram_budget_trial(c, { one }, &b) != RAD_OK) return VramExpertsFirst{};
        if (least[i] < 0 || all[i] > b.elastic || least[i] > b.elastic - all[i] - 2 * MiB) {
            r.fit = false;
            continue;
        }
        const int64_t pool_mib = b.claimable / MiB - (b.statics + all[i] + MiB - 1) / MiB;
        tokens = std::min<int64_t>(tokens, tokens_in(i, pool_mib));
    }
    for (VramFacts& f : *facts) {
        if (!r.fit) {
            f.lends = false;
        } else if (!r.uneven) {
            f.expert_floor = all_max;
            f.kv_one = least_max;
        }
    }
    if (r.fit && r.uneven) r.tokens = tokens;
    return r;
}
""", "BC_RSC53: experts first"),
))

ENGINE = FilePatch(path="core/engine_bringup.cpp", language="none", description="where bc-serve starts it", edits=(
    edit("plan", SPLIT, r"""        /* BC_RSC53: a lending cache whose size nobody stated, in a start bc-serve makes (it refits the pools
         * afterwards). The least cache is one batch a session, or a stated max-model-len. */
        int64_t bc_first_tokens = 0;   /* unequal ranks: the count the per-rank step below takes */
        if (bc_plan::mode() != bc_plan::Mode::none && !broker_ && cfg_.kv_cache_tokens <= 0 &&
            cfg_.placement == "expert_tiered" && !facts.empty() && bc_kv_probes.size() == facts.size() &&
            wfs.size() == facts.size()) {
            const int64_t MiB = int64_t{1} << 20;
            const int64_t stated = cfg_.ctx_derived ? 0 : (int64_t)cfg_.max_ctx;
            const int64_t tokens = std::min<int64_t>(
                std::max<int64_t>((int64_t)cfg_.max_seqs * cfg_.max_tok, stated), (int64_t)cfg_.max_seqs * ctx);
            std::vector<int64_t> all, least;
            bool applies = tokens > 0, even_experts = true;
            for (size_t i = 0; i < facts.size(); ++i) {
                applies = applies && facts[i].lends && wfs[i].experts > 0;
                even_experts = even_experts && wfs[i].experts == wfs[0].experts;
                all.push_back(cfg_.draft_expert_placement == "host" ? expert_vram_floor_draft_hosted(wfs[i], 0)
                                                                    : expert_vram_floor(wfs[i], 0));
                const int64_t mib = bc_kv_probes[i]->pool_mib_for_tokens(tokens, facts[i].capacity / MiB);
                least.push_back(mib < 0 ? -1 : std::max(mib * MiB, (facts[i].kv_fixed + MiB - 1) / MiB * MiB));
            }
            /* The per-rank step needs what it re-splits: separate cards it may size on its own. */
            if (!even_experts)
                applies = applies && cfg_.vram_claim <= 0 && cfg_.gpu_memory_mib <= 0 &&
                          !cfg_.copyless_residents && !cfg_.weights_disk_tier && !cfg_.kv_streams;
            if (applies) {
                const VramExpertsFirst first = vram_experts_first(
                    cfg_, all, least, (int64_t)cfg_.max_seqs * ctx,
                    [&](size_t i, int64_t pool_mib) { return bc_kv_probes[i]->paged_tokens(pool_mib * MiB); },
                    &facts);
                bc_first_tokens = first.tokens;
                if (!first.fit || !first.uneven) {
                    kv_floor = 0;
                    for (const VramFacts& f : facts) kv_floor = std::max(kv_floor, f.kv_one);
                }
            }
        }
""" + SPLIT, "BC_RSC53: a lending cache whose size nobody stated"),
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
                              int64_t{1} << 40, [](size_t, int64_t) { return int64_t{0}; }, facts);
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
        CHECK(!r.uneven);
        CHECK_EQ(r.tokens, 0);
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
/* nemochonk-tp3-xtx as recorded on 2130.4.0: an expert is 29 layers of 3,342,336 bytes; the third rank (R9700, no
 * helper of the cache's cost on the other two) has 30,778 MiB for weights and cache, 1,376 MiB of statics and spare,
 * and pages 10,404 bytes a token over 75,770,000 fixed. The counts beside all experts for the three measured splits
 * are 1,241,756, 1,688,943 and 2,173,420 tokens. */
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
TEST(experts_first_on_unequal_ranks_counts_from_the_rank_that_binds) {
    constexpr int64_t MiB = 1 << 20, expert = 29 * 3342336ll;
    Config c = derive_config();
    const auto tokens_in = [&](size_t i, int64_t mib) {
        return i < 2 ? int64_t{1} << 40 : (mib * MiB - 75770000) / 10404;
    };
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
            const VramExpertsFirst r = vram_experts_first(c, all, least, int64_t{8} << 20, tokens_in, &facts);
            CHECK(r.fit);
            CHECK(r.uneven);
            CHECK_EQ(r.tokens, split.tokens);
            for (size_t i = 0; i < 3; ++i) {      /* the common split's facts are not touched */
                CHECK(facts[i].lends);
                CHECK_EQ(facts[i].expert_floor, before[i].expert_floor);
                CHECK_EQ(facts[i].kv_one, before[i].kv_one);
            }
        }
        std::vector<VramFacts> facts = nemo_ranks(c);
        CHECK_EQ(vram_experts_first(c, all, least, 1000, tokens_in, &facts).tokens, 1000);   /* never above all sessions */
    }
}
TEST(experts_first_one_rank_too_small_lends_nothing_anywhere) {
    constexpr int64_t MiB = 1 << 20;
    const Config c = derive_config();
    Config cc = c;
    std::vector<VramFacts> facts = nemo_ranks(cc);
    const VramExpertsFirst r = vram_experts_first(c, { 5000 * MiB, 5000 * MiB, 40000 * MiB }, { MiB, MiB, MiB },
                                                  int64_t{8} << 20, [](size_t, int64_t) { return int64_t{1}; }, &facts);
    CHECK(!r.fit);
    CHECK_EQ(r.tokens, 0);
    for (const VramFacts& f : facts) CHECK(!f.lends);
}
TEST(the_prefill_stage_is_two_layers_of_what_the_card_leaves_off) {
""", "BC_RSC53: experts first. hand_facts"),
))

PATCHES = (HEADER, ENGINE, TESTS)
