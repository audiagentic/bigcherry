"""RSC53 experts first: a lending cache of unstated size takes what every expert leaves."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, anchor, text, guard):
    return Edit(id="rsc53-experts-first-" + key, mode="replace", anchor=re.escape(anchor), text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=anchor.count("\n") + 1, rationale="one place seen whole")


TRIAL = "int vram_budget_trial(const Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out);\n"
SPLIT = "        VramBudget vb;\n        RAD_TRY(vram_budget_resolve(cfg_, facts, &vb));\n"

HEADER = FilePatch(path="core/mem/vram_budget.h", language="none", description="the rule", edits=(
    edit("rule", TRIAL, TRIAL + r"""
/* BC_RSC53: experts first. `all` is one card's every expert with the mover's spare slots, `least` the smallest cache
 * that will do (negative: it could not be sized). When both fit a card's elastic memory, the split keeps all experts on
 * the cards and `least` is only the cache's minimum, so the cache takes the rest. When they do not, nothing is lent in
 * the plan: the experts come first and the cache keeps its one session. 2 MiB: weights and cache round separately. */
inline void vram_experts_first(const Config& cfg, int64_t all, int64_t least, std::vector<VramFacts>* facts) {
    VramBudget trial;
    if (vram_budget_trial(cfg, *facts, &trial) != RAD_OK) return;
    const bool fit = least >= 0 && all <= trial.elastic && least <= trial.elastic - all - (int64_t{2} << 20);
    for (VramFacts& f : *facts) {
        if (fit) {
            f.expert_floor = all;
            f.kv_one = least;
        } else {
            f.lends = false;
        }
    }
}
""", "BC_RSC53: experts first"),
))

ENGINE = FilePatch(path="core/engine_bringup.cpp", language="none", description="where bc-serve starts it", edits=(
    edit("plan", SPLIT, r"""        /* BC_RSC53: a lending cache whose size nobody stated, on ranks with equal experts, in a start bc-serve makes (it
         * refits the pools afterwards). The least cache is one batch a session, or a stated max-model-len. */
        if (bc_plan::mode() != bc_plan::Mode::none && !broker_ && cfg_.kv_cache_tokens <= 0 &&
            cfg_.placement == "expert_tiered" && !facts.empty() && bc_kv_probes.size() == facts.size()) {
            const int64_t MiB = int64_t{1} << 20;
            const int64_t stated = cfg_.ctx_derived ? 0 : (int64_t)cfg_.max_ctx;
            const int64_t tokens = std::min<int64_t>(
                std::max<int64_t>((int64_t)cfg_.max_seqs * cfg_.max_tok, stated), (int64_t)cfg_.max_seqs * ctx);
            int64_t all = 0, least = 0;
            bool applies = tokens > 0;
            for (size_t i = 0; i < facts.size(); ++i) {
                applies = applies && facts[i].lends && wfs[i].experts > 0 && wfs[i].experts == wfs[0].experts;
                all = std::max(all, cfg_.draft_expert_placement == "host"
                                        ? expert_vram_floor_draft_hosted(wfs[i], 0)
                                        : expert_vram_floor(wfs[i], 0));
                const int64_t mib = bc_kv_probes[i]->pool_mib_for_tokens(tokens, facts[i].capacity / MiB);
                least = mib < 0 || least < 0
                            ? -1
                            : std::max({least, mib * MiB, (facts[i].kv_fixed + MiB - 1) / MiB * MiB});
            }
            if (applies) {
                vram_experts_first(cfg_, all, least, &facts);
                kv_floor = 0;
                for (const VramFacts& f : facts) kv_floor = std::max(kv_floor, f.kv_one);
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
TEST(experts_first_loads_every_expert_and_the_cache_takes_the_rest) {
    constexpr int64_t MiB = 1 << 20;
    Config c = derive_config();
    VramBudget b;
    std::vector<VramFacts> today{ few_experts(true) };
    CHECK_OK(vram_budget_trial(c, today, &b));
    CHECK(b.experts < 6000 * MiB);
    std::vector<VramFacts> facts = today;
    vram_experts_first(c, 6032 * MiB, 200 * MiB, &facts);
    CHECK(facts[0].lends);
    CHECK_OK(vram_budget_trial(c, facts, &b));
    CHECK_EQ(b.experts, 6032 * MiB);   /* the mover's spare slots with them */
    CHECK_EQ(b.kv, 4968 * MiB);
    CHECK_EQ(b.stage, 0 * MiB);
}
TEST(experts_first_without_room_for_them_keeps_one_session) {
    constexpr int64_t MiB = 1 << 20;
    Config c = derive_config();
    VramBudget b;
    std::vector<VramFacts> facts{ hand_facts(true) };
    vram_experts_first(c, 20032 * MiB, 200 * MiB, &facts);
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
        vram_experts_first(c, all, least, &facts);
        return facts[0].lends;
    };
    CHECK(fits(6032 * MiB, 4966 * MiB));
    CHECK(!fits(6032 * MiB, 4966 * MiB + 1));
    CHECK(!fits(6032 * MiB, -1));          /* a cache that could not be sized does not fit */
    CHECK(!fits(11001 * MiB, 0));
}
TEST(the_prefill_stage_is_two_layers_of_what_the_card_leaves_off) {
""", "BC_RSC53: experts first. hand_facts"),
))

PATCHES = (HEADER, ENGINE, TESTS)
