"""RSC61 fix 1: no expert prefetch while every expert this rank computes is on the card."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, before, after, guard):
    return Edit(id="rsc61-idle-" + key, mode="replace", anchor=re.escape(before), text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale="long-anchor: the whole block, so an upstream change to it is seen")


MOVER = FilePatch(path="core/place/mover.h", language="none", description="whether an expert this rank computes is off the card", edits=(
    edit("query",
         "    uint64_t pool_ranges_epoch() const { return pool_ranges_epoch_; }\n",
         """    uint64_t pool_ranges_epoch() const { return pool_ranges_epoch_; }

    /* BC_RSC61: whether any expert this rank computes is off the card. An expert is off it when it holds no slab
     * slot and is not static VRAM; the host slot a resident keeps does not count. `elsewhere(layer, expert)` names
     * the ones another card computes: they are never read here. The list of experts is built once for each
     * `key` (who computes what), and the last one found off the card is looked at first. */
    bool expert_off_card(uint64_t key, const std::function<bool(int layer, int expert)>& elsewhere) {
        if (!plan_) return false;
        if (!watch_built_ || watch_key_ != key) {
            watch_.clear();
            for (size_t u = 0; u < plan_->units.size() && u < unit_.size(); ++u) {
                const MoveUnit& mu = plan_->units[u];
                if (mu.layer >= 0 && mu.expert >= 0 && mu.tier != Tier::Mapped && !elsewhere(mu.layer, mu.expert))
                    watch_.push_back((int32_t)u);
            }
            watch_built_ = true;
            watch_key_ = key;
            watch_hit_ = 0;
        }
        const auto off = [&](int32_t u) { return unit_[(size_t)u].slab_slot < 0 && unit_[(size_t)u].tier != Tier::VRAM; };
        if (watch_hit_ < watch_.size() && off(watch_[watch_hit_])) return true;
        for (size_t i = 0; i < watch_.size(); ++i)
            if (off(watch_[i])) { watch_hit_ = i; return true; }
        return false;
    }
""", "BC_RSC61: whether any expert this rank computes"),
    edit("members",
         "    uint64_t             pool_ranges_epoch_ = 1;\n",
         "    uint64_t             pool_ranges_epoch_ = 1;\n"
         "    std::vector<int32_t> watch_;            /* BC_RSC61: expert_off_card's experts */\n"
         "    bool                 watch_built_ = false;\n"
         "    uint64_t             watch_key_ = 0;\n"
         "    size_t               watch_hit_ = 0;\n",
         "std::vector<int32_t> watch_;"),
))

REMOTE_H = FilePatch(path="core/place/bc_moe_remote_engine.h", language="none", description="declare the ownership query", edits=(
    edit("declare", '#include "bc_moe_remote.h"\n',
         '#include "bc_moe_remote.h"\n'
         "/* BC_RSC61: whether a helper computes this rank's expert at decode, and a key that changes when that answer can. */\n"
         'extern "C" int bc_moe_remote_unit_elsewhere(const BcMoeRemoteGeneration* g, int rank, int layer, int expert);\n'
         'extern "C" uint64_t bc_moe_remote_elsewhere_key(const BcMoeRemoteGeneration* g);\n',
         "bc_moe_remote_unit_elsewhere"),
))

REMOTE = FilePatch(path="core/place/bc_moe_remote.cpp", language="none", description="whether a helper computes an expert", edits=(
    edit("elsewhere",
         "/* R3_MOE_WORKER_SKIP_OWNED=1: a helper-owned expert is not placed at all",
         """/* BC_RSC61: the ownership test of bc_moe_remote_skip_unit without its placement conditions. */
extern "C" int bc_moe_remote_unit_elsewhere(const BcMoeRemoteGeneration* g, int rank, int layer, int expert) {
    if (!g || !g->open() || bc_moe_remote_shadow(g) || bc_moe_remote_mask_only(g)) return 0;
    {
        std::lock_guard<std::mutex> lock(g->maps_mu);
        const auto it = g->layer_maps.find(layer);
        if (it == g->layer_maps.end()) return 0;
        const auto held = it->second.range.find(rank);
        if (held == it->second.range.end() || expert < 0 || expert >= held->second.second) return 0;
        for (int32_t slot : it->second.slot)
            if (slot < 0) return 0;
        expert += held->second.first;
    }
    return g->vt.owns_expert && g->vt.owns_expert(g->vt.self, layer, expert) ? 1 : 0;
}

/* The key is the generation's address, which does not change when experts migrate. That is safe: the epoch check
 * (worker_epoch.h) refuses any map that moves an expert between the engine and the helpers, so a list of the
 * experts this rank computes, built once per generation, cannot go stale. */
extern "C" uint64_t bc_moe_remote_elsewhere_key(const BcMoeRemoteGeneration* g) {
    return g && g->open() ? (uint64_t)(uintptr_t)g : 0;
}

/* R3_MOE_WORKER_SKIP_OWNED=1: a helper-owned expert is not placed at all""", "bc_moe_remote_unit_elsewhere(const"),
))

CTX = FilePatch(path="core/runtime/ctx.h", language="none", description="the engine tells the prefetch once a pass", edits=(
    edit("ctx", "    bool xp_on() const { return xp_ != nullptr; }\n",
         "    bool xp_on() const { return xp_ != nullptr; }\n"
         "    /* BC_RSC61: before a pass, whether any expert this rank computes is off the card; without one the\n"
         "     * prefetch predicts nothing. */\n"
         "    void xp_set_off_card(bool any);\n",
         "void xp_set_off_card(bool any);"),
))

HEADER = FilePatch(path="core/runtime/xprefetch.h", language="none", description="the pass, rest and judgement bookkeeping", edits=(
    edit('seam',
         "constexpr int kXpEnts     = kXpParts * kXpTabs;   /* an expert's map entries, [part][table] */\n",
         'constexpr int kXpEnts     = kXpParts * kXpTabs;   /* an expert\'s map entries, [part][table] */\n\nconstexpr int64_t  kXpWindow    = 2048;\nconstexpr double   kXpMinUse    = 0.30;\nconstexpr uint32_t kXpMinJudged = 512;\nconstexpr uint32_t kXpMinUsed   = 128;\nstatic_assert(kXpMinUsed <= (uint32_t)(kXpMinUse * kXpMinJudged), "would rest a window the share test passes");\nconstexpr int64_t  kXpRest      = 8192;\n\n/* BC_RSC61: what decides whether a pass predicts, apart from the kernels, so a host test runs the code the\n * engine runs: the pass count, the rest a poor payoff orders, and the gate for nothing to fetch. */\nenum class XpVerdict { Keep, LowShare, FewUsed };\nstruct XpPayoff {\n    int      last_layer = -1;      /* the last layer asked for: a lower one starts a pass */\n    int64_t  passes = 0, rest_until = 0, rests = 0;\n    int64_t  calls = 0;            /* predictions made */\n    uint32_t snap_copied = 0, snap_routed = 0;\n    bool     have_snap = false, judge = false;\n    bool     any_off = true;       /* an expert this rank computes is off the card */\n    /* What the card run must show: closings of the gate, those right after a pass that predicted, and passes\n     * from the second closed one on that still had a restore or a request pending (none expected). */\n    int      closed_run = 0;\n    bool     predicted = false, closed_after_predict = false;\n    int64_t  checked = 0;          /* second closed passes of a closing after a predicting pass: the check ran */\n    int64_t  closings = 0, closings_after_predict = 0, pending_violations = 0;\n\n    /* At each routed layer: whether to predict there. */\n    bool gate(int layer, bool new_pass, bool pending) {\n        if (new_pass) {\n            ++passes;\n            if (any_off) {\n                closed_run = 0;\n            } else if (++closed_run == 1) {\n                ++closings;\n                closed_after_predict = predicted;\n                if (predicted) ++closings_after_predict;\n            } else {\n                if (closed_run == 2 && closed_after_predict) ++checked;\n                if (pending) ++pending_violations;\n            }\n            predicted = false;\n        }\n        last_layer = layer;\n        return any_off && passes >= rest_until;\n    }\n    /* After a prediction: whether its window is full. */\n    bool predicted_one() {\n        predicted = true;\n        return ++calls % kXpWindow == 0;\n    }\n    /* The counters of one window ago. The first window after a rest is not judged (its counters predate the\n     * rest), so each rest is followed by one full fresh window. */\n    XpVerdict judge_window(uint32_t copied, uint32_t routed, uint32_t* dc, uint32_t* dr) {\n        *dc = copied - snap_copied;\n        *dr = routed - snap_routed;\n        snap_copied = copied;\n        snap_routed = routed;\n        const bool low_share = *dc >= kXpMinJudged && (double)*dr < kXpMinUse * (double)*dc;\n        const bool few_used = *dr < kXpMinUsed;\n        if (judge && (low_share || few_used)) {\n            rest_until = passes + kXpRest;\n            judge = false;\n            ++rests;\n            return low_share ? XpVerdict::LowShare : XpVerdict::FewUsed;\n        }\n        judge = true;\n        return XpVerdict::Keep;\n    }\n};\n',
         'struct XpPayoff {'),
))

STATE = FilePatch(path="core/runtime/xp_state.h", language="none", description="the state holds the bookkeeping", edits=(
    edit('base',
         'struct XpState {\n',
         'struct XpState : XpPayoff {   /* BC_RSC61 */\n',
         'struct XpState : XpPayoff'),
    edit('lastlayer',
         '    int          last_layer = -1;      /* the last layer predicted for: a lower one starts a pass */\n',
         '    int          switches = 0;         /* BC_RSC61: idle and awake changes logged */\n',
         'BC_RSC61: idle and awake changes logged'),
    edit('payoff',
         '    /* Payoff: the share of copies the steps use, judged every kXpWindow predictions from the\n     * counters (stats_h lags one window); below kXpMinUse the prefetch rests. */\n    int64_t      passes = 0, rest_until = 0, rests = 0;\n    int64_t      calls = 0;\n    uint32_t     snap_copied = 0, snap_routed = 0;\n    bool         have_snap = false, judge = false;\n',
         '    /* Payoff and gate: XpPayoff (xprefetch.h). */\n',
         'Payoff and gate: XpPayoff'),
))

XPREFETCH = FilePatch(path="core/runtime/xprefetch.cpp", language="none", description="idle without off-card experts", edits=(
    edit('consts',
         'constexpr int64_t  kXpWindow    = 2048;\nconstexpr double   kXpMinUse    = 0.30;\nconstexpr uint32_t kXpMinJudged = 512;\nconstexpr uint32_t kXpMinUsed   = 128;\nstatic_assert(kXpMinUsed <= (uint32_t)(kXpMinUse * kXpMinJudged), "would rest a window the share test passes");\nconstexpr int64_t  kXpRest      = 8192;\n',
         '/* The window, shares and rest: xprefetch.h, with XpPayoff (BC_RSC61). */\n',
         'with XpPayoff (BC_RSC61)'),
    edit('judge',
         '    if (x.have_snap) {\n        const volatile XpStats* h = x.stats_h;\n        const uint32_t copied = h->copied, routed = h->routed;\n        const uint32_t dc = copied - x.snap_copied, dr = routed - x.snap_routed;\n        x.snap_copied = copied;\n        x.snap_routed = routed;\n        const bool low_share = dc >= kXpMinJudged && (double)dr < kXpMinUse * (double)dc;\n        const bool few_used = dr < kXpMinUsed;\n        if (x.judge && (low_share || few_used)) {\n            x.rest_until = x.passes + kXpRest;\n            x.judge = false;\n            if (x.rests++ == 0) {\n                if (low_share)\n                    RAD_INFO("rank %d: expert prefetch resting: the steps used %.0f%% of its last %u copies, under "\n                             "the %.0f%% that pays for them; it measures again every %lld passes", rank_,\n                             100.0 * dr / dc, dc, 100.0 * kXpMinUse, (long long)kXpRest);\n                else\n                    RAD_INFO("rank %d: expert prefetch resting: the steps used %u of its copies in the last %lld "\n                             "predictions, under the %u that pay for its stream; it measures again every %lld "\n                             "passes", rank_, dr, (long long)kXpWindow, kXpMinUsed, (long long)kXpRest);\n            }\n        } else {\n            x.judge = true;\n        }\n    }\n',
         '    if (x.have_snap) {\n        const volatile XpStats* h = x.stats_h;\n        uint32_t dc = 0, dr = 0;\n        const XpVerdict v = x.judge_window(h->copied, h->routed, &dc, &dr);\n        if (v != XpVerdict::Keep && x.rests == 1) {\n            if (v == XpVerdict::LowShare)\n                RAD_INFO("rank %d: expert prefetch resting: the steps used %.0f%% of its last %u copies, under "\n                         "the %.0f%% that pays for them; it measures again every %lld passes", rank_,\n                         100.0 * dr / dc, dc, 100.0 * kXpMinUse, (long long)kXpRest);\n            else\n                RAD_INFO("rank %d: expert prefetch resting: the steps used %u of its copies in the last %lld "\n                         "predictions, under the %u that pay for its stream; it measures again every %lld "\n                         "passes", rank_, dr, (long long)kXpWindow, kXpMinUsed, (long long)kXpRest);\n        }\n    }\n',
         'x.judge_window(h->copied'),
    edit("set", "int Ctx::xp_predict_run(",
         """/* BC_RSC61. */
void Ctx::xp_set_off_card(bool any) {
    if (!xp_ || xp_->any_off == any) return;
    xp_->any_off = any;
    if (xp_->switches++ < 8)
        RAD_INFO("rank %d: expert prefetch %s", rank_,
                 any ? "awake: an expert this rank computes is off the card"
                     : "idle: every expert this rank computes is on the card");
}

int Ctx::xp_predict_run(""", "void Ctx::xp_set_off_card(bool any) {"),
    edit('gate',
         '    if (layer <= x.last_layer) {\n        if (x.tail_live) {\n            RAD_TRY(rad_event_record(x.tail, x.stream));\n            RAD_TRY(rad_event_wait(cs, x.tail));\n            x.tail_live = false;\n        }\n        ++x.passes;\n    }\n    x.last_layer = layer;\n    if (x.passes < x.rest_until) return RAD_OK;\n',
         '    const bool new_pass = layer <= x.last_layer;\n    if (new_pass) {\n        if (x.tail_live) {\n            RAD_TRY(rad_event_record(x.tail, x.stream));\n            RAD_TRY(rad_event_wait(cs, x.tail));\n            x.tail_live = false;\n        }\n    }\n    /* BC_RSC61: no prediction while the prefetch rests or nothing is off the card. xp_mark_run and xp_step_run go\n     * on, so a pending request is still sent and a patched entry restored. */\n    if (!x.gate(layer, new_pass, x.restore_g >= 0 || x.pend.valid)) return RAD_OK;\n',
         'BC_RSC61: no prediction while'),
    edit('count',
         '    if (++x.calls % kXpWindow == 0) xp_judge(x);\n',
         '    if (x.predicted_one()) xp_judge(x);\n',
         'x.predicted_one()'),
    edit('report',
         '    xp_free(x);\n    xp_.reset();\n',
         '    RAD_INFO("rank %d: expert prefetch: idle %lld times (%lld right after a pass that predicted, %lld of them checked on the next pass), %lld passes with "\n             "work pending while idle", rank_, (long long)x.closings, (long long)x.closings_after_predict,\n             (long long)x.checked, (long long)x.pending_violations);\n    xp_free(x);\n    xp_.reset();\n',
         'passes with "\n             "work pending'),
))

ENGINE = FilePatch(path="core/engine.cpp", language="none", description="tell the prefetch before each pass", edits=(
    edit("engine", "                    r.xp_pool_epoch = ep;\n                }\n",
         """                    r.xp_pool_epoch = ep;
                }
                /* BC_RSC61 */
                const BcMoeRemoteGeneration* gen = bc_remote_admission_.generation();
                const int64_t asked = rad_mono_ns();
                const bool off = r.mover.expert_off_card(
                    bc_moe_remote_elsewhere_key(gen),
                    [&](int layer, int expert) { return bc_moe_remote_unit_elsewhere(gen, index, layer, expert) != 0; });
                /* The walk over every expert, timed once, on the second pass that finds none off the card (the
                 * first builds the list). */
                if (!off && r.xp_walks < 2 && ++r.xp_walks == 2)
                    RAD_INFO("rank %d: expert prefetch: asking whether an expert is off the card took %.1f us", index,
                             (double)(rad_mono_ns() - asked) / 1000.0);
                r.ctx.xp_set_off_card(off);
""", "r.ctx.xp_set_off_card("),
))

TESTS = FilePatch(path="tests/place_test.cpp", language="none", description="what counts as off the card", edits=(
    edit("test", "TEST(mover_promotes_and_demotes_through_the_shadow_slots) {\n",
         """/* BC_RSC61: a pooled expert counts as off the card; one another card computes does not. */
TEST(mover_names_experts_off_the_card_for_the_prefetch) {
    HeatFixture hf;
    Mover m;
    MoverConfig mc;
    CHECK_OK(m.init(hf.f.prog, hf.plan, mc));
    CHECK(m.expert_off_card(1, [](int, int) { return false; }));
    CHECK(m.expert_off_card(1, [](int, int) { return false; }));
    CHECK(!m.expert_off_card(2, [](int, int) { return true; }));
    const MoveUnit& hot = hf.plan.units[(size_t)hf.unit_of_expert(4)];
    CHECK(m.expert_off_card(3, [&](int, int expert) { return expert != hot.expert; }));
}

TEST(mover_promotes_and_demotes_through_the_shadow_slots) {
""", "mover_names_experts_off_the_card_for_the_prefetch"),
))

RANK = FilePatch(path="core/engine_priv.h", language="none", description="count the walks for the one report", edits=(
    edit("rank", "    uint64_t  xp_pool_epoch = 0;\n",
         "    uint64_t  xp_pool_epoch = 0;\n    int       xp_walks = 0;   /* BC_RSC61: walks that found no expert off the card, up to the reported one */\n",
         "int       xp_walks = 0;"),
))

MOVED = FilePatch(path="tests/place_test.cpp", language="none", description="one expert moved on and one off", edits=(
    edit("before",
         "    ComputeWork work;\n    const int32_t ids[4] = {4, 5, 6, 7};\n",
         """    /* BC_RSC61: the hot expert starts off the card; remember which experts start on it. */
    const auto only = [&](int32_t unit) {
        const int32_t e = hf.plan.units[(size_t)unit].expert;
        return [e](int, int expert) { return expert != e; };
    };
    std::vector<int32_t> resident;
    for (int32_t u = 0; u < (int32_t)hf.plan.units.size(); ++u)
        if (hf.plan.units[(size_t)u].expert >= 0 && h.tier(u) == Tier::VRAM) resident.push_back(u);
    CHECK(m.expert_off_card(10, only(hot)));
    ComputeWork work;
    const int32_t ids[4] = {4, 5, 6, 7};
""", "BC_RSC61: the hot expert starts off the card"),
    edit("after", "    CHECK(h.tier(hot) == Tier::VRAM);\n",
         """    CHECK(h.tier(hot) == Tier::VRAM);
    CHECK(!m.expert_off_card(11, only(hot)));
    int moved_off = 0;
    for (const int32_t u : resident)
        if (h.tier(u) != Tier::VRAM) CHECK(m.expert_off_card(100 + (uint64_t)u, only(u))), ++moved_off;
    CHECK(moved_off >= 1);
""", "int moved_off = 0;"),
))

PAYOFF = FilePatch(path="tests/place_test.cpp", language="none", description="the prefetch gate and rest, on the engine's code", edits=(
    edit("payoff", "TEST(mover_promotes_and_demotes_through_the_shadow_slots) {\n",
         """/* BC_RSC61: one pass of `layers` routed layers through the prefetch's bookkeeping; returns the predictions made.
 * No copy is ever used, so a judged window orders a rest. */
static int xp_pass(rad::XpPayoff& x, int layers, uint32_t* copied) {
    int made = 0;
    for (int l = 0; l < layers; ++l) {
        if (!x.gate(l, l <= x.last_layer, false)) continue;
        ++made;
        if (x.predicted_one()) {
            uint32_t dc = 0, dr = 0;
            if (x.have_snap) (void)x.judge_window(*copied += 1000, 0, &dc, &dr);
            x.have_snap = true;
        }
    }
    return made;
}

TEST(xp_gate_follows_the_experts_off_the_card) {
    rad::XpPayoff x;
    uint32_t copied = 0;
    x.any_off = false;
    CHECK_EQ(xp_pass(x, 8, &copied), 0);
    CHECK_EQ(xp_pass(x, 8, &copied), 0);
    x.any_off = true;
    CHECK_EQ(xp_pass(x, 8, &copied), 8);
    x.any_off = false;
    CHECK_EQ(xp_pass(x, 8, &copied), 0);
    CHECK_EQ(x.closings_after_predict, 1);
    CHECK_EQ(x.checked, 0);
    CHECK_EQ(xp_pass(x, 8, &copied), 0);
    CHECK_EQ(x.checked, 1);
    CHECK_EQ(x.pending_violations, 0);
}

/* Closing for one pass only never reaches the check, and work still pending on the second closed pass is counted. */
TEST(xp_gate_counts_only_the_closings_it_could_check) {
    rad::XpPayoff x;
    for (int i = 0; i < 10; ++i) {   /* predict, then one closed pass with work still pending */
        x.any_off = true;
        if (x.gate(0, true, false)) (void)x.predicted_one();
        x.any_off = false;
        CHECK(!x.gate(0, true, true));
    }
    CHECK_EQ(x.closings_after_predict, 10);
    CHECK_EQ(x.checked, 0);
    CHECK_EQ(x.pending_violations, 0);
    CHECK(!x.gate(0, true, true));
    CHECK_EQ(x.checked, 1);
    CHECK_EQ(x.pending_violations, 1);
}

TEST(xp_rest_still_comes_when_the_gate_closes_every_other_pass) {
    rad::XpPayoff x;
    uint32_t copied = 0;
    int64_t made = 0;
    for (int p = 0; made < 3 * rad::kXpWindow && p < 4000; ++p) {
        x.any_off = (p & 1) == 0;
        made += xp_pass(x, 40, &copied);
    }
    CHECK(x.rests >= 1);
}

TEST(xp_expert_leaving_during_a_rest_waits_for_its_end) {
    rad::XpPayoff x;
    uint32_t copied = 0;
    for (int p = 0; x.rests == 0 && p < 4000; ++p) (void)xp_pass(x, 40, &copied);
    REQUIRE_EQ(x.rests, 1);
    const int64_t until = x.rest_until;
    x.any_off = false;
    CHECK_EQ(xp_pass(x, 40, &copied), 0);
    x.any_off = true;
    for (int p = 0; x.passes + 1 < until && p < 10000; ++p) CHECK_EQ(xp_pass(x, 40, &copied), 0);
    CHECK_EQ(x.passes + 1, until);
    CHECK_EQ(xp_pass(x, 40, &copied), 40);
}

TEST(mover_promotes_and_demotes_through_the_shadow_slots) {
""", "xp_expert_leaving_during_a_rest_waits_for_its_end"),
))

PATCHES = (MOVER, REMOTE_H, REMOTE, CTX, HEADER, STATE, XPREFETCH, ENGINE, TESTS, PAYOFF, MOVED, RANK)
