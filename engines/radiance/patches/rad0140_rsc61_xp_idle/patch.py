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

STATE = FilePatch(path="core/runtime/xp_state.h", language="none", description="whether there is anything to fetch", edits=(
    edit("state", "    bool         have_snap = false, judge = false;\n",
         "    bool         have_snap = false, judge = false;\n"
         "    bool         any_off = true;   /* BC_RSC61: an expert this rank computes is off the card */\n",
         "bool         any_off = true"),
))

SWITCHES = FilePatch(path="core/runtime/xp_state.h", language="none", description="count of the logged switches", edits=(
    edit("switches", "    int          last_layer = -1;",
         "    int          switches = 0;         /* BC_RSC61: idle and awake changes logged */\n    int          last_layer = -1;",
         "BC_RSC61: idle and awake changes logged"),
))

XPREFETCH = FilePatch(path="core/runtime/xprefetch.cpp", language="none", description="idle without off-card experts", edits=(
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
    edit("gate", "    x.last_layer = layer;\n    if (x.passes < x.rest_until) return RAD_OK;\n",
         """    x.last_layer = layer;
    /* BC_RSC61: nothing off the card, nothing to predict. xp_mark_run and xp_step_run go on, so a pending
     * request is still sent and a patched entry restored. Passes go on, so a rest runs out; nothing else is
     * reset: no prediction is made or counted meanwhile. */
    if (!x.any_off) return RAD_OK;
    if (x.passes < x.rest_until) return RAD_OK;
""", "BC_RSC61: nothing off the card"),
))

SWITCHES = FilePatch(path="core/runtime/xp_state.h", language="none", description="count of the logged switches", edits=(
    edit("switches", "    int          last_layer = -1;",
         "    int          switches = 0;         /* BC_RSC61: idle and awake changes logged */\n    int          last_layer = -1;",
         "BC_RSC61: idle and awake changes logged"),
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

PATCHES = (MOVER, REMOTE_H, REMOTE, CTX, STATE, SWITCHES, XPREFETCH, ENGINE, TESTS, MOVED, RANK)
