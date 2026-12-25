"""Turn --checkpoint-draft-window on where it can work when nothing states it (RSC59)."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, before, after, guard):
    return Edit(id=key, mode="replace", anchor=re.escape(before), text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale="long-anchor: the shortest whole lines unique in the file around the changed rule, "
                          "so an upstream change to it is seen")


HELP = FilePatch(path="core/config.cpp", language="none",
    description='help text', edits=(
    edit('draft-window-help-1',
         '                "                                    a prefix hit restores it rather than re-prefilling for it.\\n"\n'
         '                "                                    One drafter window more pinned host memory per slot (fewer\\n"\n'
         '                "                                    auto slots). Needs the prefix cache",\n'
         '                &Config::checkpoint_draft_window),\n'
         '        opt_flag("--prefix-cache-early-publish",\n',
         '                "                                    a prefix hit restores it rather than re-prefilling for it.\\n"\n'
         '                "                                    One drafter window more pinned host memory per slot (fewer\\n"\n'
         '                "                                    auto slots). Needs the prefix cache. Not given, on\\n"\n'
         '                "                                    where it can work",\n'
         '                &Config::checkpoint_draft_window),\n'
         '        opt_flag("--prefix-cache-early-publish",\n',
         '                "                                    auto slots). Needs the prefix cache. Not given, on\\n"'),
))


BRINGUP = FilePatch(path="core/engine_bringup.cpp", language="none",
    description='not stated, on where it can work, before the first memory probe', edits=(
    edit('draft-window-bringup-1',
         '\n'
         '    RAD_TRY(declare());\n'
         '    /* RSC42: a generator set its own length in declare() above and derives none. */\n'
         '    if (cfg_.max_ctx == 0 && cfg_.ctx_wanted > 0) {\n',
         '\n'
         '    RAD_TRY(declare());\n'
         '    /* BC_RSC59: before the first memory probe (set_drafter_window_snapshot), since it sizes the checkpoint slot. */\n'
         '    if (!cfg_.given.count("--checkpoint-draft-window")) {\n'
         '        const bool on = drafter_window_optional(ranks_[0]->program, cfg_);\n'
         '        cfg_.checkpoint_draft_window = on;\n'
         '        decide("--checkpoint-draft-window", on ? "on" : "off",\n'
         '               on ? "not given: the block drafter keeps its own window beside linear state"\n'
         '                  : "not given: no block drafter window that only this option would keep");\n'
         '    }\n'
         '    /* RSC42: a generator set its own length in declare() above and derives none. */\n'
         '    if (cfg_.max_ctx == 0 && cfg_.ctx_wanted > 0) {\n',
         '    /* BC_RSC59: before the first memory probe (set_drafter_window_snapshot), since it sizes the checkpoint slot. */'),
))


FLEET = FilePatch(path="core/fleet/config.cpp", language="none",
    description='a stated false emits no flag and still counts as stated', edits=(
    edit('draft-window-fleet-1',
         '        if (g != given.end() && src == "command line") src = g->second;\n'
         '    }\n'
         '    e->args = std::move(args);\n'
         '    cfg.plugin_options = std::move(e->cfg.plugin_options);\n',
         '        if (g != given.end() && src == "command line") src = g->second;\n'
         '    }\n'
         '    /* BC_RSC59: a flag the file sets to false emits no argument, and this one is on by default where it can work: a\n'
         '     * stated false has to count as stated. */\n'
         '    if (const auto w = given.find("--checkpoint-draft-window"); w != given.end()) cfg.given[w->first] = w->second;\n'
         '    e->args = std::move(args);\n'
         '    cfg.plugin_options = std::move(e->cfg.plugin_options);\n',
         '    /* BC_RSC59: a flag the file sets to false emits no argument, and this one is on by default where it can work: a'),
))


GEOMETRY = FilePatch(path="core/sched/geometry.cpp", language="none",
    description='the rule: block drafter window group beside linear state', edits=(
    edit('draft-window-geometry-1',
         '    restored_state(prog, &linear, &window);\n'
         '    return !linear && window && cfg.prefix_cache && cfg.checkpoint_interval > 0;\n'
         '}\n'
         '\n',
         '    restored_state(prog, &linear, &window);\n'
         '    return !linear && window && cfg.prefix_cache && cfg.checkpoint_interval > 0;\n'
         '}\n'
         '\n'
         'bool drafter_window_optional(const Program& prog, const Config& cfg) {\n'
         '    if (!(cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter.depth > 0 && cfg.prefix_cache &&\n'
         '          cfg.checkpoint_interval > 0))\n'
         '        return false;\n'
         '    bool linear = false, window = false, own = false;\n'
         '    restored_state(prog, &linear, &window);\n'
         '    for (const KVGroupInfo& kg : prog.kv_groups)\n'
         '        own |= kg.drafter && kg.decl.kind == RAD_KV_WINDOW && kg.block_size > 0 && !kg.layers.empty();\n'
         '    return linear && own;\n'
         '}\n'
         '\n',
         'bool drafter_window_optional(const Program& prog, const Config& cfg) {'),
))


GEOMETRY_H = FilePatch(path="core/sched/geometry.h", language="none",
    description='whether only the option would keep a block drafter window', edits=(
    edit('draft-window-geometry_h-1',
         ' * interval. Bring-up asks it before the geometry is resolved (Engine::drafter_window_snap). */\n'
         'bool window_snapshots(const Program& prog, const Config& cfg);\n'
         '\n'
         "/* Resolve the geometry from the declared program and the operator's budgets.\n",
         ' * interval. Bring-up asks it before the geometry is resolved (Engine::drafter_window_snap). */\n'
         'bool window_snapshots(const Program& prog, const Config& cfg);\n'
         "/* BC_RSC59: whether only --checkpoint-draft-window would put a block drafter's window into the checkpoint slots: the\n"
         ' * drafter keeps a window group of its own beside linear state, with speculation, the prefix cache and checkpoints on.\n'
         ' * Bring-up turns the option on there when nothing states it. */\n'
         'bool drafter_window_optional(const Program& prog, const Config& cfg);\n'
         '\n'
         "/* Resolve the geometry from the declared program and the operator's budgets.\n",
         "/* BC_RSC59: whether only --checkpoint-draft-window would put a block drafter's window into the checkpoint slots: the"),
))


FLEET_TEST = FilePatch(path="tests/fleet_config_test.cpp", language="none",
    description='false counts as stated', edits=(
    edit('draft-window-fleet_test-1',
         '    CHECK_EQ(m.cfg.given.at("--tp"), "models.qwen.tp");\n'
         '    CHECK_EQ(m.cfg.given.at("--served-model-name"), "models.qwen");\n'
         '}\n'
         '\n',
         '    CHECK_EQ(m.cfg.given.at("--tp"), "models.qwen.tp");\n'
         '    CHECK_EQ(m.cfg.given.at("--served-model-name"), "models.qwen");\n'
         '}\n'
         '\n'
         '/* BC_RSC59: false emits no flag, and still counts as stated. */\n'
         'TEST(a_false_drafter_window_counts_as_stated) {\n'
         '    for (const char* value : { "", "false", "true" }) {\n'
         '        fleet::FleetConfig fc;\n'
         '        const std::string line = *value ? std::string("    checkpoint-draft-window: ") + value + "\\n" : "";\n'
         '        CHECK_EQ(yload("models:\\n  m:\\n    model: /m/a.rad\\n" + line, &fc), RAD_OK);\n'
         '        REQUIRE_EQ(fc.models.size(), 1u);\n'
         '        const Config& c = fc.models[0].cfg;\n'
         '        CHECK_EQ(c.given.count("--checkpoint-draft-window"), *value ? 1u : 0u);\n'
         '        CHECK(c.checkpoint_draft_window == (std::string(value) == "true"));\n'
         '    }\n'
         '}\n'
         '\n',
         '/* BC_RSC59: false emits no flag, and still counts as stated. */'),
))


SCHED_TEST = FilePatch(path="tests/sched_test.cpp", language="none",
    description='the rule', edits=(
    edit('draft-window-sched_test-1',
         '    CHECK(g.window_ckpt);\n'
         '    CHECK(window_snapshots(prog, cfg));\n'
         '}\n'
         '\n',
         '    CHECK(g.window_ckpt);\n'
         '    CHECK(window_snapshots(prog, cfg));\n'
         '}\n'
         '\n'
         "/* BC_RSC59: the option turns itself on only where it alone would keep the drafter's window. */\n"
         'TEST(a_drafter_window_is_optional_only_beside_linear_state) {\n'
         '    struct Case { const char* name; bool linear, window, drafter_window; bool expect; };\n'
         '    for (const Case& c : { Case{ "block drafter window beside linear state", true, false, true, true },\n'
         '                           Case{ "no linear state: carried anyway", false, true, true, false },\n'
         '                           Case{ "a trunk window and linear state", true, true, true, true },\n'
         '                           Case{ "drafter keeps no window", true, false, false, false } }) {\n'
         '        Program prog;\n'
         '        prog.meta.n_layers = 16;\n'
         '        prog.drafter.kind = RAD_DRAFT_BLOCK;\n'
         '        prog.drafter.depth = 4;\n'
         '        prog.kv_groups.emplace_back();\n'
         '        auto group = [&](auto kind, int layer, bool drafter) {\n'
         '            KVGroupInfo k;\n'
         '            k.name = "g" + std::to_string(prog.kv_groups.size());\n'
         '            k.decl.kind = kind;\n'
         '            k.decl.window = 64;\n'
         '            k.block_size = 16;\n'
         '            k.layers = { layer };\n'
         '            k.drafter = drafter;\n'
         '            prog.kv_groups.push_back(k);\n'
         '        };\n'
         '        group(RAD_KV_FULL, 0, false);\n'
         '        if (c.linear) group(RAD_KV_LINEAR, 1, false);\n'
         '        if (c.window) group(RAD_KV_WINDOW, 2, false);\n'
         '        group(c.drafter_window ? RAD_KV_WINDOW : RAD_KV_FULL, 16, true);\n'
         '        Config cfg;\n'
         '        cfg.n_spec = 4;\n'
         '        cfg.prefix_cache = true;\n'
         '        cfg.checkpoint_interval = 256;\n'
         '        if (drafter_window_optional(prog, cfg) != c.expect) std::fprintf(stderr, "case: %s\\n", c.name);\n'
         '        CHECK(drafter_window_optional(prog, cfg) == c.expect);\n'
         '        for (int off = 0; off < 3; ++off) {\n'
         '            Config no = cfg;\n'
         '            if (off == 0) no.n_spec = 0;\n'
         '            if (off == 1) no.prefix_cache = false;\n'
         '            if (off == 2) no.checkpoint_interval = 0;\n'
         '            CHECK(!drafter_window_optional(prog, no));\n'
         '        }\n'
         '        prog.drafter.kind = RAD_DRAFT_HISTORY;   /* no block drafter */\n'
         '        CHECK(!drafter_window_optional(prog, cfg));\n'
         '    }\n'
         '}\n'
         '\n',
         "/* BC_RSC59: the option turns itself on only where it alone would keep the drafter's window. */"),
))


PATCHES = (HELP, BRINGUP, FLEET, GEOMETRY, GEOMETRY_H, FLEET_TEST, SCHED_TEST,)
