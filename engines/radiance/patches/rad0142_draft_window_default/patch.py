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
         '}\n'
         '\n'
         'TEST(cold_card_capabilities_are_typed_and_specific_to_the_model) {\n'
         '    fleet::FleetConfig fc;\n',
         '}\n'
         '\n'
         '/* BC_RSC59: false emits no flag, and still counts as stated. */\n'
         'TEST(a_false_drafter_window_counts_as_stated) {\n'
         '    for (const char* value : { "", "false", "true" }) {\n'
         '        fleet::FleetConfig fc;\n'
         '        const std::string line = *value ? std::string("    checkpoint-draft-window: ") + value + "\\n" : "";\n'
         '        CHECK_EQ(yload("models:\\n  m:\\n    model: /m/a.bin\\n" + line, &fc), RAD_OK);\n'
         '        REQUIRE_EQ(fc.models.size(), 1u);\n'
         '        const Config& c = fc.models[0].cfg;\n'
         '        CHECK_EQ(c.given.count("--checkpoint-draft-window"), *value ? 1u : 0u);\n'
         '        CHECK(c.checkpoint_draft_window == (std::string(value) == "true"));\n'
         '    }\n'
         '}\n'
         '\n'
         'TEST(cold_card_capabilities_are_typed_and_specific_to_the_model) {\n'
         '    fleet::FleetConfig fc;\n',
         '/* BC_RSC59: false emits no flag, and still counts as stated. */'),
    edit('draft-window-fleet_test-2',
         '    CHECK_EQ(yload("server:\\n  host: \\"::\\"\\n  port: 8123\\n  log: debug\\n  allow-host: [a.example, b.example]\\n"\n'
         '                  "memory:\\n  gpu-headroom-mib: 160\\n  host-mib: 4096\\n  disk-tier: /var/cache/r\\n"\n'
         '                  "models:\\n  a:\\n    model: /m/a.rad\\n  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models.size(), 2u);\n'
         '    for (const fleet::ModelEntry& m : fc.models) {\n',
         '    CHECK_EQ(yload("server:\\n  host: \\"::\\"\\n  port: 8123\\n  log: debug\\n  allow-host: [a.example, b.example]\\n"\n'
         '                  "memory:\\n  gpu-headroom-mib: 160\\n  host-mib: 4096\\n  disk-tier: /var/cache/r\\n"\n'
         '                  "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models.size(), 2u);\n'
         '    for (const fleet::ModelEntry& m : fc.models) {\n',
         '                  "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);'),
    edit('draft-window-fleet_test-3',
         'TEST(keyless_remote_access_key) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("server:\\n  DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true\\nmodels:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad}\\n", &fc),\n'
         '             RAD_OK);\n'
         '    for (const fleet::ModelEntry& m : fc.models) CHECK(m.cfg.keyless_remote_access);\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.models.front().cfg.keyless_remote_access);\n'
         '    CHECK(refused("server:\\n  DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true\\n  api-key: k\\n"\n'
         '                  "models:\\n  a: {model: /m/a.rad}\\n"));\n'
         '}\n'
         '\n',
         'TEST(keyless_remote_access_key) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("server:\\n  DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true\\nmodels:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n", &fc),\n'
         '             RAD_OK);\n'
         '    for (const fleet::ModelEntry& m : fc.models) CHECK(m.cfg.keyless_remote_access);\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.models.front().cfg.keyless_remote_access);\n'
         '    CHECK(refused("server:\\n  DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true\\n  api-key: k\\n"\n'
         '                  "models:\\n  a: {model: /m/a.bin}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK_EQ(yload("server:\\n  DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey: true\\nmodels:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n", &fc),'),
    edit('draft-window-fleet_test-4',
         'TEST(queue_reserve_key) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory:\\n  queue-reserve: 2\\nmodels:\\n  a:\\n    model: /m/a.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.queue_reserve, 2);\n'
         '    CHECK(refused("memory:\\n  queue-reserve: 0\\nmodels:\\n  a:\\n    model: /m/a.rad\\n"));\n'
         '    CHECK(refused("memory:\\n  queue-reserve: 25\\nmodels:\\n  a:\\n    model: /m/a.rad\\n"));\n'
         '    CHECK(refused("memory:\\n  queue-reserve: eight\\nmodels:\\n  a:\\n    model: /m/a.rad\\n"));\n'
         '}\n'
         '\n'
         "/* memory.card-headroom-mib: one card's reserve by ordinal, the others keep gpu-headroom-mib. */\n"
         'TEST(a_card_keeps_its_own_headroom) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory:\\n  gpu-headroom-mib: 160\\n  card-headroom-mib: {0: 4096, 2: 0}\\n"\n'
         '                   "models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.card_headroom_mib.size(), 2u);\n'
         '    CHECK_EQ(fc.card_headroom_mib.at(0), 4096);\n'
         '    CHECK_EQ(fc.card_headroom_mib.at(2), 0);\n'
         '    CHECK_EQ(fc.models.front().cfg.gpu_headroom_mib, 160);\n'
         '    CHECK(refused("memory:\\n  card-headroom-mib: 4096\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  card-headroom-mib: {gpu0: 4096}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  card-headroom-mib: {0: -1}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, card-headroom-mib: {0: 1}}\\n"));\n'
         '}\n'
         '\n'
         "/* memory.pinned-numa-node: the node pinned host memory prefers, -1 (unset) for each card's own. */\n"
         'TEST(pinned_host_memory_can_name_its_node) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory:\\n  host-mib: 4096\\n  pinned-numa-node: 1\\n"\n'
         '                   "models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.pinned_numa_node, 1);\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.pinned_numa_node, -1);\n'
         '    CHECK(refused("memory:\\n  pinned-numa-node: -1\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  pinned-numa-node: 1024\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  pinned-numa-node: node0\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         "    /* The fleet's own key: a model entry that names it is the misplaced message, not a misspelling. */\n"
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, pinned-numa-node: 0}\\n"));\n'
         '}\n'
         '\n'
         '/* memory.pinned-numa-policy: prefer (default, MPOL_PREFERRED) or bind (MPOL_BIND). */\n'
         'TEST(pinned_host_memory_policy_is_prefer_or_bind) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.pinned_numa_bind);\n'
         '    CHECK_EQ(yload("memory:\\n  pinned-numa-node: 1\\n  pinned-numa-policy: bind\\n"\n'
         '                   "models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK(fc.pinned_numa_bind);\n'
         '    CHECK_EQ(yload("memory:\\n  pinned-numa-policy: prefer\\n"\n'
         '                   "models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.pinned_numa_bind);\n'
         '    CHECK(refused("memory:\\n  pinned-numa-policy: interleave\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, pinned-numa-policy: bind}\\n"));\n'
         '}\n'
         '\n'
         'TEST(host_floor_is_a_memory_key) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, 8192);\n'
         '    CHECK_EQ(yload("memory:\\n  host-floor-mib: 2048\\nmodels:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, 2048);\n'
         '    CHECK_EQ(yload("memory:\\n  host-floor-mib: 16384\\nmodels:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, 16384);\n'
         '    const std::string top = std::to_string(fleet::kMaxHostFloorMib);\n'
         '    CHECK_EQ(yload("memory:\\n  host-floor-mib: " + top + "\\nmodels:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, fleet::kMaxHostFloorMib);\n'
         "    /* Below the minimum, past the top (the floor plus the loads' reservations stay in an int64_t)\n"
         '     * and anything but a whole number of MiB. */\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 2047\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 0\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: -1\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: " + std::to_string(fleet::kMaxHostFloorMib + 1) +\n'
         '                  "\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 8G\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 4096.5\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         "    /* The fleet's own key: not a model's, not the defaults', not the server's. */\n"
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, host-floor-mib: 4096}\\n"));\n'
         '    CHECK(refused("defaults:\\n  host-floor-mib: 4096\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("server:\\n  host-floor-mib: 4096\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '}\n'
         '\n',
         'TEST(queue_reserve_key) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory:\\n  queue-reserve: 2\\nmodels:\\n  a:\\n    model: /m/a.bin\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.queue_reserve, 2);\n'
         '    CHECK(refused("memory:\\n  queue-reserve: 0\\nmodels:\\n  a:\\n    model: /m/a.bin\\n"));\n'
         '    CHECK(refused("memory:\\n  queue-reserve: 25\\nmodels:\\n  a:\\n    model: /m/a.bin\\n"));\n'
         '    CHECK(refused("memory:\\n  queue-reserve: eight\\nmodels:\\n  a:\\n    model: /m/a.bin\\n"));\n'
         '}\n'
         '\n'
         "/* memory.card-headroom-mib: one card's reserve by ordinal, the others keep gpu-headroom-mib. */\n"
         'TEST(a_card_keeps_its_own_headroom) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory:\\n  gpu-headroom-mib: 160\\n  card-headroom-mib: {0: 4096, 2: 0}\\n"\n'
         '                   "models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.card_headroom_mib.size(), 2u);\n'
         '    CHECK_EQ(fc.card_headroom_mib.at(0), 4096);\n'
         '    CHECK_EQ(fc.card_headroom_mib.at(2), 0);\n'
         '    CHECK_EQ(fc.models.front().cfg.gpu_headroom_mib, 160);\n'
         '    CHECK(refused("memory:\\n  card-headroom-mib: 4096\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  card-headroom-mib: {gpu0: 4096}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  card-headroom-mib: {0: -1}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, card-headroom-mib: {0: 1}}\\n"));\n'
         '}\n'
         '\n'
         "/* memory.pinned-numa-node: the node pinned host memory prefers, -1 (unset) for each card's own. */\n"
         'TEST(pinned_host_memory_can_name_its_node) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory:\\n  host-mib: 4096\\n  pinned-numa-node: 1\\n"\n'
         '                   "models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.pinned_numa_node, 1);\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.pinned_numa_node, -1);\n'
         '    CHECK(refused("memory:\\n  pinned-numa-node: -1\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  pinned-numa-node: 1024\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  pinned-numa-node: node0\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         "    /* The fleet's own key: a model entry that names it is the misplaced message, not a misspelling. */\n"
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, pinned-numa-node: 0}\\n"));\n'
         '}\n'
         '\n'
         '/* memory.pinned-numa-policy: prefer (default, MPOL_PREFERRED) or bind (MPOL_BIND). */\n'
         'TEST(pinned_host_memory_policy_is_prefer_or_bind) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.pinned_numa_bind);\n'
         '    CHECK_EQ(yload("memory:\\n  pinned-numa-node: 1\\n  pinned-numa-policy: bind\\n"\n'
         '                   "models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK(fc.pinned_numa_bind);\n'
         '    CHECK_EQ(yload("memory:\\n  pinned-numa-policy: prefer\\n"\n'
         '                   "models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.pinned_numa_bind);\n'
         '    CHECK(refused("memory:\\n  pinned-numa-policy: interleave\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, pinned-numa-policy: bind}\\n"));\n'
         '}\n'
         '\n'
         'TEST(host_floor_is_a_memory_key) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, 8192);\n'
         '    CHECK_EQ(yload("memory:\\n  host-floor-mib: 2048\\nmodels:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, 2048);\n'
         '    CHECK_EQ(yload("memory:\\n  host-floor-mib: 16384\\nmodels:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, 16384);\n'
         '    const std::string top = std::to_string(fleet::kMaxHostFloorMib);\n'
         '    CHECK_EQ(yload("memory:\\n  host-floor-mib: " + top + "\\nmodels:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.host_floor_mib, fleet::kMaxHostFloorMib);\n'
         "    /* Below the minimum, past the top (the floor plus the loads' reservations stay in an int64_t)\n"
         '     * and anything but a whole number of MiB. */\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 2047\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 0\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: -1\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: " + std::to_string(fleet::kMaxHostFloorMib + 1) +\n'
         '                  "\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 8G\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("memory:\\n  host-floor-mib: 4096.5\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         "    /* The fleet's own key: not a model's, not the defaults', not the server's. */\n"
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, host-floor-mib: 4096}\\n"));\n'
         '    CHECK(refused("defaults:\\n  host-floor-mib: 4096\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("server:\\n  host-floor-mib: 4096\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK_EQ(yload("memory:\\n  queue-reserve: 2\\nmodels:\\n  a:\\n    model: /m/a.bin\\n", &fc), RAD_OK);'),
    edit('draft-window-fleet_test-5',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory: {gpu-headroom-mib: 160}\\n"\n'
         '                   "models:\\n  a: {model: /m/a.rad, gpu-memory-mib: 12000}\\n  b: {model: /m/b.rad}\\n", &fc),\n'
         '             RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.gpu_memory_mib, 12000);\n',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("memory: {gpu-headroom-mib: 160}\\n"\n'
         '                   "models:\\n  a: {model: /m/a.bin, gpu-memory-mib: 12000}\\n  b: {model: /m/b.rad}\\n", &fc),\n'
         '             RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.gpu_memory_mib, 12000);\n',
         '                   "models:\\n  a: {model: /m/a.bin, gpu-memory-mib: 12000}\\n  b: {model: /m/b.rad}\\n", &fc),'),
    edit('draft-window-fleet_test-6',
         'TEST(a_model_names_the_cards_it_may_use) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad, cards: [1]}\\n  b: {model: /m/b.rad, tp: 2, cards: [1, 0]}\\n"\n'
         '                  "  c: {model: /m/c.rad}\\n  d: {model: /m/d.rad, cards: all}\\n", &fc), RAD_OK);\n'
         '    REQUIRE_EQ(fc.models[0].cards.size(), 1u);\n',
         'TEST(a_model_names_the_cards_it_may_use) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin, cards: [1]}\\n  b: {model: /m/b.rad, tp: 2, cards: [1, 0]}\\n"\n'
         '                  "  c: {model: /m/c.rad}\\n  d: {model: /m/d.rad, cards: all}\\n", &fc), RAD_OK);\n'
         '    REQUIRE_EQ(fc.models[0].cards.size(), 1u);\n',
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin, cards: [1]}\\n  b: {model: /m/b.rad, tp: 2, cards: [1, 0]}\\n"'),
    edit('draft-window-fleet_test-7',
         '    CHECK(fc.models[3].cards.empty());\n'
         '    fleet::FleetConfig plain;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n", &plain), RAD_OK);\n'
         '    CHECK(plain.models[0].args == fc.models[0].args);\n'
         '\n'
         '    CHECK_EQ(yload("cards: [0, 2]\\nmodels:\\n  a: {model: /m/a.rad, cards: [2]}\\n", &fc), RAD_OK);\n'
         "    /* outside the fleet's cards, fewer than its ranks, twice, not a list, under defaults */\n"
         '    CHECK(refused("cards: [0, 2]\\nmodels:\\n  a: {model: /m/a.rad, cards: [1]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, tp: 2, cards: [1]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, cards: [1, 1]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, cards: 1}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, cards: []}\\n"));\n'
         '    CHECK(refused("defaults: {cards: [0]}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '}\n'
         '\n'
         'TEST(scheduler_cards_and_groups) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("cards: [0, 1]\\nscheduler: {load-timeout: 90s, drain-timeout: 500ms, keepalive: 5s}\\n"\n'
         '                  "models:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad}\\n  c: {model: /m/c.rad}\\n"\n'
         '                  "groups:\\n  rag: {together: [a, b]}\\n  big: {exclusive: [a, c]}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.cards.size(), 2u);\n',
         '    CHECK(fc.models[3].cards.empty());\n'
         '    fleet::FleetConfig plain;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &plain), RAD_OK);\n'
         '    CHECK(plain.models[0].args == fc.models[0].args);\n'
         '\n'
         '    CHECK_EQ(yload("cards: [0, 2]\\nmodels:\\n  a: {model: /m/a.bin, cards: [2]}\\n", &fc), RAD_OK);\n'
         "    /* outside the fleet's cards, fewer than its ranks, twice, not a list, under defaults */\n"
         '    CHECK(refused("cards: [0, 2]\\nmodels:\\n  a: {model: /m/a.bin, cards: [1]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, tp: 2, cards: [1]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, cards: [1, 1]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, cards: 1}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, cards: []}\\n"));\n'
         '    CHECK(refused("defaults: {cards: [0]}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '}\n'
         '\n'
         'TEST(scheduler_cards_and_groups) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("cards: [0, 1]\\nscheduler: {load-timeout: 90s, drain-timeout: 500ms, keepalive: 5s}\\n"\n'
         '                  "models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n  c: {model: /m/c.rad}\\n"\n'
         '                  "groups:\\n  rag: {together: [a, b]}\\n  big: {exclusive: [a, c]}\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.cards.size(), 2u);\n',
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &plain), RAD_OK);'),
    edit('draft-window-fleet_test-8',
         '    CHECK(fc.groups[1].kind == fleet::Group::Kind::Exclusive);\n'
         '    fleet::FleetConfig off;\n'
         '    CHECK_EQ(yload("scheduler: {stuck-exit: 0}\\nmodels:\\n  a: {model: /m/a.rad}\\n", &off), RAD_OK);\n'
         '    CHECK_EQ(off.stuck_exit_ms, 0);\n'
         '    CHECK_EQ(off.swap_hold_ms, 0);\n'
         '    fleet::FleetConfig hold;\n'
         '    CHECK_EQ(yload("scheduler: {load-timeout: 15m, swap-hold: 10m}\\nmodels:\\n  a: {model: /m/a.rad}\\n", &hold), RAD_OK);\n'
         '    CHECK_EQ(hold.swap_hold_ms, 600000);\n'
         '    CHECK_EQ(yload("scheduler: {swap-hold: 0}\\nmodels:\\n  a: {model: /m/a.rad}\\n", &hold), RAD_OK);\n'
         '    CHECK_EQ(hold.swap_hold_ms, 0);\n'
         '    CHECK(refused("scheduler: {swap-hold: forever}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("scheduler: {swap-hold: 120s}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("scheduler: {load-timeout: 30s, swap-hold: 60s}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    fleet::FleetConfig slow;\n'
         '    CHECK_EQ(yload("scheduler: {stuck-exit: 5m}\\nmodels:\\n  a: {model: /m/a.rad}\\n", &slow), RAD_OK);\n'
         '    CHECK_EQ(slow.stuck_exit_ms, 300000);\n'
         '    CHECK_EQ(yload("cards: all\\nmodels:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK(fc.cards.empty());\n'
         '    CHECK_EQ(yload("scheduler: {warm-up: false}\\nmodels:\\n  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.warm_up);\n'
         '    CHECK(refused("scheduler: {warm-up: soon}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK(fc.groups[1].kind == fleet::Group::Kind::Exclusive);\n'
         '    fleet::FleetConfig off;\n'
         '    CHECK_EQ(yload("scheduler: {stuck-exit: 0}\\nmodels:\\n  a: {model: /m/a.bin}\\n", &off), RAD_OK);\n'
         '    CHECK_EQ(off.stuck_exit_ms, 0);\n'
         '    CHECK_EQ(off.swap_hold_ms, 0);\n'
         '    fleet::FleetConfig hold;\n'
         '    CHECK_EQ(yload("scheduler: {load-timeout: 15m, swap-hold: 10m}\\nmodels:\\n  a: {model: /m/a.bin}\\n", &hold), RAD_OK);\n'
         '    CHECK_EQ(hold.swap_hold_ms, 600000);\n'
         '    CHECK_EQ(yload("scheduler: {swap-hold: 0}\\nmodels:\\n  a: {model: /m/a.bin}\\n", &hold), RAD_OK);\n'
         '    CHECK_EQ(hold.swap_hold_ms, 0);\n'
         '    CHECK(refused("scheduler: {swap-hold: forever}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("scheduler: {swap-hold: 120s}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("scheduler: {load-timeout: 30s, swap-hold: 60s}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    fleet::FleetConfig slow;\n'
         '    CHECK_EQ(yload("scheduler: {stuck-exit: 5m}\\nmodels:\\n  a: {model: /m/a.bin}\\n", &slow), RAD_OK);\n'
         '    CHECK_EQ(slow.stuck_exit_ms, 300000);\n'
         '    CHECK_EQ(yload("cards: all\\nmodels:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK(fc.cards.empty());\n'
         '    CHECK_EQ(yload("scheduler: {warm-up: false}\\nmodels:\\n  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '    CHECK(!fc.warm_up);\n'
         '    CHECK(refused("scheduler: {warm-up: soon}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK_EQ(yload("scheduler: {stuck-exit: 0}\\nmodels:\\n  a: {model: /m/a.bin}\\n", &off), RAD_OK);'),
    edit('draft-window-fleet_test-9',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  kv-cache-dtype: i8\\n  max-model-len: 65536\\n  priority: 5\\n"\n'
         '                  "models:\\n  a:\\n    model: /m/a.rad\\n  b:\\n    model: /m/b.rad\\n    max-model-len: 4096\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.kv_cache_dtype, "i8");\n'
         '    CHECK_EQ(fc.models[0].cfg.max_ctx, 65536);\n',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  kv-cache-dtype: i8\\n  max-model-len: 65536\\n  priority: 5\\n"\n'
         '                  "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n    max-model-len: 4096\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.kv_cache_dtype, "i8");\n'
         '    CHECK_EQ(fc.models[0].cfg.max_ctx, 65536);\n',
         '                  "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n    max-model-len: 4096\\n", &fc), RAD_OK);'),
    edit('draft-window-fleet_test-10',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  sched-max-wait-ms: 1200000\\n"\n'
         '                   "models:\\n  a:\\n    model: /m/a.rad\\n  b:\\n    model: /m/b.rad\\n    sched-max-wait-ms: 300000\\n", &fc),\n'
         '             RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.sched_max_wait_ms, 1200000);\n',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  sched-max-wait-ms: 1200000\\n"\n'
         '                   "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n    sched-max-wait-ms: 300000\\n", &fc),\n'
         '             RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.sched_max_wait_ms, 1200000);\n',
         '                   "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n    sched-max-wait-ms: 300000\\n", &fc),'),
    edit('draft-window-fleet_test-11',
         'TEST(control_vector_slots_are_per_model) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a:\\n    model: /m/a.rad\\n    control-vector-slots: 4\\n"\n'
         '                   "    control-vector-variant: vector\\n  b:\\n    model: /m/b.rad\\n", &fc),\n'
         '             RAD_OK);\n',
         'TEST(control_vector_slots_are_per_model) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a:\\n    model: /m/a.bin\\n    control-vector-slots: 4\\n"\n'
         '                   "    control-vector-variant: vector\\n  b:\\n    model: /m/b.rad\\n", &fc),\n'
         '             RAD_OK);\n',
         '    CHECK_EQ(yload("models:\\n  a:\\n    model: /m/a.bin\\n    control-vector-slots: 4\\n"'),
    edit('draft-window-fleet_test-12',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  control-vector: off\\n  control-vector-variant: uncensored\\n"\n'
         '                   "models:\\n  a:\\n    model: /m/a.rad\\n  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.control_vector_variant, "uncensored");\n'
         '    CHECK_EQ(fc.models[1].cfg.control_vector_variant, "uncensored");\n',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  control-vector: off\\n  control-vector-variant: uncensored\\n"\n'
         '                   "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.control_vector_variant, "uncensored");\n'
         '    CHECK_EQ(fc.models[1].cfg.control_vector_variant, "uncensored");\n',
         '                   "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);'),
    edit('draft-window-fleet_test-13',
         'TEST(control_vector_file_is_per_model) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a:\\n    model: /m/a.rad\\n    control-vector-file: /v/a.gguf\\n"\n'
         '                   "  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.control_vector_file, "/v/a.gguf");\n',
         'TEST(control_vector_file_is_per_model) {\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a:\\n    model: /m/a.bin\\n    control-vector-file: /v/a.gguf\\n"\n'
         '                   "  b:\\n    model: /m/b.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.control_vector_file, "/v/a.gguf");\n',
         '    CHECK_EQ(yload("models:\\n  a:\\n    model: /m/a.bin\\n    control-vector-file: /v/a.gguf\\n"'),
    edit('draft-window-fleet_test-14',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  per-card-budget: off\\n"\n'
         '                   "models:\\n  a:\\n    model: /m/a.rad\\n  b:\\n    model: /m/b.rad\\n    per-card-budget: on\\n",\n'
         '                   &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.per_card_budget, "off");\n',
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("defaults:\\n  per-card-budget: off\\n"\n'
         '                   "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n    per-card-budget: on\\n",\n'
         '                   &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.per_card_budget, "off");\n',
         '                   "models:\\n  a:\\n    model: /m/a.bin\\n  b:\\n    model: /m/b.rad\\n    per-card-budget: on\\n",'),
    edit('draft-window-fleet_test-15',
         '    /* Top-level keys starting with x- are ignored, so they can hold anchors. */\n'
         '    CHECK_EQ(yload("x-common: &common\\n  tp: 2\\n  max-num-seqs: 4\\n"\n'
         '                  "models:\\n  a:\\n    <<: *common\\n    model: /m/a.rad\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.tp, 2);\n'
         '    CHECK_EQ(yload("defaults: &d\\n  max-num-seqs: 4\\n"\n'
         '                  "models:\\n  a:\\n    <<: *d\\n    model: /m/a.rad\\n    tp: 2\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.max_seqs, 4);\n'
         '    CHECK_EQ(fc.models[0].cfg.tp, 2);\n',
         '    /* Top-level keys starting with x- are ignored, so they can hold anchors. */\n'
         '    CHECK_EQ(yload("x-common: &common\\n  tp: 2\\n  max-num-seqs: 4\\n"\n'
         '                  "models:\\n  a:\\n    <<: *common\\n    model: /m/a.bin\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.tp, 2);\n'
         '    CHECK_EQ(yload("defaults: &d\\n  max-num-seqs: 4\\n"\n'
         '                  "models:\\n  a:\\n    <<: *d\\n    model: /m/a.bin\\n    tp: 2\\n", &fc), RAD_OK);\n'
         '    CHECK_EQ(fc.models[0].cfg.max_seqs, 4);\n'
         '    CHECK_EQ(fc.models[0].cfg.tp, 2);\n',
         '                  "models:\\n  a:\\n    <<: *common\\n    model: /m/a.bin\\n", &fc), RAD_OK);'),
    edit('draft-window-fleet_test-16',
         '    CHECK(refused("server: {port: 8000}\\n"));                                     /* no models */\n'
         '    CHECK(refused("models: {}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, max-num-seq: 8}\\n"));           /* unknown key */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, port: 9000}\\n"));               /* server key on a model */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, served-model-name: x}\\n"));\n'
         '    CHECK(refused("server: {tp: 2}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));          /* model key on server */\n'
         '    CHECK(refused("tp: 2\\nmodels:\\n  a: {model: /m/a.rad}\\n"));                    /* model key at the top */\n'
         '    CHECK(refused("models:\\n  a:\\n    model: /m/a.rad\\n    tp: 2\\n    tp: 4\\n"));  /* given twice */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, tp: 0}\\n"));                    /* config_parse refuses */\n'
         '    CHECK(refused("models:\\n  a: {tp: 2}\\n"));                                     /* no model source */\n'
         '    CHECK(refused("models:\\n  \\"a:b\\": {model: /m/a.rad}\\n"));                    /* \':\' is base:adapter */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad, aliases: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, weights-disk-tier: yes}\\n"));   /* true or false */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, tp: [1, 2]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, ttl: soon}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, park: {ram: maybe}}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, park: {restore: soon}}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, flex: {kv: {min-tokens: 9, max-tokens: 3}}}\\n"));\n'
         '    CHECK(refused("defaults: {aliases: [x]}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("server: {log: loud}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("cards: [0, 0]\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\ngroups:\\n  g: {together: [a, nope]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad}\\n"\n'
         '                  "groups:\\n  g: {together: [a, b]}\\n  h: {exclusive: [b, a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\ngroups:\\n  g: {together: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: [unclosed\\n"));                                   /* YAML syntax */\n'
         '    CHECK(refused("---\\nmodels: {a: {model: /m/a.rad}}\\n---\\nmodels: {b: {model: /m/b.rad}}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK(refused("server: {port: 8000}\\n"));                                     /* no models */\n'
         '    CHECK(refused("models: {}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, max-num-seq: 8}\\n"));           /* unknown key */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, port: 9000}\\n"));               /* server key on a model */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, served-model-name: x}\\n"));\n'
         '    CHECK(refused("server: {tp: 2}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));          /* model key on server */\n'
         '    CHECK(refused("tp: 2\\nmodels:\\n  a: {model: /m/a.bin}\\n"));                    /* model key at the top */\n'
         '    CHECK(refused("models:\\n  a:\\n    model: /m/a.bin\\n    tp: 2\\n    tp: 4\\n"));  /* given twice */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, tp: 0}\\n"));                    /* config_parse refuses */\n'
         '    CHECK(refused("models:\\n  a: {tp: 2}\\n"));                                     /* no model source */\n'
         '    CHECK(refused("models:\\n  \\"a:b\\": {model: /m/a.bin}\\n"));                    /* \':\' is base:adapter */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad, aliases: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, weights-disk-tier: yes}\\n"));   /* true or false */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, tp: [1, 2]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, ttl: soon}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, park: {ram: maybe}}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, park: {restore: soon}}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, flex: {kv: {min-tokens: 9, max-tokens: 3}}}\\n"));\n'
         '    CHECK(refused("defaults: {aliases: [x]}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("server: {log: loud}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("cards: [0, 0]\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\ngroups:\\n  g: {together: [a, nope]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n"\n'
         '                  "groups:\\n  g: {together: [a, b]}\\n  h: {exclusive: [b, a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\ngroups:\\n  g: {together: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: [unclosed\\n"));                                   /* YAML syntax */\n'
         '    CHECK(refused("---\\nmodels: {a: {model: /m/a.bin}}\\n---\\nmodels: {b: {model: /m/b.rad}}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, max-num-seq: 8}\\n"));           /* unknown key */'),
    edit('draft-window-fleet_test-17',
         '    /* A cache this release refuses is written as the command line gave it, with what replaces it\n'
         '     * as a comment beside it; the file still loads as YAML, and the refusal comes from the key. */\n'
         '    const std::string packed = yaml_of({ "radiance", "--model", "/m/a.rad", "--kv-cache-dtype", "k6_v4" });\n'
         '    CHECK(packed.find("kv-cache-dtype: k6_v4   # not served: i8 is the 8-bit cache") != std::string::npos);\n'
         '    const std::string e4m3 = yaml_of({ "radiance", "--model", "/m/a.rad", "--kv-cache-dtype", "fp8" });\n'
         '    CHECK(e4m3.find("kv-cache-dtype: fp8   # served for few models") != std::string::npos);\n'
         '    fleet::FleetConfig fe;\n',
         '    /* A cache this release refuses is written as the command line gave it, with what replaces it\n'
         '     * as a comment beside it; the file still loads as YAML, and the refusal comes from the key. */\n'
         '    const std::string packed = yaml_of({ "radiance", "--model", "/m/a.bin", "--kv-cache-dtype", "k6_v4" });\n'
         '    CHECK(packed.find("kv-cache-dtype: k6_v4   # not served: i8 is the 8-bit cache") != std::string::npos);\n'
         '    const std::string e4m3 = yaml_of({ "radiance", "--model", "/m/a.bin", "--kv-cache-dtype", "fp8" });\n'
         '    CHECK(e4m3.find("kv-cache-dtype: fp8   # served for few models") != std::string::npos);\n'
         '    fleet::FleetConfig fe;\n',
         '    const std::string packed = yaml_of({ "radiance", "--model", "/m/a.bin", "--kv-cache-dtype", "k6_v4" });'),
    edit('draft-window-fleet_test-18',
         'const char* const kPair =\n'
         '    "models:\\n"\n'
         '    "  flashnext: {model: /m/a.rad}\\n"\n'
         '    "  qwen: {model: /m/b.rad}\\n"\n'
         '    "  coding: {pool: [flashnext, qwen], aliases: [assist]}\\n"\n',
         'const char* const kPair =\n'
         '    "models:\\n"\n'
         '    "  flashnext: {model: /m/a.bin}\\n"\n'
         '    "  qwen: {model: /m/b.rad}\\n"\n'
         '    "  coding: {pool: [flashnext, qwen], aliases: [assist]}\\n"\n',
         '    "  flashnext: {model: /m/a.bin}\\n"'),
    edit('draft-window-fleet_test-19',
         '     * members may sit in any groups, or none. */\n'
         '    fleet::FleetConfig p;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad}\\n"\n'
         '                   "  g: {model: /m/g.rad}\\n  coding: {pool: [g, b, a]}\\n"\n'
         '                   "groups:\\n  pair: {exclusive: [a, b]}\\n", &p),\n',
         '     * members may sit in any groups, or none. */\n'
         '    fleet::FleetConfig p;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n"\n'
         '                   "  g: {model: /m/g.rad}\\n  coding: {pool: [g, b, a]}\\n"\n'
         '                   "groups:\\n  pair: {exclusive: [a, b]}\\n", &p),\n',
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n"'),
    edit('draft-window-fleet_test-20',
         '    /* Two virtual ids may pool the same models, in any order each. */\n'
         '    fleet::FleetConfig o;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad}\\n"\n'
         '                   "  one: {pool: [a, b]}\\n  two: {pool: [b, a]}\\n", &o), RAD_OK);\n'
         '    CHECK_EQ(o.virtuals.size(), 2u);\n'
         '    /* pool-spill is off unless set, and belongs to a pool alone. */\n'
         '    CHECK_EQ(v.spill, 0);\n'
         '    fleet::FleetConfig sp;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad}\\n"\n'
         '                   "  v: {pool: [a, b], pool-spill: 2}\\n", &sp), RAD_OK);\n'
         '    if (!sp.virtuals.empty()) CHECK_EQ(sp.virtuals[0].spill, 2);\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, pool-spill: 2}\\n"));\n'
         '    CHECK(refused("defaults: {pool-spill: 2}\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a], pool-spill: -1}\\n"));\n'
         '}\n'
         '\n'
         'TEST(virtual_ids_that_could_never_route_are_refused) {\n'
         '    /* A pool is a non-empty list of ids. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: []}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: a}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a, a]}\\n"));\n'
         '    /* Members are model ids: not unknown names, not aliases, not other virtual ids. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [nope]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, aliases: [x]}\\n  v: {pool: [x]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a]}\\n  w: {pool: [v]}\\n"));\n'
         '    /* The entry configures no engine of its own. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {model: /m/v.rad, pool: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a], tp: 2}\\n"));\n'
         '    /* An alias may not collide; a pool cannot be a default; group: names residency coupling\n'
         '     * now, not routing -- it is no key of a models: entry. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a], aliases: [a]}\\n"));\n'
         '    CHECK(refused("defaults: {pool: [a]}\\nmodels:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  b: {model: /m/b.rad}\\n  v: {group: [a, b]}\\n"\n'
         '                  "groups:\\n  pair: {exclusive: [a, b]}\\n"));\n'
         "    /* The aliases of a virtual id hold no ':' and no whitespace, as a model's aliases do; and\n"
         '     * a pool on an entry that names a model belongs to a virtual id, not to it. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a], aliases: [\\"x y\\"]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, pool: [a]}\\n"));\n'
         '    /* A pool is a list of ids: not a map, not a nested list, not an empty string. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: {a: 1}}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [[a]]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [\\"\\"]}\\n"));\n'
         '    /* A file of only virtual ids routes among nothing: there is no model in it to boot. */\n'
         '    CHECK(refused("models:\\n  v: {pool: [w]}\\n  w: {pool: [v]}\\n"));\n'
         '    /* A group couples the residency of models; a virtual id has no residency of its own. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a]}\\n"\n'
         '                  "groups:\\n  g: {together: [v, a]}\\n"));\n'
         "    /* Names collide across the kinds in both directions: a virtual id cannot take a model's\n"
         "     * alias for its name, and a model cannot take a virtual id's name for an alias. */\n"
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, aliases: [x]}\\n  x: {pool: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  x: {pool: [a]}\\n  a: {model: /m/a.rad, aliases: [x]}\\n"));\n'
         '}\n'
         '\n',
         '    /* Two virtual ids may pool the same models, in any order each. */\n'
         '    fleet::FleetConfig o;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n"\n'
         '                   "  one: {pool: [a, b]}\\n  two: {pool: [b, a]}\\n", &o), RAD_OK);\n'
         '    CHECK_EQ(o.virtuals.size(), 2u);\n'
         '    /* pool-spill is off unless set, and belongs to a pool alone. */\n'
         '    CHECK_EQ(v.spill, 0);\n'
         '    fleet::FleetConfig sp;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n"\n'
         '                   "  v: {pool: [a, b], pool-spill: 2}\\n", &sp), RAD_OK);\n'
         '    if (!sp.virtuals.empty()) CHECK_EQ(sp.virtuals[0].spill, 2);\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, pool-spill: 2}\\n"));\n'
         '    CHECK(refused("defaults: {pool-spill: 2}\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a], pool-spill: -1}\\n"));\n'
         '}\n'
         '\n'
         'TEST(virtual_ids_that_could_never_route_are_refused) {\n'
         '    /* A pool is a non-empty list of ids. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: []}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: a}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a, a]}\\n"));\n'
         '    /* Members are model ids: not unknown names, not aliases, not other virtual ids. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [nope]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, aliases: [x]}\\n  v: {pool: [x]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a]}\\n  w: {pool: [v]}\\n"));\n'
         '    /* The entry configures no engine of its own. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {model: /m/v.rad, pool: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a], tp: 2}\\n"));\n'
         '    /* An alias may not collide; a pool cannot be a default; group: names residency coupling\n'
         '     * now, not routing -- it is no key of a models: entry. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a], aliases: [a]}\\n"));\n'
         '    CHECK(refused("defaults: {pool: [a]}\\nmodels:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  b: {model: /m/b.rad}\\n  v: {group: [a, b]}\\n"\n'
         '                  "groups:\\n  pair: {exclusive: [a, b]}\\n"));\n'
         "    /* The aliases of a virtual id hold no ':' and no whitespace, as a model's aliases do; and\n"
         '     * a pool on an entry that names a model belongs to a virtual id, not to it. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a], aliases: [\\"x y\\"]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, pool: [a]}\\n"));\n'
         '    /* A pool is a list of ids: not a map, not a nested list, not an empty string. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: {a: 1}}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [[a]]}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [\\"\\"]}\\n"));\n'
         '    /* A file of only virtual ids routes among nothing: there is no model in it to boot. */\n'
         '    CHECK(refused("models:\\n  v: {pool: [w]}\\n  w: {pool: [v]}\\n"));\n'
         '    /* A group couples the residency of models; a virtual id has no residency of its own. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a]}\\n"\n'
         '                  "groups:\\n  g: {together: [v, a]}\\n"));\n'
         "    /* Names collide across the kinds in both directions: a virtual id cannot take a model's\n"
         "     * alias for its name, and a model cannot take a virtual id's name for an alias. */\n"
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, aliases: [x]}\\n  x: {pool: [a]}\\n"));\n'
         '    CHECK(refused("models:\\n  x: {pool: [a]}\\n  a: {model: /m/a.bin, aliases: [x]}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, pool-spill: 2}\\n"));'),
    edit('draft-window-fleet_test-21',
         '    if (plain.virtuals.size() == 1) CHECK(!plain.virtuals[0].balance);\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.rad, cards: [0]}\\n  b: {model: /m/a.rad, cards: [1]}\\n"\n'
         '                   "  v: {pool: [a, b], balance: true, aliases: [w]}\\n", &fc),\n'
         '             RAD_OK);\n',
         '    if (plain.virtuals.size() == 1) CHECK(!plain.virtuals[0].balance);\n'
         '    fleet::FleetConfig fc;\n'
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin, cards: [0]}\\n  b: {model: /m/a.rad, cards: [1]}\\n"\n'
         '                   "  v: {pool: [a, b], balance: true, aliases: [w]}\\n", &fc),\n'
         '             RAD_OK);\n',
         '    CHECK_EQ(yload("models:\\n  a: {model: /m/a.bin, cards: [0]}\\n  b: {model: /m/a.rad, cards: [1]}\\n"'),
    edit('draft-window-fleet_test-22',
         '    }\n'
         '    /* A boolean, beside a pool only: not on a model, not a default. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a], balance: maybe}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, balance: true}\\n"));\n'
         '    CHECK(refused("defaults: {balance: true}\\nmodels:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a]}\\n"));\n'
         '}\n'
         '\n'
         'TEST(preload_controls_startup_loading_per_model_and_via_defaults) {\n'
         '    using P = fleet::ModelEntry::Preload;\n'
         '    {\n'
         '        fleet::FleetConfig fc;\n'
         '        CHECK_EQ(yload("models:\\n  solo: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '        REQUIRE_EQ(fc.models.size(), 1u);\n'
         '        CHECK(fc.models[0].preload == P::Auto);\n',
         '    }\n'
         '    /* A boolean, beside a pool only: not on a model, not a default. */\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a], balance: maybe}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, balance: true}\\n"));\n'
         '    CHECK(refused("defaults: {balance: true}\\nmodels:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a]}\\n"));\n'
         '}\n'
         '\n'
         'TEST(preload_controls_startup_loading_per_model_and_via_defaults) {\n'
         '    using P = fleet::ModelEntry::Preload;\n'
         '    {\n'
         '        fleet::FleetConfig fc;\n'
         '        CHECK_EQ(yload("models:\\n  solo: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '        REQUIRE_EQ(fc.models.size(), 1u);\n'
         '        CHECK(fc.models[0].preload == P::Auto);\n',
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a], balance: maybe}\\n"));'),
    edit('draft-window-fleet_test-23',
         '    {\n'
         '        fleet::FleetConfig fc;\n'
         '        CHECK_EQ(yload("models:\\n  solo: {model: /m/a.rad, preload: false}\\n", &fc), RAD_OK);\n'
         '        REQUIRE_EQ(fc.models.size(), 1u);\n'
         '        CHECK(fc.models[0].preload == P::No);\n',
         '    {\n'
         '        fleet::FleetConfig fc;\n'
         '        CHECK_EQ(yload("models:\\n  solo: {model: /m/a.bin, preload: false}\\n", &fc), RAD_OK);\n'
         '        REQUIRE_EQ(fc.models.size(), 1u);\n'
         '        CHECK(fc.models[0].preload == P::No);\n',
         '        CHECK_EQ(yload("models:\\n  solo: {model: /m/a.bin, preload: false}\\n", &fc), RAD_OK);'),
    edit('draft-window-fleet_test-24',
         '        fleet::FleetConfig fc;\n'
         '        CHECK_EQ(yload("defaults: {preload: false}\\nmodels:\\n"\n'
         '                       "  a: {model: /m/a.rad}\\n"\n'
         '                       "  b: {model: /m/b.rad, preload: true}\\n"\n'
         '                       "  c: {model: /m/c.rad, preload: auto}\\n"\n',
         '        fleet::FleetConfig fc;\n'
         '        CHECK_EQ(yload("defaults: {preload: false}\\nmodels:\\n"\n'
         '                       "  a: {model: /m/a.bin}\\n"\n'
         '                       "  b: {model: /m/b.rad, preload: true}\\n"\n'
         '                       "  c: {model: /m/c.rad, preload: auto}\\n"\n',
         '                       "  a: {model: /m/a.bin}\\n"'),
    edit('draft-window-fleet_test-25',
         '        CHECK(fc.models[3].preloads(4));  /* pin always preloads */\n'
         '    }\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, preload: maybe}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad}\\n  v: {pool: [a], preload: true}\\n"));\n'
         '}\n'
         '\n',
         '        CHECK(fc.models[3].preloads(4));  /* pin always preloads */\n'
         '    }\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, preload: maybe}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin}\\n  v: {pool: [a], preload: true}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, preload: maybe}\\n"));'),
    edit('draft-window-fleet_test-26',
         '        "models:\\n"\n'
         '        "  a:\\n"\n'
         '        "    model: /m/a.rad\\n"\n'
         '        "    park: unload\\n"\n'
         '        "    flex: true\\n"\n',
         '        "models:\\n"\n'
         '        "  a:\\n"\n'
         '        "    model: /m/a.bin\\n"\n'
         '        "    park: unload\\n"\n'
         '        "    flex: true\\n"\n',
         '        "    model: /m/a.bin\\n"'),
    edit('draft-window-fleet_test-27',
         '    CHECK(fc.models[2].park.ram == fleet::ParkSpec::Ram::Allowed);\n'
         '\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, park: bogus}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.rad, flex: maybe}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK(fc.models[2].park.ram == fleet::ParkSpec::Ram::Allowed);\n'
         '\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, park: bogus}\\n"));\n'
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, flex: maybe}\\n"));\n'
         '}\n'
         '\n',
         '    CHECK(refused("models:\\n  a: {model: /m/a.bin, park: bogus}\\n"));'),
    edit('draft-window-fleet_test-28',
         '        "x-b: &b [*a, *a, *a, *a]\\n"\n'
         '        "models:\\n"\n'
         '        "  m: {model: /m/a.rad}\\n"));\n'
         '\n'
         '    /* Deeply nested metadata mapping (> 64 levels) must be refused cleanly without stack overflow. */\n'
         '    std::string deep = "models:\\n  m:\\n    model: /m/a.rad\\n    metadata: ";\n'
         '    for (int i = 0; i < 80; ++i) deep += "{a: ";\n'
         '    deep += "1";\n',
         '        "x-b: &b [*a, *a, *a, *a]\\n"\n'
         '        "models:\\n"\n'
         '        "  m: {model: /m/a.bin}\\n"));\n'
         '\n'
         '    /* Deeply nested metadata mapping (> 64 levels) must be refused cleanly without stack overflow. */\n'
         '    std::string deep = "models:\\n  m:\\n    model: /m/a.bin\\n    metadata: ";\n'
         '    for (int i = 0; i < 80; ++i) deep += "{a: ";\n'
         '    deep += "1";\n',
         '        "  m: {model: /m/a.bin}\\n"));'),
    edit('draft-window-fleet_test-29',
         '\n'
         '    /* Non-finite numeric values like inf / nan must be rejected by Reader::number(). */\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.rad\\n    flex: {kv: {weight: inf}}\\n"));\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.rad\\n    flex: {kv: {weight: nan}}\\n"));\n'
         '\n'
         '    /* flex.experts min-mib > max-mib must be refused even when max-mib is 0. */\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.rad\\n    flex: {experts: {min-mib: 4096, max-mib: 0}}\\n"));\n'
         '\n'
         '    /* Memory budget flags must reject values that would overflow int64_t bytes when shifted. */\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.rad\\n    gpu-memory-mib: 17592186044416\\n"));\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.rad\\n    host-headroom-mib: 17592186044416\\n"));\n'
         '\n'
         '    /* Unquoted YAML integers above LLONG_MAX fall back to double (not string) after strtoll ERANGE. */\n'
         '    rad::fleet::FleetConfig fc_big;\n'
         '    CHECK_EQ(yload("models:\\n  m:\\n    model: /m/a.rad\\n    metadata: {big: 10000000000000000000}\\n", &fc_big), RAD_OK);\n'
         '    REQUIRE_EQ(fc_big.models.size(), (size_t)1);\n'
         '    const rad::Json meta = rad::Json::parse(fc_big.models[0].metadata);\n',
         '\n'
         '    /* Non-finite numeric values like inf / nan must be rejected by Reader::number(). */\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.bin\\n    flex: {kv: {weight: inf}}\\n"));\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.bin\\n    flex: {kv: {weight: nan}}\\n"));\n'
         '\n'
         '    /* flex.experts min-mib > max-mib must be refused even when max-mib is 0. */\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.bin\\n    flex: {experts: {min-mib: 4096, max-mib: 0}}\\n"));\n'
         '\n'
         '    /* Memory budget flags must reject values that would overflow int64_t bytes when shifted. */\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.bin\\n    gpu-memory-mib: 17592186044416\\n"));\n'
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.bin\\n    host-headroom-mib: 17592186044416\\n"));\n'
         '\n'
         '    /* Unquoted YAML integers above LLONG_MAX fall back to double (not string) after strtoll ERANGE. */\n'
         '    rad::fleet::FleetConfig fc_big;\n'
         '    CHECK_EQ(yload("models:\\n  m:\\n    model: /m/a.bin\\n    metadata: {big: 10000000000000000000}\\n", &fc_big), RAD_OK);\n'
         '    REQUIRE_EQ(fc_big.models.size(), (size_t)1);\n'
         '    const rad::Json meta = rad::Json::parse(fc_big.models[0].metadata);\n',
         '    CHECK(refused("models:\\n  m:\\n    model: /m/a.bin\\n    flex: {kv: {weight: inf}}\\n"));'),
    edit('draft-window-fleet_test-30',
         '    {\n'
         '        fleet::FleetConfig one;\n'
         '        REQUIRE_EQ(yload("models:\\n  a: {model: /m/a.rad}\\n", &one), RAD_OK);\n'
         '        CHECK(!one.keep_sweep_buffers.has_value());\n'
         '        CHECK(!one.keep_sweep_buffers_enabled());\n'
         '\n'
         '        fleet::FleetConfig two;\n'
         '        REQUIRE_EQ(yload(\n'
         '            "models:\\n"\n'
         '            "  a: {model: /m/a.rad}\\n"\n'
         '            "  b: {model: /m/b.rad}\\n", &two), RAD_OK);\n'
         '        CHECK(!two.keep_sweep_buffers.has_value());\n',
         '    {\n'
         '        fleet::FleetConfig one;\n'
         '        REQUIRE_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &one), RAD_OK);\n'
         '        CHECK(!one.keep_sweep_buffers.has_value());\n'
         '        CHECK(!one.keep_sweep_buffers_enabled());\n'
         '\n'
         '        fleet::FleetConfig two;\n'
         '        REQUIRE_EQ(yload(\n'
         '            "models:\\n"\n'
         '            "  a: {model: /m/a.bin}\\n"\n'
         '            "  b: {model: /m/b.rad}\\n", &two), RAD_OK);\n'
         '        CHECK(!two.keep_sweep_buffers.has_value());\n',
         '        REQUIRE_EQ(yload("models:\\n  a: {model: /m/a.bin}\\n", &one), RAD_OK);'),
    edit('draft-window-fleet_test-31',
         '            "  keep-sweep-buffers: false\\n"\n'
         '            "models:\\n"\n'
         '            "  a: {model: /m/a.rad}\\n"\n'
         '            "  b: {model: /m/b.rad}\\n", &fc), RAD_OK);\n'
         '        REQUIRE(fc.keep_sweep_buffers.has_value());\n',
         '            "  keep-sweep-buffers: false\\n"\n'
         '            "models:\\n"\n'
         '            "  a: {model: /m/a.bin}\\n"\n'
         '            "  b: {model: /m/b.rad}\\n", &fc), RAD_OK);\n'
         '        REQUIRE(fc.keep_sweep_buffers.has_value());\n',
         '            "  keep-sweep-buffers: false\\n"\n            "models:\\n"\n            "  a: {model: /m/a.bin}\\n"\n            "  b: {model: /m/b.rad}\\n", &fc), RAD_OK);\n        REQUIRE(fc.keep_sweep_buffers.has_value());'),
    edit('draft-window-fleet_test-32',
         '            "  keep-sweep-buffers: true\\n"\n'
         '            "models:\\n"\n'
         '            "  a: {model: /m/a.rad}\\n", &fc), RAD_OK);\n'
         '        REQUIRE(fc.keep_sweep_buffers.has_value());\n'
         '        CHECK(*fc.keep_sweep_buffers);\n'
         '        CHECK(fc.keep_sweep_buffers_enabled());\n'
         '    }\n'
         '\n'
         '    /* Non-boolean value and misplaced key outside memory: are refused. */\n'
         '    CHECK(refused("memory:\\n  keep-sweep-buffers: yes\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '    {\n'
         '        bool bad = false;\n'
         '        const std::string log = stderr_of([&] {\n'
         '            bad = refused("models:\\n  a: {model: /m/a.rad, keep-sweep-buffers: false}\\n");\n'
         '        });\n'
         '        CHECK(bad);\n',
         '            "  keep-sweep-buffers: true\\n"\n'
         '            "models:\\n"\n'
         '            "  a: {model: /m/a.bin}\\n", &fc), RAD_OK);\n'
         '        REQUIRE(fc.keep_sweep_buffers.has_value());\n'
         '        CHECK(*fc.keep_sweep_buffers);\n'
         '        CHECK(fc.keep_sweep_buffers_enabled());\n'
         '    }\n'
         '\n'
         '    /* Non-boolean value and misplaced key outside memory: are refused. */\n'
         '    CHECK(refused("memory:\\n  keep-sweep-buffers: yes\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '    {\n'
         '        bool bad = false;\n'
         '        const std::string log = stderr_of([&] {\n'
         '            bad = refused("models:\\n  a: {model: /m/a.bin, keep-sweep-buffers: false}\\n");\n'
         '        });\n'
         '        CHECK(bad);\n',
         '            "  a: {model: /m/a.bin}\\n", &fc), RAD_OK);'),
    edit('draft-window-fleet_test-33',
         '        bool bad = false;\n'
         '        const std::string log = stderr_of([&] {\n'
         '            bad = refused("server:\\n  keep-sweep-buffers: false\\nmodels:\\n  a: {model: /m/a.rad}\\n");\n'
         '        });\n'
         '        CHECK(bad);\n'
         '        CHECK(has(log, "memory:"));\n'
         '    }\n'
         '    CHECK(refused("scheduler:\\n  keep-sweep-buffers: false\\nmodels:\\n  a: {model: /m/a.rad}\\n"));\n'
         '}\n'
         '\n',
         '        bool bad = false;\n'
         '        const std::string log = stderr_of([&] {\n'
         '            bad = refused("server:\\n  keep-sweep-buffers: false\\nmodels:\\n  a: {model: /m/a.bin}\\n");\n'
         '        });\n'
         '        CHECK(bad);\n'
         '        CHECK(has(log, "memory:"));\n'
         '    }\n'
         '    CHECK(refused("scheduler:\\n  keep-sweep-buffers: false\\nmodels:\\n  a: {model: /m/a.bin}\\n"));\n'
         '}\n'
         '\n',
         '            bad = refused("server:\\n  keep-sweep-buffers: false\\nmodels:\\n  a: {model: /m/a.bin}\\n");'),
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
