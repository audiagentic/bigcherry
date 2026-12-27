"""Route observer: the plugin may name a read-only op for a layer the engine does not hand off.

An extension of the remote-MoE plugin ABI (abi/bc_moe_remote.h), beside `layer_needed`: for a layer the plugin
drops from the graph, `route_observer(self, layer)` may return the name of an op the plugin implements. The MoE block
declares it with the layer's geometry, reading the routed expert ids, and issues it once per pass after the router.
The engine knows nothing about what the op counts; a plugin that returns NULL changes nothing.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored at text created by rad0002 (the extension point's own files); a drift fails closed."

PATCHES = (
    FilePatch(
        path="abi/bc_moe_remote.h",
        description="Add the per-layer route observer to the plugin table and its engine-side query.",
        edits=(
            Edit(
                id="route-observer-abi-field",
                anchor=r"^    int \(\*layer_needed\)\(void\* self, int layer\);\n\} BcMoeRemotePlugin;$",
                mode="replace",
                text='''    int (*layer_needed)(void* self, int layer);
    /* Optional, after layer_needed (a table that ends there has none). For a layer the plugin does not retain
     * (layer_needed is 0) the name of a read-only op the plugin provides, which the block declares with params owner,
     * layer, M, top_k, expert_base and n_expert, reading the layer's routed expert ids once per pass; NULL: none. */
    const char* (*route_observer)(void* self, int layer);
} BcMoeRemotePlugin;''',
                guard=r"route_observer\)\(void\* self, int layer\)",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="route-observer-abi-query",
                anchor=r"^int bc_moe_remote_layer_needed\(const BcMoeRemoteGeneration\* g, int layer\);$",
                mode="insert_after",
                text='''
/* Graph-build only: the observer op the plugin names for a layer it does not retain, or NULL. */
const char* bc_moe_remote_route_observer(const BcMoeRemoteGeneration* g, int layer);''',
                guard=r"^const char\* bc_moe_remote_route_observer\(",
                expect_matches=1,
                rationale=RATIONALE,
            ),
        ),
    ),
    FilePatch(
        path="core/place/bc_moe_remote.cpp",
        description="Answer the observer query from the plugin table.",
        edits=(Edit(
            id="route-observer-core",
            anchor=r"^    return g && g->open\(\) && \(!g->vt\.layer_needed \|\| g->vt\.layer_needed\(g->vt\.self, layer\)\);\n\}$",
            mode="insert_after",
            text='''

extern "C" const char* bc_moe_remote_route_observer(const BcMoeRemoteGeneration* g, int layer) {
    if (!g || !g->open() || !g->vt.route_observer || bc_moe_remote_layer_needed(g, layer)) return nullptr;
    return g->vt.route_observer(g->vt.self, layer);
}''',
            guard=r"^    return g->vt\.route_observer\(g->vt\.self, layer\);$",
            expect_matches=1,
            rationale=RATIONALE,
        ),),
    ),
    FilePatch(
        path="arch/common/bc_moe_remote_block.h",
        description="Declare the observer op for a dropped layer and issue it after the router.",
        edits=(
            Edit(
                id="route-observer-member",
                anchor=r"^    rad_op quantize = 0;$",
                mode="insert_after",
                text='''
    /* The plugin's read-only route observer of a layer it does not retain (abi/bc_moe_remote.h), or 0. */
    rad_op observe = 0;''',
                guard=r"^    rad_op observe = 0;$",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="route-observer-declare",
                anchor=r"^        if \(!bc_moe_remote_wanted_upto\(gen, g\.max_tok\) \|\| !bc_moe_remote_layer_needed\(gen, layer\)\) return RAD_OK;\n        const bool native_i8",
                mode="replace",
                text='''        if (bc_moe_remote_wanted_upto(gen, g.max_tok) && !bc_moe_remote_layer_needed(gen, layer)) {
            if (const char* name = bc_moe_remote_route_observer(gen, layer)) {
                observe = RAD_OP(b, name,
                                 RAD_PARAMS(RAD_INT("owner", bc_moe_remote_owner(gen)), RAD_INT("layer", layer),
                                            RAD_RANGE("M", 1, c.rows), RAD_INT("top_k", c.top_k),
                                            RAD_INT("expert_base", c.expert_base), RAD_INT("n_expert", c.n_expert)),
                                 RAD_NOWEIGHTS);
                if (!observe) return RAD_E_INVAL;
                const rad_buf rd[1] = { w.ids };
                rad_op_reads(b, observe, rd, 1);
            }
            return RAD_OK;
        }
        if (!bc_moe_remote_wanted_upto(gen, g.max_tok)) return RAD_OK;
        const bool native_i8''',
                guard=r"if \(const char\* name = bc_moe_remote_route_observer\(gen, layer\)\)",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="route-observer-issue",
                anchor=r"^        if \(!policy\(T\) \|\| bc_moe_remote_mask_only\(gen\)\) return;\n        const auto& c = m\.c;",
                mode="replace",
                text='''        if (observe)
            RAD_ISSUE_N(c_, observe, rows, brow_slice(m.w.ids, r0, rows, m.c.top_k));
        if (!policy(T) || bc_moe_remote_mask_only(gen)) return;
        const auto& c = m.c;''',
                guard=r"^        if \(observe\)\n            RAD_ISSUE_N\(c_, observe,",
                expect_matches=1,
                rationale=RATIONALE,
            ),
        ),
    ),
    FilePatch(
        path="tests/arch_fakes.h",
        description="Architecture fixtures have no plugin, so no observer.",
        edits=(Edit(
            id="route-observer-arch-fake",
            anchor=r"^.* int bc_moe_remote_layer_needed\(const BcMoeRemoteGeneration\*, int\) \{ return 0; \}$",
            mode="insert_after",
            text='''
extern "C" const char* bc_moe_remote_route_observer(const BcMoeRemoteGeneration*, int) { return nullptr; }''',
            guard=r"^.* const char\* bc_moe_remote_route_observer\(const BcMoeRemoteGeneration\*, int\) \{ return nullptr; \}$",
            expect_matches=1,
            rationale=RATIONALE,
        ),),
    ),
)
