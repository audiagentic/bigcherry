"""NCK26. Whole experts in heat order within the plugin's existing rank windows."""
import re

from bigcherry.patcher import Edit, FilePatch


def change(key, before, after):
    return Edit(id="order-" + key, mode="replace", anchor=re.escape(before), text=after,
                guard=re.escape(after), expect_matches=1, max_span_lines=before.count("\n") + 1,
                rationale="NCK26: keep the split and move checkpoint sources and replicated router rows together")


def hook(path, *edits):
    return FilePatch(path=path, language="none", description="load-time expert order", edits=edits)


DECLARE = """    if (bc_expert_order_requested()) {
        if (!ctx->expert_split || m.calib_out_dir || !s.n_moe || s.n_sub <= 0 ||
            s.moe.experts <= 0 || (uint64_t)s.n_sub > SIZE_MAX / sizeof(int32_t) / s.moe.experts)
            return RAD_E_INVAL;
        std::vector<int64_t> widths((size_t)s.n_sub);
        for (const auto& block : s.blocks)
            if (block.ffn == 'E') widths.at((size_t)block.ffn_at) = s.moe.experts;
        m.order.resize((size_t)s.n_sub * s.moe.experts);
        if (bc_expert_order(b, meta, ctx, widths.data(), s.n_sub, s.moe.experts, m.order.data()) != 1)
            return RAD_E_INVAL;
    }
"""

HOOKS = """extern "C" bool bc_expert_order_requested();
extern "C" int bc_expert_order(RadBuilder*, const RadModelMeta*, const RadBuildCtx*,
                               const int64_t*, int64_t, int64_t, int32_t*);
"""

PROBE = """        if (j < m.s.n_sub && !m.order.empty()) {
            if (lc.width_split || ls.experts != m.s.moe.experts) return RAD_E_UNSUPPORTED;
            lc.order = m.order.data() + (size_t)j * ls.experts;
        }
"""

ROUTER = """        if (cfg.order) {
            const auto& router = moe.glm_router;
            if (!router.projection || !router.correction || router.correction_vl_w)
                return RAD_E_UNSUPPORTED;
            RAD_ARCH_TRY(rad_weight_row_order(b, router.projection, cfg.order, s.experts));
            RAD_ARCH_TRY(rad_weight_row_order(b, router.correction, cfg.order, s.experts));
        }
"""

INCLUDE = '#include "build/rad_build.h"'
BUILD = 'target_link_libraries(rad_core PUBLIC bc_serving_v2)'
CALL = '    int s = ap->arch_declare(&b, &meta, &ctx);'
TRUNK = '    RAD_ARCH_TRY(probe_trunk(b, m, meta, ctx, world));'
ROW = '        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));'
MODEL_LINE = r'    o += "  \"model\": " + jstr(s.model) + ",\n";'
FAKE = """static bool test_order_enabled = false;
extern "C" bool bc_expert_order_requested() { return test_order_enabled; }
extern "C" int bc_expert_order(RadBuilder*, const RadModelMeta*, const RadBuildCtx*,
                               const int64_t* widths, int64_t layers, int64_t experts, int32_t* labels) {
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < widths[l]; ++e)
            labels[l * experts + e] = (int32_t)(experts - 1 - e);
    return 1;
}
"""
PLUGIN = '#include "../arch/mistrallarge5/mistrallarge5.cpp"'
FILE_TEST = 'TEST(the_file_is_json_written_at_boot_and_replaced_through_a_rename) {'
ROUNDTRIP = """TEST(expert_order_keeps_checkpoint_numbers) {
    const Ids ids = { { { 3, 2 } }, { { 0, 1 } } };
    XsMap m;
    CHECK_OK(xs_map_build(ids, { 4 }, 1, &m));
    const std::string path = radtest::tmp_path("ordered.json");
    XsSnapshot info;
    info.model_digest = "fixture";
    ExpertStats xs;
    CHECK_OK(xs.init(path, m, info));
    issued_all(xs, 2, 0, 0, 10, 10, 10, 10);
    credit_all(xs, ids, 0, 0, { 2, 1, 0, 7 }, 1, 1);
    CHECK_OK(xs.write(true));
    const auto j = Json::parse(read_file(path), nullptr, false);
    REQUIRE(!j.is_discarded());
    CHECK(j.at("counts").at("decode").at(0) == Json({ 2, 1, 0, 7 }));
    CHECK_EQ(j.at("model_digest").get<std::string>(), info.model_digest);
    std::remove(path.c_str());
}

"""
PATCHES = (
    hook("tests/xstats_test.cpp", change("checkpoint", FILE_TEST, ROUNDTRIP + FILE_TEST)),
    hook("tests/mistrallarge5_test.cpp", change("fake", PLUGIN, PLUGIN + "\n" + FAKE)),
    hook("core/place/xstats.h",
         change("digest", "    std::string model, arch, container;", "    std::string model, arch, container, model_digest;")),
    hook("core/place/xstats.cpp",
         change("json", MODEL_LINE, MODEL_LINE + "\n" +
                r'    if (!s.model_digest.empty()) o += "  \"model_digest\": " + jstr(s.model_digest) + ",\n";')),
    hook("core/engine.cpp",
         change("identity", '#include "engine_priv.h"', '#include "engine_priv.h"\n#include "expert_identity.h"'),
         change("record", "    info.container = cfg_.model;", """    info.container = cfg_.model;
    if (file_) info.model_digest = bc::serving::expert_container_identity(file_->base(), file_->size(), file_->header());""")),
    hook("core/CMakeLists.txt", change("enable", BUILD, BUILD + """
target_compile_definitions(rad_core PRIVATE BC_EXPERT_ORDER=1)""")),
    hook("core/build/rad_build.h", change("used", "class Builder : public RadBuilder {\npublic:",
        "class Builder : public RadBuilder {\npublic:\n    bool bc_order_used = false;")),
    hook("core/build/startup.cpp",
         change("extension", INCLUDE, INCLUDE + '\n#include "expert_extension.h"'),
         change("support", CALL, CALL + """
    if (s == RAD_OK && bc_expert_order_requested() && !b.bc_order_used) {
        RAD_ERR("architecture did not accept the requested expert order");
        return RAD_E_UNSUPPORTED;
    }""")),
    hook("arch/mistrallarge5/mistrallarge5.cpp",
         change("api", '#include "rad_block_wide_resid.h"', '#include "rad_block_wide_resid.h"\n' + HOOKS),
         change("storage", "struct Model {", "struct Model {\n    std::vector<int32_t> order;"),
         change("prepare", TRUNK, DECLARE + TRUNK),
         change("layer", "        lc = m.moe_cfg;", "        lc = m.moe_cfg;\n" + PROBE)),
    hook("arch/mistrallarge5/rad_block_latent_moe.h",
         change("config", "        int64_t n_expert = 0, expert_base = 0;",
                "        int64_t n_expert = 0, expert_base = 0;\n        const int32_t* order = nullptr;"),
         change("ids", "        mc.probed_expert = c.expert_base;", """        mc.expert_ids = c.order ? c.order + c.expert_base : nullptr;
        mc.probed_expert = mc.expert_ids ? mc.expert_ids[0] : c.expert_base;"""),
         change("router", ROW, ROW + "\n" + ROUTER)),
)
