"""ENG12: declare the existing dense attention tree path without admitting tree execution."""
import re
from bigcherry.patcher import Edit, FilePatch


def replace(name, before, after, marker):
    return Edit(id=name, anchor=re.escape(before), mode="replace", text=after,
                guard=re.escape(marker), expect_matches=1,
                max_span_lines=before.count("\n") + 1,
                rationale="ENG12 diagnostic declaration; reuse shared attention tree and retain admission refusal.")


BEFORE = """            lay.attn.ar_out_take = lay.hc_mix.ar_take();
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                          false, false, kArNone, lay.hc_mix.op_ar_write != 0));
"""
AFTER = """            lay.attn.ar_out_take = lay.hc_mix.ar_take();
            /* BC_ENG12_ATTN_DECLARE: diagnostic declaration only, not tree admission.
             * Keep the real cache geometry and ordinary store; QSA is not parent-aware. */
            const char* tree_decl = std::getenv("BC_QWEN4_TREE_ATTN_DECLARE");
            const bool tree_attn = tree_decl && !std::strcmp(tree_decl, "1");
            if (tree_attn && (m.qsaw.qk || g.attn_zero || g.max_spec <= 0 ||
                              (!g.kv_dtype || (std::strcmp(g.kv_dtype, "bf16") &&
                              std::strcmp(g.kv_dtype, "i8"))))) {
                fprintf(stderr, "radiance: Qwen4 tree attention declaration requires dense "
                                "resident native KV, nonzero attention and speculation\\n");
                return RAD_E_UNSUPPORTED;
            }
            lay.attn.tree = tree_attn;
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                          false, false, kArNone, lay.hc_mix.op_ar_write != 0));
            if (tree_attn && !lay.attn.op_attn_tree) {
                fprintf(stderr, "radiance: Qwen4 tree attention: no row serves native cache geometry\\n");
                return RAD_E_UNSUPPORTED;
            }
"""
STEP_BEFORE = """static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
"""
STEP_AFTER = """static void step(RadCtx* c, const RadBatch* batch) {
    /* BC_ENG12_ATTN_RUNTIME_REFUSE: no partial-tree trunk may mutate persistent state. */
    if (batch->spec_parent) {
        rad_step_fail(c, "Qwen4 tree verification is not admitted: full commit path unproven");
        return;
    }
    Model& m = g_model[rad_slot(c)];
"""
TEST_ANCHOR = """TEST(qwen4exp_pass_key_reuses_only_proven_uniform_prefill_grids) {
"""
TEST_CODE = """/* BC_ENG12_ATTN_RECORD_TEST: real Qwen4 declaration and shared attention issue path. */
TEST(qwen4exp_eng12_tree_attention_declaration_and_store) {
    struct RestoreEnv {
        const char* old = std::getenv("BC_QWEN4_TREE_ATTN_DECLARE");
        std::string saved = old ? old : "";
        bool present = old != nullptr;
        ~RestoreEnv() {
            if (present) ::setenv("BC_QWEN4_TREE_ATTN_DECLARE", saved.c_str(), 1);
            else ::unsetenv("BC_QWEN4_TREE_ATTN_DECLARE");
        }
    } restore;
    RadModelMeta meta = qwen4exp_meta();
    std::vector<const char*> vals(q4_vals, q4_vals + sizeof(q4_vals)/sizeof(q4_vals[0]));
    for (size_t i = 0; i < vals.size(); ++i)
        if (!std::strcmp(q4_keys[i], "indexer_n_heads")) vals[i] = "0";
    meta.kv_val = vals.data();
    RadBuildCtx build = qwen4exp_ctx(0, 1);
    ::unsetenv("BC_QWEN4_TREE_ATTN_DECLARE");
    RadBuilder baseline;
    REQUIRE_EQ(qwen4exp_fp8::declare(&baseline, &meta, &build), RAD_OK);
    for (const auto& op : baseline.ops) CHECK(op.op != "attn_paged_tree");
    ::setenv("BC_QWEN4_TREE_ATTN_DECLARE", "1", 1);
    RadBuilder missing;
    missing.undeclared.insert("attn_paged_tree");
    CHECK_EQ(qwen4exp_fp8::declare(&missing, &meta, &build), RAD_E_UNSUPPORTED);
    RadModelMeta sparse = qwen4exp_meta();
    RadBuilder unsupported;
    CHECK_EQ(qwen4exp_fp8::declare(&unsupported, &sparse, &build), RAD_E_UNSUPPORTED);
    RadBuilder b;
    b.kv_block = 4;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &build), RAD_OK);
    const auto& model = qwen4exp_fp8::g_model[0];
    auto k = kit(b, {4}, {});
    int32_t parents[] = {-1, 0, 0, 1};
    k->b.spec_parent = parents;
    k->pos[2] = k->pos[1];  /* siblings rotate at the same depth, distinct KV slots */
    k->pos[3] = k->pos[1] + 1;
    RadCtx refused = step_qwen4exp(b, &k->b);
    CHECK(!refused.step_fail.empty());
    CHECK(refused.issues.empty());
    int n_full = 0;
    for (const auto& layer : model.layers) {
        if (!layer.full) continue;
        ++n_full;
        REQUIRE(layer.attn.op_attn_tree != 0);
        const RecOp* tree = b.op_of(layer.attn.op_attn_tree);
        REQUIRE(tree != nullptr);
        CHECK_EQ(pint(tree, "block_size"), 4);
        RadCtx c{};
        c.b = &b;
        c.batch = &k->b;
        layer.attn.step(&c, &k->b);
        size_t store = c.issues.size(), mask = c.issues.size();
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const auto& issue = c.issues[i];
            const auto* op = b.op_of(issue.op);
            if (!op) continue;
            if (op->op == "kv_store") {
                store = i;
                CHECK(issue.opd[2].raw == (void*)k->slot.data());
            } else if (op->op == "qk_norm_rope_gate_kv_store") {
                store = i;
            }
            if (issue.op == layer.attn.op_attn_tree) {
                mask = i;
                REQUIRE_EQ(issue.opd.size(), (size_t)9);
                CHECK(issue.opd[8].raw == (void*)parents);
                CHECK_EQ(issue.opd[8].rows, 4);
            }
        }
        CHECK(store < mask);
        CHECK(mask < c.issues.size());
    }
    CHECK(n_full > 0);
    build.draft_tree = 1;
    RadBuilder forbidden;
    CHECK_EQ(qwen4exp_fp8::declare(&forbidden, &meta, &build), RAD_E_UNSUPPORTED);
}

"""
PATCHES = (
    FilePatch(path="arch/qwen4exp_fp8/qwen4exp_fp8.cpp", language="none",
              description="Qwen4 diagnostic dense tree attention",
              edits=(replace("eng12-tree-attn-declare", BEFORE, AFTER, "BC_ENG12_ATTN_DECLARE"),
                     replace("eng12-tree-attn-runtime-refuse", STEP_BEFORE, STEP_AFTER,
                             "BC_ENG12_ATTN_RUNTIME_REFUSE"))),
    FilePatch(path="tests/arch_test.cpp", language="none",
              description="Recording graph and attention store/parent operands",
              edits=(replace("eng12-tree-attn-record", TEST_ANCHOR, TEST_CODE + TEST_ANCHOR,
                             "BC_ENG12_ATTN_RECORD_TEST"),)),
)
