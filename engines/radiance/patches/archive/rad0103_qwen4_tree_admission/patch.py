"""ENG12: fail-closed Qwen4 DFlash2 tree admission. The trunk does not yet verify a tree."""
import re

from bigcherry.patcher import Edit, FilePatch

BEFORE = """static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
"""
AFTER = """static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    /* BC_ENG12_TREE_ADMISSION_BEGIN: tree verification needs parent-aware GDN,
     * convolution, KV and HC commit before this architecture can serve it.
     * Do not declare a tree proposal on the chain-only Qwen4 target. */
    const char* tree_arch = rad_meta_gets(meta, "draft.architectures", "");
    const bool tree_dflash = tree_arch && std::strstr(tree_arch, "DFlash2");
    const long long tree_block = tree_dflash
        ? rad_meta_geti(meta, "draft.dflash_config.block_size", 0) : 0;
    const bool tree_overwide = tree_dflash && ctx->max_spec > 0 &&
                               tree_block > 1 && ctx->max_spec >= tree_block;
    if (ctx->draft_tree || tree_overwide) {
        fprintf(stderr, "radiance: qwen4exp: native tree verification is unsupported "
                        "(requested %d nodes, trained DFlash2 block %lld); "
                        "use the checkpoint's linear draft depth until tree state commit is proven\\n",
                ctx->max_spec, tree_block);
        return RAD_E_UNSUPPORTED;
    }
    /* BC_ENG12_TREE_ADMISSION_END */
"""

PATCHES = (
    FilePatch(
        path="arch/qwen4exp_fp8/qwen4exp_fp8.cpp",
        language="none",
        description="ENG12 refuse unsupported Qwen4 tree verification before declaring mutable state",
        edits=(
            Edit(
                id="eng12-qwen4-tree-refuse",
                anchor=re.escape(BEFORE),
                mode="replace",
                text=AFTER,
                guard=re.escape("BC_ENG12_TREE_ADMISSION_END"),
                expect_matches=1,
                max_span_lines=3,
                rationale="The Qwen4 plugin has no parent/branch-aware trunk verification or commit; explicit tree mode and wider-than-trained blocks must refuse instead of implicitly declaring a chain.",
            ),
        ),
    ),
)
