"""The fused q/k/v (gemm_nt_q_multi) projection for IQ8R's 256-wide scale group.

The attention blocks fuse a layer's q (or q|gate), k and v int8 projections into one K-parallel launch, but only where
the activation pair's scale group is 128 (`RAD_SCALE_GROUP`) and the op is declared with group 128. IQ8R weights and
their activation pair use group 256 (`RAD_I8_GROUP_WIDE`), so IQ8R layers issued three launches. The guards now take the
pair's own group (128 or 256) and the op names it; a library without a row for that group (none resolves) leaves the three
projections declared as before.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the guard or the op parameter itself; a drift of the line fails closed."

PATCHES = (
    FilePatch(
        path="arch/common/rad_block_attn_gated_q.h",
        description="Fuse q|gate, k and v at the activation pair's group (128 or 256) and name it in the op.",
        edits=(
            Edit(
                id="qkv-multi-attn-guard",
                anchor=r"^        w\.h\.g8 == RAD_SCALE_GROUP && \(g\.n_embd % RAD_SCALE_GROUP\) == 0 &&$",
                mode="replace",
                text="        (w.h.g8 == RAD_SCALE_GROUP || w.h.g8 == RAD_I8_GROUP_WIDE) && (g.n_embd % w.h.g8) == 0 &&",
                guard=r"w\.h\.g8 == RAD_I8_GROUP_WIDE",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="qkv-multi-attn-group-param",
                anchor=r"RAD_INT\(\s+, RAD_SCALE_GROUP\), RAD_STR\(",
                mode="replace",
                text='RAD_INT("group", w.h.g8), RAD_STR(',
                guard=r"RAD_INT\(\s+, w\.h\.g8\)",
                expect_matches=1,
                rationale=RATIONALE,
            ),
        ),
    ),
    FilePatch(
        path="arch/common/rad_block_dflash2.h",
        description="The drafter's k/v and q/k/v fusions at the activation pair's group.",
        edits=(
            Edit(
                id="qkv-multi-dflash-ok",
                anchor=r"^    const bool multi_ok = cfg\.act_i8 && cfg\.act_g8 == RAD_SCALE_GROUP &&$",
                mode="replace",
                text="    const bool multi_ok = cfg.act_i8 && (cfg.act_g8 == RAD_SCALE_GROUP || cfg.act_g8 == RAD_I8_GROUP_WIDE) &&",
                guard=r"cfg\.act_g8 == RAD_I8_GROUP_WIDE\) &&",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="qkv-multi-dflash-embd",
                anchor=r"^                          \(g\.n_embd % RAD_SCALE_GROUP\) == 0 && \(kvd % 16\) == 0 &&$",
                mode="replace",
                text="                          (g.n_embd % cfg.act_g8) == 0 && (kvd % 16) == 0 &&",
                guard=r"\(g\.n_embd % cfg\.act_g8\) == 0 && \(kvd % 16\) == 0",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="qkv-multi-dflash-kv-groups",
                anchor=r"^            w_k\[i\]\.g8 == RAD_SCALE_GROUP && w_v\[i\]\.g8 == RAD_SCALE_GROUP &&$",
                mode="replace",
                text="            w_k[i].g8 == cfg.act_g8 && w_v[i].g8 == cfg.act_g8 &&",
                guard=r"w_k\[i\]\.g8 == cfg\.act_g8 && w_v\[i\]\.g8 == cfg\.act_g8",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="qkv-multi-dflash-qkv-groups",
                anchor=r"^            w_q\[i\]\.g8 == RAD_SCALE_GROUP && w_k\[i\]\.g8 == RAD_SCALE_GROUP &&\n            w_v\[i\]\.g8 == RAD_SCALE_GROUP &&$",
                mode="replace",
                text="            w_q[i].g8 == cfg.act_g8 && w_k[i].g8 == cfg.act_g8 &&\n            w_v[i].g8 == cfg.act_g8 &&",
                guard=r"w_q\[i\]\.g8 == cfg\.act_g8 && w_k\[i\]\.g8 == cfg\.act_g8",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="qkv-multi-dflash-group-param",
                anchor=r"RAD_INT\(\s+, RAD_SCALE_GROUP\), RAD_STR\(",
                mode="replace_all",
                text='RAD_INT("group", cfg.act_g8), RAD_STR(',
                guard=r"RAD_INT\(\s+, cfg\.act_g8\)",
                expect_matches=2,
                rationale=RATIONALE,
            ),
        ),
    ),
)
