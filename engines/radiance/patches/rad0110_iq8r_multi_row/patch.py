"""libr4d: gemm_nt_q_multi at IQ8R's 256-wide scale group.

libr4d's fused int8 multi-linear row (gemm_i8a8_multi_m16) serves only the 128 group. The K-parallel body it launches is
already instantiated at a 256 scale block by the single-linear entry, so this adds the multi entry at that block and a
row for it (group 256, K a multiple of 256, dtype i8a8h), chained like its 128 twin. libr3d-bc registers the same entry.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on neighbouring code of the 128-group multi row; a drift fails closed."

ENTRY = '''extern "C" int r4d_rad_gemm_iq8r_multi(const RadArgs* a, RadStream stream) {
    static const char* const kN[kI8MultiMax]   = { "N0", "N1", "N2", "N3", "N4" };
    static const char* const kSrc[kI8MultiMax] = { "src0", "src1", "src2", "src3", "src4" };
    constexpr uint32_t kWide = 256u;   /* R4D_I8_GROUP_WIDE */
    if (!a || !a->t) return R4D_NO(RAD_E_INVAL);
    if (r4d_geti_or(a, "group", 0) != (long long)kWide) return R4D_NO(RAD_E_SHAPE);
    I8KparSlices S{};
    long long M = -1, K = -1;
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < kI8MultiMax; ++i) {
        const long long Ni = r4d_geti_or(a, kN[i], 0);
        if (Ni <= 0) break;
        const long long src = r4d_geti_or(a, kSrc[i], 0);
        if (src < 0 || src >= QM_NIN) return R4D_NO(RAD_E_SHAPE);
        const int at[5] = { QM_A + 2 * (int)src, QM_A + 2 * (int)src + 1, QM_B + 2 * (int)i,
                            QM_B + 2 * (int)i + 1, QM_Y + (int)i };
        RadTensor t[5];
        for (int k = 0; k < 5; ++k) {
            const RadTensor* x = r4d_opt(a, at[k]);
            if (!x) return R4D_NO(RAD_E_INVAL);
            t[k] = *x;
        }
        RadArgs sub = *a;
        sub.t = t;
        sub.n_t = 5;
        I8GemmOps g;
        const int rc = i8_gemm_ops_checked(&sub, &g);
        if (rc != RAD_OK) return rc;
        if (g.group != (int)kWide) return R4D_NO(RAD_E_SHAPE);
        if (g.N != Ni || g.N % 16 || g.K % (long long)kWide) return R4D_NO(RAD_E_SHAPE);
        if ((M >= 0 && g.M != M) || (K >= 0 && g.K != K)) return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)g.y->data) & 15u) return R4D_NO(RAD_E_ALIGN);
        M = g.M;
        K = g.K;
        S.w[i]  = (const uint8_t*)g.b->data;
        S.ws[i] = (const uint16_t*)g.bscale->data;
        S.a[i]  = (const int8_t*)g.a->data;
        S.as[i] = (const float*)g.ascale->data;
        S.c[i]  = (uint16_t*)g.y->data;
        S.rows[i]  = (uint32_t)g.N;
        S.a_ld[i]  = (uint32_t)g.a_ld;
        S.sa_ld[i] = (uint32_t)g.sa_ld;
        blocks += (uint32_t)(g.N / 16);
        S.end[i] = blocks;
        S.n = i + 1;
    }
    if (S.n == 0) return R4D_NO(RAD_E_SHAPE);
    if (M < 1 || M > 16) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t ngrp = (uint32_t)(K / (long long)kWide);
    int rc = RAD_OK;
    if (ngrp >= 4u) {
        rc = chain ? R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<4u, kWide, 1u, r4dchain>), dim3(blocks), dim3(4u * kWave), 0, S, (uint32_t)K, (uint32_t)M)
                   : R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<4u, kWide, 1u, R4dUnchained>), dim3(blocks), dim3(4u * kWave), 0, S, (uint32_t)K, (uint32_t)M);
    } else if (ngrp >= 2u) {
        rc = chain ? R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<2u, kWide, 1u, r4dchain>), dim3(blocks), dim3(2u * kWave), 0, S, (uint32_t)K, (uint32_t)M)
                   : R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<2u, kWide, 1u, R4dUnchained>), dim3(blocks), dim3(2u * kWave), 0, S, (uint32_t)K, (uint32_t)M);
    } else {
        rc = chain ? R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<1u, kWide, 1u, r4dchain>), dim3(blocks), dim3(1u * kWave), 0, S, (uint32_t)K, (uint32_t)M)
                   : R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<1u, kWide, 1u, R4dUnchained>), dim3(blocks), dim3(1u * kWave), 0, S, (uint32_t)K, (uint32_t)M);
    }
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_SHAPE;
}

'''

PATCHES = (
    FilePatch(
        path="libr4d/r4d_plugin.h",
        description="Declare the group-256 multi entry beside the 128 one.",
        edits=(Edit(
            id="iq8r-multi-decl",
            anchor=r"^int r4d_rad_gemm_i8a8_multi\(const RadArgs\*, RadStream\);$",
            mode="insert_after",
            text="\nint r4d_rad_gemm_iq8r_multi(const RadArgs*, RadStream);",
            guard=r"r4d_rad_gemm_iq8r_multi\(const RadArgs\*, RadStream\)",
            expect_matches=1,
            rationale=RATIONALE,
        ),),
    ),
    FilePatch(
        path="libr4d/r4d_gemm_i8a8.hip",
        description="The multi entry at a 256 scale block.",
        edits=(Edit(
            id="iq8r-multi-entry",
            anchor=r"^extern\s+ int r4d_rad_gemm_i8a8_tiled\(const RadArgs\* a, RadStream s\) \{$",
            mode="insert_before",
            text=ENTRY,
            guard=r"int r4d_rad_gemm_iq8r_multi\(const RadArgs\* a, RadStream stream\)",
            expect_matches=1,
            rationale=RATIONALE,
        ),),
    ),
    FilePatch(
        path="libr4d/r4d_rows.cpp",
        description="The constraint set, the row and its chain promise.",
        edits=(
            Edit(
                id="iq8r-multi-constraints",
                anchor=r"^static const RadConstraint cGemmNtI8A8Tiled\[\] = \{$",
                mode="insert_before",
                text='''static const RadConstraint cGemmNtQMultiIq8r[] = {
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 256), C_DIV("N0", 16), C_EQ("group", R4D_I8_GROUP_WIDE),
    C_IN("dtype", "i8a8h"),
};
''',
                guard=r"cGemmNtQMultiIq8r\[\] = \{",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="iq8r-multi-row",
                anchor=r"^    R4D_PRIO_ONLY, cGemmNtQMultiI8, r4d_rad_gemm_i8a8_multi, nullptr, r4d_rad_layout_i8_multi, r4d_rad_relayout_i8_multi, nullptr, r4d_rad_unrelayout_i8_multi\),$",
                mode="insert_after",
                text='''

ROW_DEV_NOTUNE("gemm_iq8r_multi_m16", "gemm_nt_q_multi", "gemm",
    "up to five gemm_iq8r_nt_m16 K-parallel tiles in one launch, a block a 16-row tile of one slice's weight; each slice's output is that linear's K-parallel bytes at IQ8R's group",
    "M <= 16; K a multiple of 256; each N a multiple of 16; every y 16-byte aligned",
    "gemm_iq8r_nt_m16's: i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
    R4D_PRIO_ONLY, cGemmNtQMultiIq8r, r4d_rad_gemm_iq8r_multi, nullptr, r4d_rad_layout_i8_multi, r4d_rad_relayout_i8_multi, nullptr, r4d_rad_unrelayout_i8_multi),''',
                guard=r"r4d_rad_gemm_iq8r_multi, nullptr",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="iq8r-multi-chain",
                anchor=r"^    static const char\* const kChained\[\] = \{$",
                mode="insert_after",
                text='''
        "gemm_iq8r_multi_m16",''',
                guard=r"^    static const char\* const kChained\[\] = \{\n\s+\"gemm_iq8r_multi_m16\"",
                expect_matches=1,
                rationale=RATIONALE,
            ),
        ),
    ),
)
