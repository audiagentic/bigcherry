"""Int8 K-parallel GEMM launch settings that 2.11.0 changed and that cost decode time.

On gfx1201 only: 2.11.0 forces 8 to 10 waves a SIMD on the one- and two-token-tile and gated rows
(lower counts measured faster), and loads activations non-temporally (a cached load measured faster).
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the exact upstream lines; a drift of either fails closed."

PATCHES = (
    FilePatch(
        path="libr4d/r4d_gemm_i8a8.hip",
        description="Lower wave counts and cached activation loads on gfx1201.",
        edits=(
            Edit(
                id="i8-kpar-waves-gfx1201",
                anchor=r"^    return nt == 1u \? 10u : nt == 2u \? 9u : nt == 3u \? 8u : 7u;$",
                mode="replace",
                text="#if defined(__gfx1201__)\n    return nt == 1u ? 8u : nt == 2u ? 6u : nt == 3u ? 8u : 7u;\n#else\n    return nt == 1u ? 10u : nt == 2u ? 9u : nt == 3u ? 8u : 7u;\n#endif",
                guard=r"return nt == 1u \? 8u : nt == 2u \? 6u : nt == 3u \? 8u : 7u;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="i8-kpar-waves-2x-gfx1201",
                anchor=r"^    return nt == 1u \? 10u : nt == 2u \? 8u : 5u;$",
                mode="replace",
                text="#if defined(__gfx1201__)\n    return nt == 1u ? 6u : nt == 2u ? 6u : 5u;\n#else\n    return nt == 1u ? 10u : nt == 2u ? 8u : 5u;\n#endif",
                guard=r"return nt == 1u \? 6u : nt == 2u \? 6u : 5u;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="i8-kpar-cached-load-v",
                anchor=r"^\s*const r4d_u32x4 v = __builtin_nontemporal_load\(\(const r4d_u32x4\*\)src\);$",
                mode="replace_all",
                text="#if defined(__gfx1201__)\n            const r4d_u32x4 v = *(const r4d_u32x4*)src;\n#else\n            const r4d_u32x4 v = __builtin_nontemporal_load((const r4d_u32x4*)src);\n#endif",
                guard=r"const r4d_u32x4 v = \*\(const r4d_u32x4\*\)src;",
                expect_matches=2,
                rationale=RATIONALE,
            ),
            Edit(
                id="i8-kpar-cached-load-w",
                anchor=r"^\s*const r4d_u32x4 w = __builtin_nontemporal_load\(\(const r4d_u32x4\*\)\(src \+ 16\)\);$",
                mode="replace_all",
                text="#if defined(__gfx1201__)\n            const r4d_u32x4 w = *(const r4d_u32x4*)(src + 16);\n#else\n            const r4d_u32x4 w = __builtin_nontemporal_load((const r4d_u32x4*)(src + 16));\n#endif",
                guard=r"const r4d_u32x4 w = \*\(const r4d_u32x4\*\)\(src \+ 16\);",
                expect_matches=2,
                rationale=RATIONALE,
            ),
        ),
    ),
)
