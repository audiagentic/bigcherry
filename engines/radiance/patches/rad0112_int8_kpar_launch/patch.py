"""Int8 K-parallel GEMM launch settings that 2.11.0 changed and that cost decode time.

On gfx1201 only: 2.11.0 forces 8 to 10 waves a SIMD on the one- and two-token-tile and gated rows
(lower counts measured faster), and loads activations non-temporally (a cached load measured faster).

At the 256 scale group (IQ8R) the three- and four-token-tile rows (33 to 64 tokens) spilled vector registers to scratch.
They take 6 and 5 waves a SIMD, and the group's two 128-K units stay rolled (docs/evidence/2026-12-22-iq8r-kpar-spill-gfx1201).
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
                text="#if defined(__gfx1201__)\n    return nt == 1u ? 8u : nt == 2u ? 6u : nt == 3u ? 6u : 5u;\n#else\n    return nt == 1u ? 10u : nt == 2u ? 9u : nt == 3u ? 8u : 7u;\n#endif",
                guard=r"return nt == 1u \? 8u : nt == 2u \? 6u : nt == 3u \? 6u : 5u;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            # The plain pragma and loop line stay as upstream wrote them under #else: libr3d-bc's gfx11 rule rewrites that pair.
            Edit(
                id="i8-kpar-unroll-gfx1201",
                anchor=r"^#pragma unroll\n        for \(uint32_t h_u = 0; h_u < kUG; \+\+h_u\) \{$",
                mode="replace",
                text="#if defined(__gfx1201__)\n#pragma unroll ((SB == 256u && NT >= 3u) ? 1u : kUG)\n        for (uint32_t h_u = 0; h_u < kUG; ++h_u) {\n#else\n#pragma unroll\n        for (uint32_t h_u = 0; h_u < kUG; ++h_u) {\n#endif",
                guard=r"#pragma unroll \(\(SB == 256u && NT >= 3u\) \? 1u : kUG\)",
                expect_matches=1,
                max_span_lines=2,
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
