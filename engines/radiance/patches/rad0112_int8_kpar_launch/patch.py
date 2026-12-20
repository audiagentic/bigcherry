"""Int8 K-parallel GEMM launch settings that 2.11.0 changed and that cost decode time.

Chaining: upstream's budget drops chaining for every launch of 128 blocks or more; those launches unchained lose more in
AQL barriers than they save, so chain whenever asked, to 64 rows, as 2.10.1 did. On gfx1201 only: 2.11.0 forces 8 to 10 waves a SIMD on the one- and two-token-tile and gated rows
(lower counts measured faster), and loads activations non-temporally (a cached load measured faster).
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the exact upstream lines; a drift of either fails closed."

PATCHES = (
    FilePatch(
        path="libr4d/r4d_gemm_i8a8.hip",
        description="Chain int8 K-parallel launches to 64 rows; lower wave counts and cached activation loads on gfx1201.",
        edits=(
            Edit(
                id="i8-kpar-chain-rule",
                anchor=r"^    const uint32_t max_b = \(lds_bytes > 32768u\) \? \(kI8ChainMaxBlocks / 2u\) : kI8ChainMaxBlocks;\n    return asked && r4d_chain_rows_ok\(M\) && nblk < max_b &&\n           \(uint64_t\)nblk \* wpb < kI8ChainMaxWaves;$",
                mode="replace",
                text="    (void)nblk; (void)wpb; (void)lds_bytes;\n    return asked && M <= 64;",
                guard=r"return asked && M <= 64;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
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
