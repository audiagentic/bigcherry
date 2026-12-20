"""Int8 K-parallel GEMM launch settings that 2.11.0 changed and that cost decode time.

Chaining: upstream's budget drops chaining for every launch of 128 blocks or more; those launches unchained lose more in
AQL barriers than they save, so chain whenever asked, to 64 rows, as 2.10.1 did. Waves: on gfx1201 the single-token-tile
row at a scale block over 128 is forced to 10 waves a SIMD; 4 to 8 all measured faster than 10, 8 fastest.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the exact upstream lines; a drift of either fails closed."

PATCHES = (
    FilePatch(
        path="libr4d/r4d_gemm_i8a8.hip",
        description="Chain int8 K-parallel launches to 64 rows; 8 waves for the NT=1 wide-block row on gfx1201.",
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
                text="#if defined(__gfx1201__)\n    return nt == 1u ? 8u : nt == 2u ? 9u : nt == 3u ? 8u : 7u;\n#else\n    return nt == 1u ? 10u : nt == 2u ? 9u : nt == 3u ? 8u : 7u;\n#endif",
                guard=r"return nt == 1u \? 8u : nt == 2u \? 9u : nt == 3u \? 8u : 7u;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
        ),
    ),
)
