"""Paired-tile int8 K-parallel GEMM only for launches that would not chain.

The paired kernel has no chained form. Upstream left it unchained because its wave count was over the chain occupancy
bound; with that bound gone (rad0113), an unchained launch puts a barrier on the next dependent one.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="libr4d/r4d_gemm_i8a8.hip",
        description="Take the chained K-parallel kernel when a chain is asked.",
        edits=(
            Edit(
                id="kpar2-unchained-only",
                anchor=r"^        if \(!wide && knt <= 2u && N > 2048 && \(N % 512\) == 0 && ngrp >= 8u &&$",
                mode="replace",
                text="        if (!chain && !wide && knt <= 2u && N > 2048 && (N % 512) == 0 && ngrp >= 8u &&",
                guard=r"if \(!chain && !wide && knt <= 2u",
                expect_matches=1,
                rationale="Anchored on the exact upstream line; a drift fails closed.",
            ),
        ),
    ),
)
