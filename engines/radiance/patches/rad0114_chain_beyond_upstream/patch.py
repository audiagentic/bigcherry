"""Chaining that upstream's pull request 1486 does not cover, applied on top of rad0113.

The barrier behind a peer collective is kept only on a card more than one engine uses, and the two output heads our
models launch lose the same occupancy bound upstream dropped elsewhere. Drop each part once a release covers it or a
measurement shows no gain.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the exact lines; a drift fails closed."


def _line(edit_id, old, new, guard, count=1):
    return Edit(id=edit_id, anchor=old, mode="replace" if count == 1 else "replace_all", text=new, guard=guard,
                expect_matches=count, rationale=RATIONALE)


PATCHES = (
    FilePatch(
        path="core/device/aql.cpp",
        description="Hold a chained launch behind a peer collective only on a shared card.",
        edits=(
            _line("aql-peer-keep", r"!s->peer_inflight && s->unbarred < kChainUnbarredMax\);$",
                  "!(s->peer_inflight && card_shared(s)) && s->unbarred < kChainUnbarredMax);",
                  r"!\(s->peer_inflight && card_shared\(s\)\) && s->unbarred"),
            _line("aql-peer-order", r"^        if \(chain && s->peer_inflight\) ordered = true;$",
                  "        if (chain && s->peer_inflight && card_shared(s)) ordered = true;",
                  r"s->peer_inflight && card_shared\(s\)\) ordered = true;"),
        ),
    ),
    FilePatch(
        path="libr4d/r4d_logits_gemm_i8.hip",
        description="Chain the int8 output head whenever asked.",
        edits=(
            _line("head-i8-chain",
                  r"const bool ch_run = chain && raw_b \* \(uint32_t\)kDenseWaves <= 384u && raw_b <= 128u;$",
                  "const bool ch_run = chain;", r"const bool ch_run = chain;$", count=2),
        ),
    ),
    FilePatch(
        path="libr4d/r4d_gemm_w2a8_nt.hip",
        description="Chain the 2-bit draft head whenever asked.",
        edits=(
            _line("head-w2a8-chain",
                  r"const bool do_chain = chain && \(uint64_t\)gx_raw \* gy <= \(smem > 32768u \? 64u : 128u\) &&\n                        \(uint64_t\)gx_raw \* gy \* wpb <= 384u;$",
                  "const bool do_chain = chain;", r"const bool do_chain = chain;$"),
        ),
    ),
)
