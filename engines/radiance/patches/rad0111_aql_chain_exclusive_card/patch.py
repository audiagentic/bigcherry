"""Chain launches as 2.10.1 did on a card only one engine uses.

2.11.0 orders a chained launch behind a barrier when its blocks or waves exceed a residency budget, or whenever a peer
collective is in flight. On a card no other engine shares, both cost decode time: the budget is dropped, and the peer
rule applies only to a shared card.
"""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the exact upstream lines; a drift of any fails closed."

PATCHES = (
    FilePatch(
        path="core/device/aql.cpp",
        description="Drop the chain residency budget; hold a launch behind a peer collective only on a shared card.",
        edits=(
            Edit(
                id="aql-chain-keep",
                anchor=r"^                        !s->peer_inflight && s->unbarred < kChainUnbarredMax &&\n                        chain_room\(s, p, pkt_blocks, pkt_waves\)\);$",
                mode="replace",
                text="                        !(s->peer_inflight && card_shared(s)) && s->unbarred < kChainUnbarredMax);",
                guard=r"!\(s->peer_inflight && card_shared\(s\)\) && s->unbarred < kChainUnbarredMax\);",
                expect_matches=1,
                rationale=RATIONALE,
            ),
            Edit(
                id="aql-chain-peer-order",
                anchor=r"^        if \(chain && s->peer_inflight\) ordered = true;\n        if \(chain && !ordered && !chain_room\(s, p, pkt_blocks, pkt_waves\)\) ordered = true;$",
                mode="replace",
                text="        if (chain && s->peer_inflight && card_shared(s)) ordered = true;",
                guard=r"if \(chain && s->peer_inflight && card_shared\(s\)\) ordered = true;",
                expect_matches=1,
                rationale=RATIONALE,
            ),
        ),
    ),
)
