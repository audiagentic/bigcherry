"""Keep the peer barrier on shared cards in both AQL submission paths."""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Anchored on the exact lines; a drift fails closed."


def _line(edit_id, old, new, guard):
    return Edit(id=edit_id, anchor=old, mode="replace", text=new, guard=guard,
                expect_matches=1, max_span_lines=1, rationale=RATIONALE)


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
)
