# rad0133_kv_ranked_cuts

**Status:** untested
**Plan item:** RSC44

## Summary

For a cache method that ranks conversations, the host entry given up is the deepest host-only leaf of the conversation the method ranks lowest.

## Outcome

Not measured. No ranking method is registered, so no config can select this path.

## Detail

- One entry goes at a time and only as a leaf, so every conversation keeps a gapless prefix and shared or pinned blocks stay.
- An entry on no conversation's row (published ahead of one, or its row was pruned or loaded from a save) goes first when it is the oldest leaf.
- With nothing removable the arriving entry is dropped and what is held stays.
- A conversation counts as returned when a later turn extends it past what it shares with the others; a lookup hit that never republishes does not count.

The patch declares the ranking interfaces in `core/mem/kvtier.h` and `core/mem/prefix.h`. The kv-cache component implements them in `engine/kvtier.cpp`, `engine/tier_bc.cpp` and `engine/prefix_bc.cpp` under `BC_KV_RANKED_CUTS`.

The two-return fixture retains two older blocks and all eight newer blocks under both ranking and overlap. It shows no difference between the methods.
