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

Where the code lives (RUM74): the walk and admission code this patch changes is in the kv-cache component (`engine/prefix_bc.cpp`), so its two changes there sit under `#ifdef BC_KV_RANKED_CUTS`, which this patch defines in `core/mem/kvtier.h`. Its declarations go just before the component's hook lines in `core/mem/kvtier.h` and `core/mem/prefix.h`, and `ranked_leaf` before `PrefixCache::evict_lru` in `core/mem/prefix.cpp`.

The two-return fixture retains two older blocks and all eight newer blocks under both ranking and overlap. It shows no difference between the methods.
