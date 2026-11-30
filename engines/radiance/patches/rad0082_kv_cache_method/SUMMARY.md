# rad0082_kv_cache_method

**Status:** untested
**Plan item:** RSC30

## Summary

The host KV tier's policy becomes a swappable cache method. What to copy to host memory, which host-only entries make
room, and which entries leave VRAM are decisions of a method in BigCherry's component
`engines/radiance/components/kv-cache`; the engine keeps one copy of the mechanism (records, slots, transfers,
completion) and checks every decision. `--kv-cache-method` picks the method; the only one, `copy-all`, is the
behaviour the tier had. An unknown name is refused, and `/sessions` reports the name as `cache_method`.

## Outcome

Untested: not qualified. One start check on cards passed (`docs/evidence/2026-12-01-rsc30-cache-method-seam`).
Behaviour is held by `bc_kv_cache_trace_test`, whose fixtures were recorded from the tier before this patch.

## Detail

- `core/mem/kvtier.cpp` offers the method two lazy cursors (entries waiting for a copy, host-only entries from the
  least valuable); `core/mem/prefix.cpp` offers one per way of leaving VRAM (trim and eviction, the loan's clean
  entries, the loan's stragglers). The old inline policy is removed.
- The engine rejects a decision for an entry its cursor did not yield, a second one for the same entry, a demotion of
  an entry without a landed host copy, and an eviction the request does not allow.
- Every call to a method is made under the scheduler lock. `core/engine.cpp` now takes it for the plan that picks
  host victims too: a request cancelled on a server thread asks the method for a reclaim plan, so that plan could
  otherwise run beside it.
- Prefix closure (slice 2): the cache index is a tree; removing an entry for good (an eviction, expiry, a release, a
  host drop, a failed promotion) removes its subtree, settled outside the tier's lock. The trace fixtures were recorded
  again for it; the earlier ones are kept in `tests/golden-pre-closure`.
- `bounded-writeback` (slice 2): copies planned by the cache against the clean cushion (the allocator's buffer less
  its free blocks), refusals paired with a specific victim (a replica outside the cushion, or a host-only leaf worth
  strictly less), copies into spare room otherwise, most valuable first. Selected with `--kv-cache-method
  bounded-writeback`; `copy-all` stays the default and its behaviour is unchanged.
- The engine compiles the component through `-DBC_KV_CACHE_CMAKE` (`engine.toml` `repo-paths`).
- Design: `docs/design/radiance-kv-cache-methods.md`. Part of `experiment.tier-offload` until the tier patches are
  promoted together.
