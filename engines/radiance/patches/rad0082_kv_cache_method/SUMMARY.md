# rad0082_kv_cache_method

**Status:** validated
**Plan item:** RSC30

## Summary

The host KV tier's policy becomes a swappable cache method. What to copy to host memory, which host-only entries make
room, and which entries leave VRAM are decisions of a method in BigCherry's component
`engines/radiance/components/kv-cache`; the engine keeps one copy of the mechanism (records, slots, transfers,
completion) and checks every decision. `--kv-cache-method` picks the method: `overlap` is the default. `copy-all` is the behaviour
the tier had; `overlap` keeps each entry once, in VRAM or on the host, apart from the entries next to leave VRAM. An
unknown name is refused, and `/sessions` reports the name as `cache_method`.

## Outcome

Tested without cards; not qualified on them. One start check on cards passed for the seam
(`docs/evidence/2026-12-01-rsc30-cache-method-seam`); `overlap` has had cost runs on cards, no retention run
(`docs/evidence/2026-12-01-rsc30-overlap`). `copy-all`'s behaviour is held by
`bc_kv_cache_trace_test`, first recorded from the tier before this patch and again where closure changed it.

## Detail

- `core/mem/kvtier.cpp` offers the method two lazy cursors (entries waiting for a copy, host-only entries from the
  least valuable); `core/mem/prefix.cpp` offers one per way of leaving VRAM (trim and eviction, the loan's clean
  entries, the loan's stragglers). The old inline policy is removed.
- The engine rejects a decision for an entry its cursor did not yield, a second one for the same entry, a demotion of
  an entry without a landed host copy, and an eviction the request does not allow.
- Every call to a method is made under the scheduler lock. `core/engine.cpp` now takes it for the plan that picks
  host victims too: a request cancelled on a server thread asks the method for a reclaim plan, so that plan could
  otherwise run beside it.
- Copies beside decode: `Scheduler::next_step_held` answers, under the same lock as the copy plan, whether the step
  beside it is decode-only, carries prompt rows, is idle or cannot be told; decode-only and cannot-tell hold back every
  copy the front does not need. It reads the same prefill predicate and interleave hold as `step()`. `/sessions`
  `moved.issued_entries` counts entries sent to be copied under each answer and by flushes.
- Prefix closure (slice 2): the cache index is a tree; removing an entry for good (an eviction, expiry, a release, a
  host drop, a failed promotion or rebind) removes its subtree, settled outside the tier's lock. Write-back sources stay
  allocated until the copy reports; snapshots in use outlive their removed entry and never come back. The trace
  fixtures were recorded again for it; the earlier ones are kept in `tests/golden-pre-closure`.
  Three were recorded again after a fix: blocks kept for a copy of an entry removed twice while it was out are now all
  returned when it reports.
- `overlap`: the cache keeps the count of copied entries at the front of the eviction list, orders host-only entries by
  when they left VRAM, keeps a used or restored entry's copy as surplus that the next copy short of a slot takes first, and keeps the reuse counts admission uses. The scheduler reports each adoption once, at admission
  (`IPrefixCache::note_adopted`); a request's own publications never count.
  `/sessions` also reports copy batches, their time and bytes, and how often the front entry had its copy.
- The engine compiles the component through `-DBC_KV_CACHE_CMAKE` (`engine.toml` `repo-paths`).
- Design: `docs/design/radiance-kv-cache-methods.md`. Part of `experiment.tier-offload` until the tier patches are
  promoted together.

At a graceful stop with `--prefix-cache-save`, an exclusive method ranks every cached entry
(`CacheMethod::saved_before`), keeps as many as the host has places, releases the other host copies and copies the
missing ones. Card-free: `save_drain` in `components/kv-cache/tests/contract_test.cpp`.

Where the code lives (RUM74): the members this patch and rad0083 add to `PrefixCache` and `IdleTiers` are defined in
`components/kv-cache/engine/prefix_bc.cpp` and `tier_bc.cpp` and declared in that directory's `.inc` files, which
`core/mem/prefix.h` and `core/mem/kvtier.h` include as their classes' last lines. The patch keeps the hook lines and the
edits inside upstream's own functions and declarations.

The policies the cache method decides (`evict_lru`, `trim_sparing` with a spare set, `drop_clean`, `drop_stragglers`,
`clear`, `drop_offdevice`, and the tier's `plan_writeback` and `plan`) are ours as `bc_` members in the same files;
upstream's function keeps its signature and its body, compiled and unused, after a first line that returns to ours
(RUM74 step 3). `origins.toml` names them, so `pin-triage` reports an upstream change to one of those bodies. The
host tier's room list is ours too (`bc_room_`), and upstream's `room_` keeps its type.
