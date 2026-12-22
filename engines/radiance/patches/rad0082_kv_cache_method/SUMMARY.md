# rad0082_kv_cache_method

**Status:** validated
**Plan item:** RSC30

## Summary

The host KV tier's policy becomes a swappable cache method. What to copy to host memory, which host-only entries make
room, and which entries leave VRAM are decisions of a method in BigCherry's component
`engines/radiance/components/kv-cache`; the engine keeps one copy of the mechanism (records, slots, transfers,
completion) and checks every decision. `--kv-cache-method` picks the method: `copy-all` (the default) is the behaviour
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

At a graceful stop with `--prefix-cache-save`, an exclusive method first copies what lives only in VRAM, the most
recently used first; with the host full, the oldest host-only entries give up their slots, and what still does not fit
is not saved (the oldest in VRAM). Card-free: `save_drain` in `components/kv-cache/tests/contract_test.cpp`.
