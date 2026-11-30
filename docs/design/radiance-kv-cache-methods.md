# Host KV tier: swappable cache methods

Status: agreed design (2026-12-01). Slice 1 built (the seam and `copy-all`); slice 2 under way: prefix closure and `bounded-writeback` built and tested card-free, GPU qualification not run. Plan: RSC30.

## Why

The tier copies every published entry to host memory and keeps the copy while the entry is also in VRAM. Once all
resident entries are copied, the distinct reusable tokens come to about the host tier's size, so VRAM adds no
capacity, and a tier smaller than the pool can fill with duplicates. The tier cannot drop the copy of an entry that is
still resident, even to make room.

Copying early is still wanted: a clean entry leaves VRAM at once, without waiting for a transfer. The design keeps
early copies but makes them reclaimable.

## Mechanism and method

The **mechanism** exists once and enforces safety: the prefix index, record ownership, pending and doomed jobs, host
slots, rank-wide completion, restore, verification and metrics. A **method** only proposes what to copy and what to
give up. The mechanism checks every proposal against current state and rejects an unsafe one, so a defective method
cannot corrupt the cache. A method gets no pointer to the arena, the transfer engine, the KV manager or a stream.

### Invariants (every method)

1. The union of the VRAM and host representations is prefix-closed: a discoverable entry has all its ancestors in one
   of the two. The mechanism keeps exact parent and child links, taken from the chained hashes at publication.
2. Permanently removing an entry removes its indexed subtree. Logical removal comes before storage is released; a
   record with a transfer outstanding stays doomed until the transfer reports.
3. A host replica is released only while another valid representation remains.
4. An entry leaves VRAM for host only after the copy completed on every rank.
5. Host storage a restore uses stays valid until the restore completed and the VRAM copy is bound.
6. A method cannot exceed host capacity or transfer limits, or reclaim protected entries.
7. Distinct reachable tokens, resumable tokens (bounded by checkpoints) and duplicate bytes are accounted
   separately.

Before slice 2 the engine did not enforce invariant 1: expiry, capacity drops and eviction of an uncopied VRAM entry
left host entries that no lookup could reach (5,319 such states over the ten recorded traces). Slice 2's closure
change makes the prefix index a tree (parent and child links from the chained hashes at publication) and makes
removing an entry for good remove its subtree. A drop the tiers make is recorded under their lock and settled under
the scheduler's lock, after a capacity pass's reports and after a restore's rebinds, so a descendant a restore
brought back is released once, by the cache. A snapshot handed out or reserved when its entry goes stays in its slot
until the step ends or the save lands. An eviction is refused while a descendant is held or read by a live sequence.

### Interface

Two decisions; publication, hits, completions and removals are mechanism bookkeeping, not callbacks. The header is
`engines/radiance/components/kv-cache/cache_method.h`; it holds only what a registered method uses, so slice 2 adds
what `bounded-writeback` needs (the cushion target, the residency of a candidate) with the method.

```cpp
class CacheMethod {
public:
    virtual ~CacheMethod() = default;
    virtual std::string_view name() const = 0;
    virtual void plan_writeback(const WritebackRequest&, WritebackPlan&) = 0;  // copy, retry, hold, host victims
    virtual void plan_reclaim(const ReclaimRequest&, ReclaimPlan&) = 0;        // demotions and evictions, in order
};
```

**Candidates are lazy cursors that the mechanism owns.** A cursor walks one mechanism index (publication order,
host-only entries from the least valuable, VRAM eviction order, loan blockers, stragglers) and yields only eligible
entries, so a method never sees a held, shared or in-flight one. The upkeep the walk needs stays inside the cursor:
removing stale places, moving an entry a running sequence shares to the back and restamping it, and remembering a
loan blocker to ask about again. A method pays only for the entries it asks for. The mechanism rejects a decision
for an entry the cursor did not yield in that request, a second decision for the same entry, and a decision the entry
no longer allows when it is applied, and an answer that is no action.

**What the mechanism holds a write-back plan to.** The waiting cursor yields a record once a request, however often
its key stands in the queue, and no more candidates than the batch. It gives back, in order, whatever it took off the
queue and the mechanism did not start copying or give up, so a method that decides nothing or throws loses nothing;
running out of memory while giving back ends the process rather than leaving a half-taken queue. A retry counts as a
demand for room only where the host has no free slot. Victims are bounded by those demands and the budget, and the
k-th one accepted must be worth strictly less than the k-th demand; with no demand nothing is dropped.

**Calls are serial.** The engine makes every call to a method instance with the scheduler's lock held, so calls come
one at a time and never nested, and a method may keep state without locks. They do not all come from one thread: a
request cancelled on a server thread publishes its prefix and trims the cache, which asks for a reclaim plan there,
so a method keeps no thread-local state. The seam takes the lock for the victim plan, which the tier before it ran
under the tier's mutex alone. A decision is a proposal: a stateful method learns what happened from later requests.
`name()` is read from server threads without the lock and is a constant. `cache_method.h` states the same contract.

**The request says what may be lost.** `ReclaimRequest::may_evict` is set by the mechanism: false where this request
may only demote (a trim with a host tier that can take entries back, the loan's drop of clean entries), true where an
entry may be lost (allocation pressure, loan stragglers). A demotion is accepted only for a candidate marked `clean`.
`entries_needed` is a count, or the named constant `kEveryEligibleEntry` where the request covers all of them.

A method is chosen at start-up by the native key `engine.kv_cache_method` (`--kv-cache-method NAME`) from a compiled
registry; an unknown name fails configuration validation. The name is recorded in the plan record and in
`/sessions`. There is no switching while the server runs. A new method implements the interface, registers, and
passes the shared contract and trace tests.

## The clean cushion

The cushion is how many entries next in line to leave VRAM should already have a host copy. It comes from what the
KV allocator already computes, with no new setting. For each cached paged group g, with B = `buf_blocks(g)` (the
larger of the prefill-chunk floor and the recent shortfall peak), F = immediately free blocks, and P = blocks per
cache entry: `R_g = ceil(max(0, B - F) / P)`; the cushion is `max over g of R_g`, applied to the first R
reclaimable entries in VRAM eviction order. It applies with or without the expert loan. If the host cannot hold it,
protect what fits and report the deficit.

For the 27B three-way tensor-parallel layout with a 2048-token step and no free blocks this is 128 entries, about
96 MiB across the ranks: about 7 ms of parallel transfer at the measured per-card rates (13.2 GiB/s for each
7900 XTX, 6.4 GiB/s for the R9700), not counting the gather, submission or contention. It is an example, not a fixed
size: the shortfall peak can raise it.

A restore that needs more than the cushion uses the exact demand `restore_plan` already computes: clean entries
first, then copies for that demand with the existing bounded flush, then cut or decline the restore as today. It
never destroys another conversation just to fit. The expert loan's blocking entries are explicit reclaim targets of
their own.

## Method `bounded-writeback`

| Copy class | Candidates, in order | Host full |
|---|---|---|
| Into spare room (speculative) | retention order, after cushion candidates | stop; nothing is removed |
| Cushion | VRAM eviction order, cushion members only | release a replica outside the cushion; else drop a strictly lower-value host-only leaf; else record a refusal |
| Explicit reclaim | the requested entries, including loan blockers | as for the cushion; may exceed it only for demand that exists, and the demotion follows |

Retention order: newer `used_ns`, then shallower depth, then the chained hash. Replacing host-only data needs a
strictly better recency or depth; the hash only breaks ties between victims.

It cannot cycle: replicas are exchanged only to cover a cushion or reclaim target, so each exchange shrinks that
deficit; a dropped host-only leaf does not come back by itself. With no new requests, maintenance reaches a fixed
point. A refused candidate is looked at again only when something relevant changes.

On each tick: collect finished transfers; compute the cushion; copy unclean reclaim targets, then unclean cushion
members, using a free slot, else the rules above; with no such target, copy in retention order into free slots only.
On VRAM pressure: demote clean entries first; then copy for the remaining demand through the bounded flush; then
evict low-value entries (allocation), cut or decline (restore), or handle stragglers (loan). After a successful
restore the host slot stays as a revocable replica and no new copy is queued.

Maintenance must run when the host is full. A deferred copy must not look like a refused one to the loan's straggler
handling, which would drop the entry.

### As built (slice 2)

The tier keeps, per record waiting for a copy, one copy disposition (Ready, Deferred, Refused, Revoked; the rest of
the ownership state stays in pending, doomed and the tier) and, for a Bounded method, a retention index of the Ready
and Deferred ones in place of the publication queue. The prefix cache plans (`PrefixCache::plan_copies`, under the
scheduler's lock): it reads the cushion from the allocator's per-group buffer and free blocks, takes the reclaim
targets (the last trim's shortfall and the loan's unclean blockers), walks VRAM eviction order read-only and bounded
(the cushion, then clean entries past it as replicas), and offers the retention index and the host-only leaves through
the tier's walks. Ids are one namespace for the request; nothing leaves an index until a decision is applied, and each
is checked against the state at that moment. An exchange is checked on both sides before either is touched; a host
leaf drop is settled like any other drop. The plan runs only when a record, a slot, residency, a hold, the tree, the
cushion or the demand changed, or spare room meets a waiting copy; what the plan itself changed does not count.
Refusals are asked about again at the next plan after capacity, a victim or a target changed, and until then an
outdated refusal does not make an entry a loan straggler.

Card-free result on the trace workloads (retained entries summed over the ops, bounded-writeback against copy-all,
same trace and host size): on the four engine-faithful pressure workloads +3.5 % (small host), +6.8 % (ample host),
-0.5 % (mid), -2.1 % (loan). On the older traces, whose random `evict_lru` calls lose entries without the pressure
that sets a cushion, from -17 % to +26 %. Duplicate entries fall by 0-18 %. The GPU qualification decides.

## Metrics

`cache_method`, `device_only_tokens`, `host_only_tokens`, `duplicate_bytes`, `reachable_tokens`,
`resumable_tokens`, `cushion_target_entries`, `cushion_clean_entries`, `replica_revocations`,
`host_unique_evictions`, `writeback_bytes`, `restore_bytes`, `flushes`, `flush_ns`. Reuse existing counters where
they already mean the same.

## Build slices

Each slice builds, passes its own card-free tests and ships alone. The methods and their tests are an owned
component (`engines/radiance/components/kv-cache/`); a small managed patch adds the seam in the engine
(`core/mem/kvtier.*`, `core/mem/prefix.*`, the dashboard, native configuration, the engine's CMake files). The engine
compiles the component's files through `BC_KV_CACHE_CMAKE` (`engine.toml` `repo-paths`), and they are part of the
build identity.

**Placement.** The seam is patch `rad0082` in `[experiment.tier-offload]`, after `rad0081`; it is promoted with the
tier patches once slice 2's qualification passes. Until then a production binary has no seam: a configuration that
does not set `engine.kv_cache_method` passes nothing and runs as before, and one that sets it on such a binary is
refused with the engine naming the option it does not know.

1. **Seam, behaviour unchanged.** `cache_method.h`, `registry.cpp`, `copy_all.cpp`, `tests/trace_test.cpp`,
   `tests/contract_test.cpp` (a scripted method asks for everything the mechanism must refuse). Accept
   only if copy order, host victim, refusal and retry behaviour, trim and eviction order, restore decisions, kept
   replicas, and pending, doomed and rank-failure transitions are identical, shown by a differential trace test
   against the pre-seam code, with no second copy of the old behaviour left in the engine. Existing tests pass and an
   unknown method name is refused. The trace fixtures were recorded from Radiance 2.4.1 with `rad0076` and
   `rad0078`-`rad0081`, before the seam, plus `tests/golden/pre-seam-dedup.diff`: the old code gave a key forgotten
   and published again while it waited two copy jobs, which the seam does not.
   `bc_kv_cache_trace_test <dir> --record` writes them. Record them again only where a change of behaviour is
   intended.
2. **`bounded-writeback` and prefix closure.** `bounded_writeback.cpp`, contract and trace tests; a
   read-only accessor for the allocator's per-group buffer target. Tests: copies continue with a full host; a fixed
   point on an unchanged workload; no unique data dropped with a zero deficit; only strictly lower-value host-only
   leaves replaced; a host smaller than the cushion; a restore larger than the cushion; removing an inner ancestor
   removes its subtree and leaves other branches reachable; no unconditional recopy after a replica is released;
   loan stragglers; pending and doomed transfers; a rank failure; a method that returns invalid proposals. The
   harness drives the real mechanism with fake allocation, transfer completion and pinned memory, and reports
   reachable and resumable tokens, duplicate bytes, copy traffic, forced waits and reusable tokens lost. After the
   GPU qualification, `copy-all` is removed; its trace fixtures and results are kept.
3. **Segmented host arena (later).** Pin segments after the server is ready. One 98 GiB allocation takes about 9 s,
   the same as the same memory in chunks, so only deferring it shortens start-up.
4. **Copy-engine transport (later).** The tier copies with compute kernels today. The engine already has a DMA copy
   list that yields to tensor-parallel collectives; adopt it only after a GPU A/B.

## Not claimed yet

That early copying does not disturb inference. A repeated cold-prefill comparison showed no measurable cost of the
tier, but the gather's cost and its coexistence with tensor-parallel collectives are not measured. Slice 2's GPU
qualification measures decode and prefill step times with copies running, flush stalls under pressure, distinct
retained tokens and return time.

Not built: a reuse predictor, a copy-rate controller, new tuning settings, new content fingerprints.
