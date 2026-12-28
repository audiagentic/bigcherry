# Host KV tier: swappable cache methods

Status: 2026-12-01. Slice 1 built (the seam and `copy-all`); slice 2 built (prefix closure and the `overlap` method), not
yet qualified on cards. Plan: RSC30.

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
left host entries that no lookup could reach (5,319 such states over the ten recorded traces). Slice 2 makes the prefix
index a tree (parent and child links from the chained hashes at publication), and removing an entry for good removes
its subtree. A drop the tiers make is recorded under their lock and settled under the scheduler's lock, after a capacity
pass's reports and after a restore's rebinds, so a descendant a restore brought back is released once, by the cache; a
failed rebind leaves the same way. An eviction is refused while a descendant it would take along is held by a
waiting request, read by a live sequence, spared by the restore asking for room, or holds a snapshot a pass reads or
writes; a protected entry marks its ancestral path for the rest of the reclaim, so repeated questions cost nothing. The
entry evicted is itself never one a sequence reads or the restore spares; one only held may still go, as before closure
(a hold keeps an entry from the expert loan's drop of clean entries, not from a trim or an eviction). A
snapshot in use when its entry goes is dead: out of lookup's reach at once, never valid again (a later publication of
the key does not revive it), retired when the step ends. GPU blocks a write-back still reads stay allocated until the
copy reports on every rank. `release_session` keeps a protected entry's ancestral path, and a held entry even when it
is only on the host, and counts every removed entry's bytes; `clear()` takes each entry the same way. A removal
allocates what it needs before it changes anything, so running out of memory leaves an entry whole or gone; a drop the
tiers make is recorded without allocating, in room kept for it when the entry was published.

### Interface

Two decisions, and three constant answers an exclusive method gives; publication, hits, completions and removals are
mechanism bookkeeping, not callbacks. The header is `engines/radiance/components/kv-cache/cache_method.h`; it holds only
what a registered method uses.

```cpp
class CacheMethod {
public:
    virtual ~CacheMethod() = default;
    virtual std::string_view name() const = 0;
    virtual void plan_writeback(const WritebackRequest&, WritebackPlan&) = 0;  // copy, retry, hold, host victims
    virtual void plan_reclaim(const ReclaimRequest&, ReclaimPlan&) = 0;        // demotions and evictions, in order
    virtual bool exclusive() const;                                       // the host holds an entry once
    virtual int64_t overlap_target(int64_t reserve_entries) const;        // exclusive: the overlap kept
    virtual bool admits(const EntryValue& incoming, const EntryValue& incumbent) const;  // exclusive: a full host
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

## Method `overlap`

VRAM and host each hold an entry once, except for an **overlap**: the entries next to leave VRAM that already have
their host copy, so they leave at once. The host is therefore the overlap plus a **permanent part** of entries that are
only there, and the tier's capacity adds to VRAM's instead of repeating it.

**Overlap size.** At least the scheduler's reserve, the room admissions are promised (the cache learns it at each reserve
trim). It is the only sizing term; there is no setting.

**Running count.** The mechanism keeps `clean_front`, the number of consecutive entries with a copy from the front of
the VRAM eviction list, and a cursor at the first entry after them. Each change to the list or to a copy updates them in
constant time, so a tick scans nothing.

**Copies.** From the cursor forward, at most the tick's batch, while the host has a free slot. With no slot free and the
overlap short, one host-only entry gives up its place, as long as the permanent part keeps its size. The one that goes is
the lowest ranked eligible host-only leaf. A restore's own demand removes nothing here.

The cache indexes host-only leaves separately from parents. When a first child
arrives or a last child leaves, the node moves between the two indexes.
A recent return ranks above a one-off. Within either group, the least recently
used entry goes first, with deeper entries first at equal times. The cache
skips held entries and those with work in flight. A separate expiration index
moves both leaves and parents back to ordinary priority after one host capacity
of VRAM departures.

**Leaving VRAM.** A clean front entry is demoted at once. At the first entry without a copy, a request that may lose
nothing stops, the engine lands copies for the demand (the bounded flush) and asks again; a request that may lose an
entry takes it. `/sessions` counts both (`front_clean`, `front_unclean`).

**Exclusive.** Host-only entries are ordered by when they left VRAM. A resident entry that is used again, or restored,
keeps its host copy as *surplus* (a copy still being written lands as surplus). Surplus is neither overlap nor history:
it counts in neither target, and holds its slot only until a copy needs one. A copy the front still needs (to the
demand, or else to the overlap) that finds no free slot takes the slot of the latest-used surplus copy of an entry
that leaves VRAM after the one being copied, before any host-only entry is considered; a copy the front does not need
takes none, since each surplus copy given up is copied again when its entry next leaves VRAM. A surplus entry the
front reaches is clean with no copy. Giving the copy up on every use, as this
method first did, copied the same entries again after every reply whenever a slot was free: 5.9 times copy-all's copies
in a carousel trace with the same reuse.

**Copies beside decode.** Tier copies cross the same host link the ranks' exchange uses (no peer-to-peer), and a step
with only decode rows is the one they slow. Under the same scheduler lock as the copy plan, the scheduler says what
the step beside it will carry, from the rules `step()` plans by (`Scheduler::next_step_held`):

- *decode*: a step issued ahead; a running prefill held back by `--prefill-interleave`; or only decoders running with
  no request that could be admitted;
- *prefill*: a running request with prompt rows left (a reply recomputed after a preemption counts), or a prompt with
  nothing running;
- *idle*: nothing running or waiting;
- *unknown*: only decoders run, and a waiting request has a free place that it may or may not get.

Beside *decode* and *unknown* only the copies the front needs go: to the demand, or with an exclusive method to the
overlap; a method that copies on publication (copy-all) copies nothing until a step with prompt rows or an idle tick.
The bounded flush for a request that waits for room is never held back. A copy already on the link when a decoder
starts runs to its end. `/sessions` counts the entries sent to be copied by that answer, and by flushes
(`moved.issued_entries`; under *decode* and *unknown* these are the copies the front needed), and the ticks whose
plan was capped (`moved.paced`: ticks, not entries or bytes saved).

**Admission.** While the permanent part has room, an entry leaving VRAM stays.
After that, a new leaf must beat the lowest ranked eligible leaf to replace it.
A parent with children must stay to preserve the prefix. It takes the eligible
leaf's place even when a cancelled restore stamped a child later. Entries held by
waiting requests stay protected. Refused departures advance the clock too,
so a tier full of returns cannot keep out every newcomer forever.

**Reuse count.** One per cache record. A request counts an entry once, when its admission adopts it and can no longer
give the hit back; a lookup, a refused admission and publishing an indexed entry count nothing. A removed key published
again gains one. Neither counts for what the request itself published before a preemption
(`Request::cache_counted`). Every key
removed for room, an entry's descendants with it, is remembered with its count and the time, the latest as many as the
host holds (that room is taken at start); its return counts too. Counts halve once for every host capacity of
VRAM departures. Removed keys age on the same clock. Ranking uses whether a
return is still protected, so multiple returns do not buy multiple turnovers.

**Rotation limit.** The host carousel used 1,024 device entries, 1,536 host
entries and a 256-entry window. The scheduler held a quarter of device entries
in reserve. A pure rotation fit 32 conversations of 64 entries. The last two
of four cycles gave the following fully reused returns.

| Conversations | Previous overlap | Recent-first overlap | Copy-all |
| --- | ---: | ---: | ---: |
| 26 | 52/52 | 52/52 | 0/52 |
| 32 | 64/64 | 64/64 | 2/64 |
| 35 | 53/70 | 0/70 | 6/70 |
| 40 | 53/80 | 0/80 | 0/80 |
| 48 | 20/96 | 0/96 | 0/96 |

At and below capacity recent-first overlap served all 116 whole returns,
while copy-all served two. Above capacity, the next conversation can be
precisely the one just evicted.
Copy-all can still serve partial prefixes because it refuses a copy that would
cost a more valuable prefix. With 40 conversations of 80 entries and an
intervening competitor after each visit it reused 53,472 tokens but only six
whole returns out of 120. In a separate 40-conversation hot-set workload
with competitors, recent-first overlap reused 102,400 tokens, previous overlap
112,704 and copy-all 105,728. These are synthetic host results.

**Expiry** walks the host-only entries in the order they left VRAM and stops at the first one used since the cutoff, so
an older entry behind it expires a little late.

**The expert loan** drops every clean entry when it borrows, which empties the overlap while the loan lasts.

## Saving at a graceful stop

`--prefix-cache-save` writes host copies only. An exclusive method copies an entry as it nears the end of VRAM, so at a
stop the most recent conversation may have none, while older ones fill the host. The stop therefore ranks every cached
entry with `CacheMethod::saved_before` (newest first, a conversation from its start), keeps as many as the host has
places, releases the other host copies and copies what is missing. With room for everything nothing changes. A method
that is not exclusive copies on publication and is not touched.

## Metrics

`/sessions` has `cache_method` and, under `moved`, `copy_batches`, `copy_ms`, `copy_ms_max`, `copy_bytes` (time from
issuing a batch to every rank landing it), `front_clean` and `front_unclean`, beside the tier's earlier counters.
Not built: `device_only_tokens`, `host_only_tokens`, `duplicate_bytes`, `reachable_tokens`, `resumable_tokens`.

## Build slices

Each slice builds, passes its own card-free tests and ships alone. The methods and their tests are an owned
component (`engines/radiance/components/kv-cache/`); a small managed patch adds the seam in the engine
(`core/mem/kvtier.*`, `core/mem/prefix.*`, the dashboard, native configuration, the engine's CMake files). The engine
compiles the component's files through `BC_KV_CACHE_CMAKE` (`engine.toml` `repo-paths`), and they are part of the
build identity.

**Where the code lives (RUM74).** The `PrefixCache` and `IdleTiers` members the patches add, and the cursors the
methods walk, are defined in the component's `engine/prefix_bc.cpp` and `engine/tier_bc.cpp` and declared in
`engine/prefix_members.inc`, `engine/prefix_entry.inc` and `engine/tier_members.inc`, which `core/mem/prefix.h` and
`core/mem/kvtier.h` include as the last line of the class (or of `PrefixCache::Entry`). The patches `rad0082` and
`rad0083` hold the edits inside upstream's own functions and declarations, and the hook lines.

The policies the cache method decides (`evict_lru`, `trim_sparing` with a spare set, `drop_clean`, `drop_stragglers`,
`clear`, `drop_offdevice`, and the tier's `plan_writeback` and `plan`) are ours as `bc_` members in the same files;
upstream's function keeps its signature and its body, compiled and unused, after a first line that returns to ours
(RUM74 step 3). `origins.toml` names them, so `pin-triage` reports an upstream change to one of those bodies. The host
tier's room list is ours too (`bc_room_`), and upstream's `room_` keeps its type.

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
2. **Prefix closure and `overlap`.** `overlap.cpp`; contract cases for each rule above and for the closure cases;
   the trace sequences run again under `overlap` with the invariants checked after every operation, including the clean
   front. `tests/carousel.cpp` compares the methods with LRU and Belady bounds through the real mechanism (strict
   carousel, zipf and hot-set returns, prompts admitted a step at a time) and `tests/cost_bench.cpp` times the tier's
   step-thread work; both are reports, run by hand. `copy-all` is removed after `overlap` qualifies on cards; its
   trace fixtures and results are kept. The designs tried before `overlap` are on the branch
   `feat/rsc30-bounded-writeback` (head `f1b1479c9`), kept as the record of those experiments and not merged.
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
