# rad0083_prefix_early_publish

**Status:** untested
**Plan item:** RSC30

## Summary

Early prefix publication, stage 1. With `--prefix-cache-early-publish` (`models.<id>.prefix-cache-early-publish:
true`; off by default), a request still prefilling indexes its prompt's whole entries up to each checkpoint its step
commits, so a request with the same head adopts them before the first one ends. Until now a prompt was indexed only at
its close or preemption.

- Checkpoint-gated: an entry is indexed only up to a committed, valid snapshot at that position, since on a model with
  recurrent state an entry below no snapshot saves no work. A model with no recurrent state publishes at the same
  points (its checkpoints).
- After the step's draft passes (`Scheduler::step_finished`) and before the tier tick, under the scheduler's lock.
- O(new entries): the chain is hashed on from the entry the request indexed last, whose key and generation it keeps;
  one that was removed (with its subtree), demoted or published again ends early publication for that request. An
  existing entry is kept as it is, never rebound.
- VRAM index only: no tier note, host copy, session row or reuse count until the close, whose `insert()` runs as
  before. What a request indexed counts as its own (`Request::cache_counted`).
- A request that closes over a publisher's entries tells the tiers nothing of them: they learn them, once, when the
  publisher ends. A publisher joins only the entries it made, matched by key and generation, so a key removed and
  made again by another publisher stays that one's.
- `append_prompt` makes an entry's list of blocks and does its other allocation before the entry takes its blocks,
  so a failed allocation leaves neither a block it cannot give back nor an empty entry in the index.
- Off the eviction list while the publisher runs (`Entry::unlisted`): lookup and adoption see the entries, but
  eviction, demotion and an exclusive method's copy front never reach them, so a completed request's entries behind
  them are copied as usual. They join the LRU on every end of the publisher: its publication at close or preemption
  (`insert()`), a release without one (cancel, failure), a preemption whether or not it publishes (`end_append`), a
  reset, or their removal with an ancestor. While it runs, pressure eviction also leaves a prefix its entries hang on.
- No end of a publisher can strand an entry off the list. Allocation failure is survivable here: a client's cancel
  reaches the scheduler's close from the HTTP threads, which catch exceptions and go on serving. Each early entry's
  list node is made with it, so joining the LRU moves the node and allocates nothing. The tiers are told afterwards;
  if that runs out of memory it is logged and not thrown on, and an entry they did not learn is an ordinary one
  without a host copy. This covers the join only: what else a close allocates is as before.
- Counters: `radiance:prefix_cache_early_published_total`, `..._early_admissions_total` (admissions that adopted an
  entry whose publisher still ran) and `..._early_adopted_tokens_total`.

## Detail

`Scheduler::commit` marks each prompt checkpoint a running prefill commits; `Scheduler::publish_committed_prefill`
(called from the engine after `step_finished`) gives `PrefixCache::append_prompt` the request's block tables, the
positions and the entry it indexed last. A request keeps that cursor in `SchedReq` (`early_indexed`, `early_tail`,
`early_gen`) and resets it when a preemption takes it back below; `early_off` ends early publication for it when its
chain changed. Entries a request published early carry `Entry::early_from`, and `note_adopted` counts an adoption of
one as early while that request still runs and in the same run (a publication epoch, so entries from before a
preemption no longer count). The block tables are read in place. Off, none of this runs: the commit marks nothing and the engine makes no
call.

## Outcome

Card-free tests only: the component's contract cases (append mechanics, parent checks, early adoption counts, no
reuse count, off the list until every end of the publisher, a completed request copied while one publishes early,
the publication epoch after a preemption, ancestor removal, identity; a follower closing over a running publisher's
head under both methods; a key made again after a cut, with the first publisher cancelled, preempted and closing;
LoRA, control-vector and picture identity through the engine's binding, each of which fails if its key is left out;
two publishers with a host tier too small, under demand, trim and eviction; each allocation of an early append
failing; each allocation of a publisher's cancel, preemption and publishing close failing, after a same-head
follower has closed and beside a second live publisher, with every entry afterwards listed, reclaimable and its
blocks returned; a preemption after that follower closed; a block refused part way through a many-block entry),
mem_test (indexed only up to a committed snapshot on a hybrid cache) and sched_test (a running prefill
publishes up to each committed checkpoint, nothing with the option off). Cost bench (`append`): one checkpoint's
append costs 43-76 us at prompt depths of 4K, 64K and 262K, 256 entries each; it measures the cache's append alone, with one KV group and no checkpoints. The cost of the
scheduler's publication on real geometry is to be read from rad0084's publication bands on cards; prompts of 262K
need a full-size run. Not driven card-free: the scheduler's own admission and preemption loops with early entries
under memory pressure. Per-rank ordering of a follower's read behind the publisher's writes is not shown. Not run on
cards.
