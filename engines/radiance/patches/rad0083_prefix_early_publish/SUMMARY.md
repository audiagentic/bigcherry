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
- Counters: `radiance:prefix_cache_early_published_total`, `..._early_admissions_total` (admissions that adopted an
  entry whose publisher still ran) and `..._early_adopted_tokens_total`.

## Detail

`Scheduler::commit` marks each prompt checkpoint a running prefill commits; `Scheduler::publish_committed_prefill`
(called from the engine after `step_finished`) gives `PrefixCache::append_prompt` the request's block tables, the
positions and the entry it indexed last. A request keeps that cursor in `SchedReq` (`early_indexed`, `early_tail`,
`early_gen`) and resets it when a preemption takes it back below; `early_off` ends early publication for it when its
chain changed. Entries a request published early carry `Entry::early_from`, and `note_adopted` counts an adoption of
one as early while that request still runs. Off, none of this runs: the commit marks nothing and the engine makes no
call.

## Outcome

Card-free tests only: the component's contract cases (append mechanics, parent checks, early adoption counts, no
reuse count), mem_test (indexed only up to a committed snapshot on a hybrid cache) and sched_test (a running prefill
publishes up to each committed checkpoint, nothing with the option off). Not run on cards.
