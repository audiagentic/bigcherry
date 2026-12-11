# rad0080_tier_host_tokens

**Status:** validated
**Plan item:** RSC26

## Summary

The host tier's counters say how many entries moved, not how many of a request's reused tokens came back from host
memory, so the benefit of the RAM offload could not be read from a run. A restore now records the prompt token ranges it
brought back and rebound; the scheduler keeps them with the request (across refused attempts) and, once the request is
admitted, counts the part inside the tokens it reused. GET /sessions shows the total as `moved.restored_tokens` and
each request's share as `cached_host` (a subset of `cached`; the rest of `cached` was VRAM-resident).

The restore plan also stops before the deepest surviving recurrent snapshot (`PrefixCache::probe`; none surviving gives an
empty plan, the host copy stays): on a hybrid model a hit resumes only from a snapshot, so blocks promoted past it were
copied to the card and then recomputed.

## Outcome

Card-free: the scheduler and prefix-cache tests pass in a host build. Not run on cards.

## Detail

`core/mem/prefix.h`/`prefix.cpp` (`restorable_from` returns each entry's block), `core/sched/mem_iface.h`
(`take_restored_runs`, the binding's runs, `restore_plan` passes the blocks), `core/engine.cpp` (`restore_fn` records the
rebound entries as token ranges), `core/sched/scheduler.h`/`scheduler.cpp` (per-request ranges, charged once at
admission against `n_cached`), `core/sched/metrics_common.h` (2.5.0: the prefix counters moved into
`SchedMetricsCommon`, which both schedulers' and the server's `SchedMetrics` inherit, and which
`bridge_metrics` copies whole), `core/server/iface.h`, `core/server/bridges.h` (per-request export),
`core/server/dashboard.cpp` (export), `tests/sched_fakes.h`, `tests/sched_test.cpp`, `tests/mem_test.cpp`.
