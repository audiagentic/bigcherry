# rad0073: a running request's KV growth keeps its error (RSC18)

**Status:** validated
**Plan item:** RSC18

## Summary

When a running request asks for more KV, the scheduler treated any refusal as a full pool: it evicted cached prefixes,
preempted the newest request and, when nothing was left, failed the request as KV exhausted. `KVManager::ensure` also
returns the error of the loan recall from the expert slab (a device error where the cache lends), which was lost that
way. Now only `RAD_E_FULL` is pressure. Any other status fails that request with that status and takes nothing from the
cache or from another request, as admission already does. The success path and the full-pool path are unchanged.

## Outcome

Card-free scheduler case and same-day flashnext-4gpu pairs: docs/evidence/2026-11-29-rsc18-growth-error.

## Detail

One anchored edit at the head of the running loop in `core/sched/scheduler.cpp`. Four other callers of `ensure_from`
(a held-back prefill chunk growing, a step issued ahead, and two drafter sites) still skip their optional work on any
negative status; the next step's running-loop growth then sees the error if it persists.

Host test (RSC20, `tests/sched_test.cpp`): a device error from each KV growth call in turn, as a failed expert-loan recall would give, fails at most the request that asked and harms no other (a step issued ahead, a serial head, a block drafter). The host gate runs it.
