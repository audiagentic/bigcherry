# rad0084_step_time_histogram

**Status:** untested
**Plan item:** RSC30

## Summary

Step durations by kind: decode-only, mixed (prefill and decode rows) and prefill-only steps are counted apart in
geometric bins of fixed relative width (1%), from 1 us to about 160 s, with the synchronous tier flushes' durations
beside them, and reported in `/stats` as `step_time_histogram`
(`{"ratio":1.01,"min_ns":1000,"bins":1900,"decode":[[bin,count],...],"mixed":[...],"prefill":[...],"flush":[...]}`,
non-empty bins only). A percentile that falls between the first and the last bin is within 1% of the true value,
whatever the model or card; one in bin 0 (under 1 us) or the last bin is only a bound. Two
reads a run apart give that span's distribution: the reuse workload reports decode and mixed step p50/p95/p99 per
phase from it. Until now only totals were reported (step counts and seconds by kind), which give a mean and nothing
about the tail.

## Outcome

Card-free: sched_test checks that every timed step is counted once under its kind, in the bin that holds its
duration, and a flush under its own. On cards it has run only in a diagnostic A/B of an earlier head of this change;
not qualified, and its cost with the tier off is not measured.

## Detail

`StepHistogram` (sched/scheduler.h) is filled in `Scheduler::step_finished`, which already times every step, and by
`Engine::flush_copies`. Its counters are atomics: no lock is taken, with or without a host tier, and a `/stats` read
never delays the step thread (it may see a step a moment before or after its neighbours). Per step it adds one
logarithm and one atomic increment. A measurement with its own meaning, so a recorder provider (BigCherry MRC09) can
take it over unchanged.
