# rad0084_step_time_histogram

**Status:** untested
**Plan item:** RSC30

## Summary

Step durations by kind: decode-only, mixed (prefill and decode rows) and prefill-only steps are counted apart in
geometric bins of fixed relative width (1%), from 1 us to about 150 s, and reported in `/stats` as
`step_time_histogram` (`{"ratio":1.01,"min_ns":1000,"decode":[[bin,count],...],"mixed":[...],"prefill":[...]}`,
non-empty bins only). Any percentile read from it is within 1% of the true value, whatever the model or card, and two
reads a run apart give that span's distribution: the reuse workload reports decode and mixed step p50/p95/p99 per
phase from it. Until now only totals were reported (step counts and seconds by kind), which give a mean and nothing
about the tail.

## Outcome

Card-free: sched_test checks that every timed step is counted once under its kind, in the bin that holds its
duration. Not run on cards.

## Detail

`StepHistogram` (sched/scheduler.h) is filled in `Scheduler::step_finished`, which already times every step, and has
its own lock: `/stats` reads it through `IScheduler::step_time_histogram` without the scheduler's lock, and the step
thread only takes an uncontended one to add a count. A measurement with its own meaning, so a recorder provider
(BigCherry MRC09) can take it over unchanged.
