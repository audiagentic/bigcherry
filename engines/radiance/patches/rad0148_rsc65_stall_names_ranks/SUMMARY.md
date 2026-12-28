# rad0148_rsc65_stall_names_ranks

**Status:** untested
**Plan item:** RSC65

## Summary

When a step goes quiet, the report now describes each rank thread with its stack, and each card's busy figure.

## Outcome

A rare start hang can be diagnosed from the log of the run it happened in, without attaching a debugger in time.

## Detail

The report listed the waiting thread and the threads inside driver calls. A rank thread that did not reach the step
barrier is in neither list, so the one NemoChonk start hang could not be explained from its log. Rank threads now
register themselves; a report signals each one for its stack, as it already did for the waiting thread. The busy
figure is a separate line, read from the driver's `gpu_busy_percent`, and includes other processes' work. Nothing
runs unless a step has logged nothing for 20 seconds.
