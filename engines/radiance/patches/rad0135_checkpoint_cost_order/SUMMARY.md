# rad0135_checkpoint_cost_order

**Status:** untested
**Plan item:** RSC44

## Summary

A full checkpoint store evicts what costs least to recompute, and keeps idle conversations resumable in the slots running ones do not need.

## Outcome

NemoChonk on three cards, RAM tier on, 48 checkpoint slots: a 36544-token prompt displaced by 40 others returns with 32768 tokens cached,
identical text, in 1.8 s (cold 14.2 s). Without the patch it returns with 0 cached. Card memory unchanged. One run; not a served-traffic test.
