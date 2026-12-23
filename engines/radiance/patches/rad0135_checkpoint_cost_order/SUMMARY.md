# rad0135_checkpoint_cost_order

**Status:** untested
**Plan item:** RSC44

## Summary

A full checkpoint store evicts what costs least to recompute, and keeps idle conversations resumable in the slots running ones do not need.

## Outcome

NemoChonk on three cards, RAM tier on, 48 checkpoint slots, build bc6aab181087c5d238ecf4451b089519: a 36544-token prompt displaced by 40
others returns with 32768 tokens cached and identical text in 1.8 s (cold 13.7 s); card memory unchanged, no GPU faults. The shipped engine
returns it with 0 cached. One run; several conversations under served traffic are not yet tested.
