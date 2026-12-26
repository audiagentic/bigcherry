# rad0145_expert_order

**Status:** untested
**Plan item:** NCK26

## Summary

Balance recorded decode selections across the existing per-card expert counts when loading a model.

## Outcome

Experimental only. Served performance and answer quality remain unmeasured.

## Detail

The managed launcher seals decode counts from a final recording. Each layer assigns its busiest remaining
expert to the least used rank with a free place. Expert sources, router rows and correction bias follow
the same permutation. Recordings keep the original checkpoint IDs. Without a recording, assignment stays unchanged.
