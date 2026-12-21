# rad0126_nck06_nemochonk

**Status:** untested
**Plan item:** NCK06

## Summary

Declare uneven GDP, sparse attention, dense rows and whole experts on three Nano ranks.

## Outcome

Experimental nck06-tp3 only. Hardware validation pending.

## Detail

Keep the existing split for other plugins. See docs/guides/RADIANCE_EXTENSIONS.md for the qualification procedure.

### Capacity on unequal cards

For a three-rank expert-tiered Nano world with two cheaper KV ranks, the
runtime can place all routed experts first and use the remaining room for
a common paged token count. It recomputes each rank from the original
split, its local arena saving and room above the smallest card after
headroom. The common block table limits every rank to the minimum count.
The configured length and slot count cap the target. MiB rounding may add
a few tokens. The previous capacity is a floor.

The override is all-or-nothing. A broker grant, explicit claim or memory
cap, unified memory, disk placement, KV streaming or copyless residency
keeps the existing allocation. A failed probe, an uncovered fixed cost or
a smaller attainable token count does likewise. The engine logs one
`Nano resident rank` line per rank on success. Check the final KV capacity,
all three mover summaries and the measured host transfers after a real fill.

For Nano each share of the 512 routed experts must be even and at least
10. Both the plain and fused MXFP4 launchers check the local expert count
against the global top-k. Every rank validates every share at declaration
so a bad layout cannot leave peers waiting in the first collective.
