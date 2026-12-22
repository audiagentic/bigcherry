# rad0126_nck06_nemochonk

**Status:** validated
**Plan item:** NCK06

## Summary

Declare uneven GDP, sparse attention, dense rows and whole experts on three Nano ranks.

## Outcome

Serving core. Nano layout A passed the paired NCK07 gate across 16 documents.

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

At short contexts both common pools can reach their ceilings before the
largest local expert footprint fits. The resident probe also considers
the unused part of that common budget. Add byte counts for weights, KV and
unused space before rounding down to MiB. Compare this total with the
original rounded pools so rounding never spends the same byte twice.
The staging ring, queues and headroom remain reserved.

### Small routed projections

The gfx1100 wrapper defines `BC_NCK_DOT` only on the Nano
MXFP4 unit. A token-ordered 768 → 4096 fused up projection or sorted
4096 → 768 down projection may use dot2 for up to 16 tokens at top-10,
with one part, equal expert widths and 32-value activation groups. Chained
dispatches keep their existing kernels. The up path requires UE8M0 and
aligned output. The R9700 and helper wrappers keep their own dispatch.
