# rad0126_nck06_nemochonk

**Status:** validated
**Plan item:** NCK06

## Summary

Declare uneven GDP, sparse attention, dense rows and whole experts on three Nano ranks.

## Outcome

Serving core. Nano layout A passed the paired NCK07 gate across 16 documents.

## Detail

Keep the existing split for other plugins. See docs/guides/RADIANCE_EXTENSIONS.md for the qualification procedure.

### NCK22 symmetric expert pools

On one or two engine ranks of the `mistrallarge5` architecture, the common split can stop at expert payload bytes even when it leaves room for the mover's spare slots. For tiered placement, round each rank's static bytes plus its full expert floor up to MiB. Grow weights only if every resulting pool fits beside its existing KV allocation within the original weights, KV and unused bytes, rounded down. Keep claims, unified memory, streamed KV, disk and explicitly capped runs unchanged. A failure on any rank leaves every rank unchanged. An already sufficient rank keeps its allocation. TP3 still uses its separate ownership calculation.

Set `kv-cache-tokens` explicitly for this trial. At 262,144 shared tokens the measured TP2 layouts left enough unused memory for all spares. If automatic KV sizing spends that room, the 32 shadow slots per rank can still displace experts. This change never takes capacity back from KV.

The composed-block fixture checks one and two ranks, unchanged KV, an exact fit and a one-byte shortage on the second rank. Both calibrated TP2 layouts had zero expert transfers and passed the paired BF16 check. See docs/evidence/2026-12-23-nck22-matrix/README.md.
