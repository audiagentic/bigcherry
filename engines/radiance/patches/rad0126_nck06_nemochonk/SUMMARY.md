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

On one or two engine ranks of the `mistrallarge5` architecture, the common split can stop at expert payload bytes even when it leaves room for the mover's spare slots. For tiered placement, round each rank's static bytes plus its full expert floor up to MiB. Grow weights only if every resulting pool fits beside its existing KV allocation within the original weights, KV and unused bytes, rounded down. Keep claims, unified memory, streamed KV, disk and explicitly capped runs unchanged. A failure on any rank leaves every rank unchanged. An already sufficient rank keeps its allocation. Whole-expert placement on three ranks uses the general rule in rad0144.

Set `kv-cache-tokens` explicitly for this trial. At 262,144 shared tokens the measured TP2 layouts left enough unused memory for all spares. If automatic KV sizing spends that room, the 32 shadow slots per rank can still displace experts. This change never takes capacity back from KV.

The composed-block fixture checks one and two ranks, unchanged KV, an exact fit and a one-byte shortage on the second rank. Both calibrated TP2 layouts had zero expert transfers and passed the paired BF16 check. See docs/evidence/2026-12-23-nck22-matrix/README.md.

### NCK22 single-rank helper capacity

A helper measurement can initially leave few experts on the engine. The reservation must describe what the engine can keep after reassigning experts. Nano rounds the total pool down to whole MiB, preserves the resolved KV pool, then subtracts static weights and the difference between the full expert floor and payload. The resulting byte count can only lower the rank ledger's expert capacity. Apply it only to a single engine rank with helper-owned weights skipped. Shadow, mask-only and ordinary local runs retain their previous calculation.

The composed fixture checks an exact fit, a one-byte rounding boundary, a fully assigned pool and the handoff conditions. For a live check compare the sealed engine reservation with usable slab slots after shadows, and check the mover counters through cold prefill and decode.

### NCK26 paired expert down projection

Pass the global expert count to the sorted MXFP4 down projection only for a single cohort covering the entire local expert range. The shared schema accepts the optional count on both operations. The gfx1100 launcher reuses weights across adjacent rows of the same expert from 76 estimated local routes. A missing count keeps the scalar path. The fused up projection retains its own threshold.

The host fixture checks writers at gaps, odd tails and empty experts. Compare both weight tables against the scalar path before timing. Inspect the declared sorted down operation separately from the fused up operation.
