# rad0092_selected_load

**Status:** untested
**Plan item:** RUM14

## Summary

Core-owned bounded selected weight materialization reuses the container planner, reader and relayout pool. Shared arithmetic preflight also protects startup and refill; host refill requires explicit clips.

## Outcome

Experimental, state `untested`; no production promotion or GPU qualification. Host tests cover selected output, refusal before commit, real container and sidecar Engine startup/refill, and native W4 materialization. Checkpoint delivery, rollback after startup/refill copying begins, concurrent publication and device completion remain unproved.

## Detail

The caller owns valid exclusively writable destinations and synchronized readiness publication after commit. Cancellation is checked before commit; no cancellation is returned between destination copies. Oversized metadata is conservatively refused before narrow ABI arithmetic.

Exact pinned hunk anchors reject missing or ambiguous source shapes. Complete created-file payload guards enforce idempotence. No production patch is required: rad0002 edits a separate bringup seam and rad0046 edits only provider sources; composition checks cover them. The test list accepts the pinned shape with or without independent rad0091; F1 provider build repair is outside this package. Tests include the supplied 17-scenario mutation runner; scenarios do not imply 17 independent protections. That runner expects a private source directory alongside its build directory.
