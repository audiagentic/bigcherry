# Device-owned native weight tables (experiment)

## Summary

An explicit one-time claim transfers native pointer table updates to a device-only, single-stream caller while leaving the allocations and kernel selection in the native context.

## Outcome

Card-backed static-generation fixture and helper-only serving screen passed; see SUMMARY.md and the linked evidence. No production activation or full integrated runtime claim.

## Detail

The patch is an opt-in prerequisite, not the prequeue worker itself. Claim only after a warm step and quiescence; retain the resident weight generation through the last queued completion. Do not combine with host rebinding, direct weights, additional lanes, host-domain work, stagers or live generation turnover. The managed caller is a separate integration gate.
