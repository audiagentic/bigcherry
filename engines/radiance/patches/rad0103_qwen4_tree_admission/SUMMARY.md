# ENG12 — fail-closed Qwen4 tree admission

**Status:** diagnostic
**Plan item:** ENG12

## Summary

Rejects Qwen4 native tree verification and DFlash2 blocks wider than the trained linear chain at model declaration. Linear decode remains unchanged.

## Outcome

Applies to the pinned source and passes its card-free tests. Not run on a GPU.

## Detail

Tree verification requires proven parent-aware GDN, convolution, KV, hyper-connection state and commit. Local opt-in diagnostic only; no upstream change or GPU validation.
