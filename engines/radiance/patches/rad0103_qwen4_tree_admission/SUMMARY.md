# ENG12 — fail-closed Qwen4 tree admission

**Status:** diagnostic
**Plan item:** ENG12

## What it does
Rejects Qwen4 native tree verification and DFlash2 blocks wider than the trained linear chain at model declaration. Linear decode remains unchanged.

## Why
Tree verification requires proven parent-aware GDN, convolution, KV, hyper-connection state and commit.

## Upstream
Local opt-in diagnostic only; no upstream change or GPU validation.
