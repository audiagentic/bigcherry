# ENG12 — fail-closed Qwen4 tree admission

**Status:** diagnostic
**Plan item:** ENG12

## Summary

Rejects Qwen4 native tree verification and DFlash2 blocks wider than the trained linear chain at model declaration. Linear decode remains unchanged.

## Outcome

Applies to the pinned source and passes its card-free tests. Not run on a GPU.

## Detail

Tree verification requires proven parent-aware GDN, convolution, KV, hyper-connection state and commit. Local opt-in diagnostic only; no upstream change or GPU validation.

**Status:** diagnostic, not serving-core, no GPU validation. **Plan:** ENG12.

This package adds an early Qwen4 declaration refusal when `RadBuildCtx::draft_tree` is requested, or a DFlash2 request exceeds the trained chain width. It reads the trained block size from model metadata; it does not introduce a tuning constant or another selector. The default production recipe does not select it. Ordinary supported linear draft depths follow the original Qwen4 code without changing any graph, kernel, buffer, cache group, topology, or expert route.

The engine currently derives `draft_tree` from the architecture's `tree_pays` probe rather than a standalone user tree switch; Qwen4 does not advertise this capability. Therefore the guard is also a forward compatibility safety gate for future tree admission, **not** evidence that a tree can be requested or run today. An oversized requested DFlash2 block is rejected with an explicit tree-specific error where this patch is selected.

Card-free contract: the pinned-source admission test checks patch application and compiles the injected guard. No real-model linear-prefix oracle has been implemented.

Next stage: use the existing shared `rad_block_dflash2.h` selector and `rad_drafter_tree` with branch-aware Qwen4 attention/GDN/convolution/KV/HC/remote-expert evaluation and commit, then validate per-node logits and the accepted committed path against an independent Qwen4 linear-prefix reference. Do not enable tree advertising or route activation until those numerical and state gates pass.
