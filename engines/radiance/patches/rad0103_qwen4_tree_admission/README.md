# ENG12 Qwen4 tree admission — diagnostic only

**Status:** diagnostic, not serving-core, no GPU validation. **Plan:** ENG12.

This package adds an early Qwen4 declaration refusal when `RadBuildCtx::draft_tree` is requested, or a DFlash2 request exceeds the trained chain width. It reads the trained block size from model metadata; it does not introduce a tuning constant or another selector. The default production recipe does not select it. Ordinary supported linear draft depths follow the original Qwen4 code without changing any graph, kernel, buffer, cache group, topology, or expert route.

The engine currently derives `draft_tree` from the architecture's `tree_pays` probe rather than a standalone user tree switch; Qwen4 does not advertise this capability. Therefore the guard is also a forward compatibility safety gate for future tree admission, **not** evidence that a tree can be requested or run today. An oversized requested DFlash2 block is rejected with an explicit tree-specific error where this patch is selected.

Card-free contract: `tools/tests/patch/test_rad0103_qwen4_tree_admission.py` checks pinned-source apply/reapply/refusal and compiles/exercises the exact injected C++ guard with metadata/ctx stubs. The independent prefix oracle lives in `tools/tests/patch/test_eng12_linear_prefix_oracle.py` and proves only harness semantics, not model parity.

Next stage: use the existing shared `rad_block_dflash2.h` selector and `rad_drafter_tree` with branch-aware Qwen4 attention/GDN/convolution/KV/HC/remote-expert evaluation and commit, then validate per-node logits and the accepted committed path against an independent Qwen4 linear-prefix reference. Do not enable tree advertising or route activation until those numerical and state gates pass.
