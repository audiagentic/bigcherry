# llama.cpp work is paused (2026-12-19)

Owner decision: BigCherry serves with Radiance only (since 2026-12-05). All llama.cpp planning is paused, not completed.

## What this means for old records

- Items in `completed/` that read as live ("stays open", "PENDING", "REOPENED") and items whose notes say "dropped" (MET, FMTP, QFP, QFN) are paused. Their acceptance gates were not met or waived.
- The groups concerned: run-llamacpp-measurement, run-xtx27-prefill, run-hip-autotune, run-hip-collectives, run-gpu-collectives, patching-hip-autotune, patching-hip-collectives, patching-gpu-collectives, patching-fused-kernel-equivalence, patching-nasone-rdna-optimizations, patching-rdna-boost-experiments, patching-r9700-cross-rdna, patching-flash-next-mtp-pipeline, patching-qwen-flash-next, run-qwen-flash-next, amd-llm-review, and the Vulkan provider items (PRVP, TRVP, RRVP, BRVP03).
- `engines/llamacpp/patches` (150 patches) stays unchanged; patches are archived, never deleted or moved.

## How to resume

1. Re-read the item in `completed/` and its closing note.
2. Create a successor item (do not reopen history) against the then-current llama.cpp pin.
3. Re-run the pin gates (`bump-llamacpp` skill) before any claim: old measurements do not carry over.

## What stays live

Radiance work (RUM, RCS, ENG, RAD, RSC and platform items). Where a live item named a llama.cpp or MEN05 gate, it was repointed: quality to RAD08, install health to Gate E.
