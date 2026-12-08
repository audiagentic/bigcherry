# ENG12 — experimental Qwen4 dense tree attention

**Status:** diagnostic
**Plan item:** ENG12

## Summary

In the default-off qwen4-tree-attention experiment, declares the existing shared tree attention operation with native KV geometry and refuses unsupported QSA, KV layouts or missing tree rows. Tree execution still fails before mutating Qwen4 state.

## Outcome

Applies to the pinned source and passes its card-free tests. Not run on a GPU.

## Detail

Records the existing tree attention contract without implying Qwen4 branch-aware verification is production-ready. No environment flag is required. Local diagnostic only; hardware and numerical qualification remain outstanding.
