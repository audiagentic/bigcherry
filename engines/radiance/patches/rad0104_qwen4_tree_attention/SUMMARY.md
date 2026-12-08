# ENG12 — experimental Qwen4 dense tree attention

**Status:** diagnostic
**Plan item:** ENG12

## What it does
In the default-off qwen4-tree-attention experiment, declares the existing shared tree attention operation with native KV geometry and refuses unsupported QSA, KV layouts or missing tree rows. Tree execution still fails before mutating Qwen4 state.

## Why
Records the existing tree attention contract without implying Qwen4 branch-aware verification is production-ready. No environment flag is required.

## Upstream
Local diagnostic only; hardware and numerical qualification remain outstanding.
