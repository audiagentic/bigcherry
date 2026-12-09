# ENG12 — experimental Qwen4 dense tree attention

**Status:** diagnostic
**Plan item:** ENG12

## Summary

In the default-off qwen4-tree-attention experiment, declares the existing shared tree attention operation with native KV geometry and refuses unsupported QSA, KV layouts or missing tree rows. Tree execution still fails before mutating Qwen4 state.

## Outcome

Applies to the pinned source and passes its card-free tests. Not run on a GPU.

## Detail

Records the existing tree attention contract without implying Qwen4 branch-aware verification is production-ready. No environment flag is required. Local diagnostic only; hardware and numerical qualification remain outstanding.

Diagnostic only. Select the default-off experiment qwen4-tree-attention to request the existing AttnGatedQ tree declaration. Qwen4's page4 geometry and KV store are unchanged. QSA, zero-attention ranks, packed layouts, and absent tree operations refuse. No tree step may execute through the Qwen4 trunk; rad0103 admission and an early step refusal remain in force.

The existing shared block consumes spec_parent for masking, and existing scheduler staging separates depth-based rotary positions from row-based KV slots. The existing engine tree_compact path moves accepted KV rows. No new kernel, selector, or cache layout. Native device rows at the pin cover page16/H256/GQA6 BF16 or i8, not Qwen4 page4; the libref tree row is broader. Recording-builder tests are not device row resolution or numerical qualification.

Real-model gate: capture node ids/parents, rotary positions, physical KV slots, per-layer K/V and per-node logits before sampling, plus accepted-path compacted KV and next-token logits. Replay each prefix independently from the same committed state, compare only equal model/cache/precision configurations, and include branch permutations, rejected siblings and mixed batches. No new capture hook until the full tree path can execute safely. QSA, streaming, packed caches, GDN/convolution, HC/PLE, remote experts and rank agreement remain unqualified.
