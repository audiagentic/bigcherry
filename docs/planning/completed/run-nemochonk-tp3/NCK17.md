---
id: NCK17
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-21T19:09:06.464677+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P1
work: L
---

# Compare asymmetric expert execution C with both TP3 dense layouts

## Description

Measure a third execution architecture after the matched A and B controls. C gives the R9700 the dense, GDP, attention, KV and latent projection work. Both XTX GPUs serve routed experts, with the 6900 XT tested separately as a helper. A placement change inside TP3 cannot establish the performance of an asynchronous design.

## Steps

1. Before implementing C, construct a standalone round-trip test. Send 768-wide latent activations and route metadata, compute selected expert rows, and return weighted latent contributions. Measure 1 and 4 decode rows, verification batches and representative prefill chunks.
2. Compare the current host-staged mailbox with asynchronous signalling and double buffering. Try direct peer transport only on verified working links. Measure all links concurrently. Record actual byte counts, queue waits, synchronization cost and whether independent compute hides transfers.
3. Replay real NCK16 routes with empty, partial and full remote work. Test missing peers, timeouts, cancellation, stale slots and sequence reuse. Verify each contribution exactly once before normalization.
4. Compare measured transport plus exposed compute against the TP3 critical path. If competitive, test an isolated C graph after A and B with identical model, head, BF16 cache, request mix and no drafting. Test the 6900 XT off then on under NCK10.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/radiance/ipc-signal-bench.cpp, helper-combine-bench.hip and helper_trace_split.py. Components moe-remote and serving. Nano latent MoE architecture and TP3 candidate configs.

## Validation

Adapt legacy widths and validate actual message formats. Measure p50 and p95 round-trip latency, overlap, expert skew and R9700 memory at increasing context. Compare latent sums and logits with serial references. Test both decode and prefill under GPU lease.

## Effort & Risk



## Standards



## Acceptance Criteria

Reject C early if the measured lower bound already loses to TP3 at the target workload. Otherwise require verified asynchronous execution, NCK07 quality and matched NCK11 completed-session results before recommending it.

## Notes

Reject C for this deployment. Two XTX workers reached 159.90 aggregate tok/s, 159.20 with combine, 150.63 with the 6900 XT tail. A and B exceeded 350. C retained 102 MiB of host experts without a KV advantage. Reopen for prompt-heavy use if 8.33 to 8.69 s at 32K warrants more testing. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T19:09:06.464677+00:00 (created-by): Created by codex
- 2026-12-22T04:41:42.288326+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:41:53.271271+00:00 (state-transition): State: pending → completed
