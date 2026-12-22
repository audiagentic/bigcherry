---
id: NCK14
order: 0
plan: run-nemochonk-tp3
state: deprecated
created-at: '2026-12-21T18:51:38.915241+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P1
work: L
---

# Implement and qualify two-lane pipelined prefill for NemoChonk TP3

## Description

Use the 27B two-piece prefill schedule as a reference. Establish the NCK13 serial comparison before attributing speed or drift to overlap. Keep the serial fallback.

## Steps

1. Audit pinned qwen35_fp8 row splitting and all-reduce overlap against mistrallarge5. Trace current TP3 dispatch. Distinguish pipeline overlap, MoE branch overlap, chunk size and scheduler interleaving.
2. Prototype opt-in pipelined-prefill with an initial 256-row minimum. Schedule independent compute beside peer reductions using separate scratch and explicit joins. Preserve GDP recurrent ordering, sparse KV and index positions, wide residual dependencies, top-10 routes and collective order on attention-zero ranks. Fall back safely on unsupported steps.
3. Test serial then pipelined at fixed ownership in A then B. Sweep minimum rows and 2048/4096 chunks independently. Exercise partial final pieces, mixed request lengths, cancellation and prefix resume. Keep helpers and MTP off until isolated correctness passes, then verify compatibility.
4. Use the GPU lease for traces and repeated timing. Record per-rank compute, collective wait and measured overlap, peak scratch, usable KV, prompt tokens/s, TTFT, decode throughput and p95 inter-token gaps.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/patches, configs/candidates/nemochonk-tp3-*.yaml, tools/lab/radiance/nck07_trial.py, tools/tests/patch, docs/guides/RADIANCE_EXTENSIONS.md and docs/evidence/.

## Validation

Prove activation on all three ranks with device timelines. Compare matched serial and pipelined logits against each other and TP1 under NCK07 and NCK13. Check cold 8K, 32K, 128K, 262K and 1M fills, retrieval, single and four-stream load, and three paired timing blocks on finalists.

## Effort & Risk



## Standards



## Acceptance Criteria

Publish activation evidence and matched quality, latency, capacity and throughput results for NCK08 and NCK11. Enable only a repeatable gain that preserves numerical gates, completed sessions and decode latency requirements. Document unsupported cases, serial fallback and rollback.

## Notes

At 150/150/212 serial A/B 32K timings 13.813/13.932 s, GDP split 14.181/14.202 and shared split 13.824/13.874. No repeatable gain. Keep pipelining off and revisit only if timelines show independent work hiding reductions. See docs/evidence/2026-12-22-nemochonk/README.md.

Reject the tested split schedules for this deployment. The 32K screen above showed no consistent gain, so there was no qualifying two-lane finalist for extended latency or quality testing. Keep serial prefill. Reopen on measured overlap that shortens the critical path. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T18:51:38.915241+00:00 (created-by): Created by codex
- 2026-12-21T19:08:16.121245+00:00 (state-transition): State: pending → in_progress
- 2026-12-22T04:45:39.821882+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:26:21.613333+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:26:30.425600+00:00 (state-transition): State: in_progress → deprecated
