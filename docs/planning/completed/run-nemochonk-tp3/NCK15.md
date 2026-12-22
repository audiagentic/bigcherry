---
id: NCK15
order: 0
plan: run-nemochonk-tp3
state: deprecated
created-at: '2026-12-21T19:08:27.347242+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P1
work: L
---

# Screen layer-major multi-chunk expert prefill against the serial Nano path

## Description

Test whether batching routed rows across chunks improves XTX utilization with the model already resident. Evaluate independently of NCK14 communication overlap, then combine only winning schedules.

## Steps

1. Freeze a serial BF16 NCK13 reference with helpers and drafts disabled. Capture one real early, middle and late MoE block, including routed latent inputs, scales, top-10 IDs and weights. Preserve token order and chunk boundaries. Use signed synthetic inputs to cover empty experts, skew and partial tiles.
2. In a standalone HIP replay, compare one chunk at a time with groups of 2, 4 and 8 at 2048 and 4096 tokens per chunk. Keep total tokens and assignments equal. Time sort, gather, fused up, down, weighted combine and scatter, including temporary storage and any repacking.
3. Replay a short multi-block slice in a private architecture copy. Respect causal attention, GDP recurrence, sparse index positions and request boundaries. Check partial final chunks, cancellation and slot restoration. Cross serial and grouped processing with NCK14 off and on.
4. Promote only a useful schedule to NCK11, A then B. Report why smaller groups win if larger ones lose residency or overlap.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/radiance/nck03_mxfp4.hip, expert_layout_ab.py and kbench_step.py as starting points. Candidate Nano architecture and grouped MXFP4 paths. See the plan index lab matrix.

## Validation

Use captured routes and libref where supported. Check negative clamp, one contribution per route, matching outputs and cache state. Compare whole-chain wall time, expert padding, device occupancy, scratch and remaining KV. Measure warmed paired blocks under GPU lease.

## Effort & Risk



## Standards



## Acceptance Criteria

Publish a supported group size or a measured rejection. Require correctness, repeatable whole-chain gain and no loss of qualified sessions before recommending a full run. Enforce NCK07 and NCK13 on finalists.

## Notes

Deferred for this profile. Reopen if whole-chain profiling shows grouped experts can recover time after the serial and split 32K results. No supported group size is claimed. See docs/evidence/2026-12-22-nemochonk/README.md.

Drop grouped prefill from the chosen deployment. The smaller split trials did not shorten the critical path. Reopen only if a complete expert-block profile justifies grouping. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T19:08:27.347242+00:00 (created-by): Created by codex
- 2026-12-22T07:18:45.773129+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:23:35.709847+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:23:44.977067+00:00 (state-transition): State: pending → deprecated
