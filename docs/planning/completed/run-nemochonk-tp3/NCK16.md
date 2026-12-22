---
id: NCK16
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-21T19:08:38.961734+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P1
work: L
---

# Balance Nano experts by measured work and test selective hot replicas

## Description

Use trace replay to find the slowest rank per layer and phase. Keep the logical routing decision fixed while changing physical placement.

## Steps

1. Extend the NCK13 fixture design with sampled per-layer histograms over full prefill and decode, including late context and four streams. Split calibration and held-out requests. Keep the short numerical capture separate.
2. Build a card-free placement simulator using measured per-device costs by routed row count and direction. Compare static 154/154/204, 164/164/184 and 204/204/104, frequency-based placement, time-weighted placement and capped hot replication. Account for device limits, KV, workspace, transfer cost, demand spikes and phase changes.
3. Score the maximum rank completion time per layer and p95 imbalance. Replay winners with real expert kernels and worker mailbox timings. Exercise replicas, no hits, all hits, skew, duplicate IDs, cancellation and layout changes. Route each logical contribution to precisely one copy.
4. Compare fixed profiles with adaptive updates including migration and warm-up costs. Retain a static fallback and compare 6900 helper off and on separately under NCK10.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/radiance/kbench_route_fixture.py, helper_trace_split.py, tp-profile-split.py, engines/radiance/components/serving/experts.cpp and moe-remote/worker_harness.h.

## Validation

Validate routing counts, weights and reconstructed sums against a serial oracle. Compare predicted and measured per-rank time on unseen requests. Report replica bytes, moves, host misses, queue tails, loss of KV and actual completed sessions.

## Effort & Risk



## Standards



## Acceptance Criteria

Identify the fastest correct placement or retain static ownership. Require a measured benefit after transfer, duplication and migration costs, unchanged logical top-10 and no double-counting. Simulation alone cannot qualify deployment.

## Notes

Retain static 164/164/184 ownership. All 512 experts are covered without replicas and no mover traffic was observed. Reopen if a workload exceeds the resident budget or profiling shows a repeatable rank imbalance. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T19:08:38.961734+00:00 (created-by): Created by codex
- 2026-12-22T07:18:17.207628+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:18:29.610150+00:00 (state-transition): State: pending → completed
