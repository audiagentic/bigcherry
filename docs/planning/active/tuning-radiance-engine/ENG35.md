---
id: ENG35
order: 42
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-30T21:37:39.839692+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# 6. Add the 6900 XT and balance the expert pools

## Description

After ENG34. Add gfx1030 as an integrated expert-only device. Compare with the same machine leaving that card idle and with standalone helpers. Keep the R9700 available as a dense rank. Test the owner's strict and spare-memory variants separately.

## Steps

1. [ ] Qualify IQ8R, grouped prompt kernels and short decode kernels against scalar or libref results for each device and shape. Confirm device selection and activation with no reference fallback. Sweep lane boundaries, odd experts, strides, scales, empty work and very hot routes. Preserve per-card kernel tuning, paired down projections, grouped loads, read-ahead and large-lane combine.
2. [ ] Allocate static ownership from free bytes and measured throughput by shape. Compare layer-balanced, hot-first, weighted round-robin and tail placement. Balance predicted finish time from route co-occurrence, queue wait, compute and link cost. Test sending small infrequent groups away from the slowest card when it determines the critical path.
3. [ ] Force misses with a constrained pool. Give the integrated executor bounded pinned staging, prefetch and eviction. Test both strict XTX plus 6900 ownership with no conventional TP experts and a separate arm using spare R9700 memory. Account for the RAM copy and reserved slots. Refuse unsafe fits before loading. Never hide a miss by falling back to the ordinary TP path.
4. [ ] Reuse RUM57 live moves, heat collection and publication. Compare static against phased load changes with hysteresis, minimum residency and a movement budget. Try a few replicated hot experts only when affordable. Select one replica per route. Stage generation changes, quiesce readers, update recorded weight pointers atomically and retire old storage after completion. Inject allocation failure mid-move.
5. [ ] Try prefetching weights from recent routing history and reusing packed activations for repeated owners. Discard bad predictions without changing routing. Compare copy savings, invalidations and eviction churn against a no-prediction control.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/{libr2d-bc,libr3d-bc,libr4d-bc,moe-remote,serving}, worker_footprint.h, heat_publication.h, route_compact.h, live_policy.cpp, rad0043–44, rad0115, RSC56, RUM57, RSC72.

## Validation

Replay fixed, shifting, adversarial and held-out traces. Measure useful versus padded rows, helper idle time, slowest card, route balance, repeated transfers, resident-hit rate, stall tail, energy and swap. Verify exactly one result for each route through movement, duplicate placement and rollbacks. Gate every code and activation format separately.

## Effort & Risk



## Standards



## Acceptance Criteria

Record four-card parity, residency and pressure limits, including an explicit zero-TP-expert proof or a quantified capacity refusal. Keep static ownership available. A speculative optimization ships only with independent evidence and a tested off switch.

## Notes

## Change Log

- 2026-12-30T21:37:39.839692+00:00 (created-by): Created by agent
