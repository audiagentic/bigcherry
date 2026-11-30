---
id: RSC29
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-11-30T04:23:22.692283+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Reduce serving and helper policy duplication using native Radiance

## Description

REL02 follow-on; RSC11 native launch already delivered, do not repeat. Audit duplicate config defaults, planner/budget, telemetry and placement/heat mechanisms; retain owner lifecycle, helper processes, power and calibration.

## Steps

1. Map authoritative native Config/Fleet/Engine::plan and KV/carve decisions to serving parser, P1, cache, data files and helper policy. 2. Use native values and refusals rather than rederive; keep only typed local role and policy deltas, no second schema/allocator. 3. Use native heat/swap and metrics for engine-local placement; remote worker still owns mailbox/epoch/transfer; coordinate RHP09/11/16 and RSC27, no duplicate live move scope. 4. Remove duplicate paths incrementally after 2.4 baseline.

## Detailed Solution & Technical Design

RUM16 source review, evidence docs/evidence/2026-11-30-rel02-patch-reduction/README.md section E: native Engine::plan already computes real facts, but rad0011 is not just a report; it mutates the expert/KV split via refit_serving_pools, publishes rank receipt and verifies admission before weights. Keep typed measurement and check protocol, minimal hooks; use native values where equivalent, never substitute log parsing or a parallel budget. RSC24 owns current runtime-data changes; preserve them.

## Code Samples & Guidance



## Files

components/serving/{v2,native_fleet_config.cpp,plan_cache.cpp,live_policy*}; moe-remote/worker_policy*, worker_heat*; rad0011/0070; upstream core/config, engine_bringup, place, server.

## Validation

Native vs managed config/plan values, all shipped YAML, cache invalidation, failed admission, helper exact-once and drain, power restore, matched installed baseline.

## Effort & Risk



## Standards



## Acceptance Criteria

Single authority per fact and policy, no new manifest or compatibility path, measurable source reduction with no feature or safety loss. RSC23–27 and RHP16 retain own acceptance.

## Notes

2026-11-30: RSC24 A/B/C now own former RSC23/24/25 external runtime data, init and timers. All remain independent current-release gates; no overlap with post-2.4 source reduction. RSC27 normal-start collection remains separate.

Coordinate rad0011 exclusively here with RUM16, no duplicate work; no full deletion until exact native producer/admission equivalent. Verify native/composed budgets, BDF order, MiB rounding, cache keys, terminal host/VRAM shortfall and cold/reused plan.

## Change Log

- 2026-11-30T04:23:22.692283+00:00 (created-by): Created by agent
- 2026-11-30T05:27:16.108301+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:41:11.561483+00:00 (updated-by): Updated: section:detailed_solution, section:notes
- 2026-11-30T05:43:15.333995+00:00 (updated-by): Updated: section:detailed_solution
