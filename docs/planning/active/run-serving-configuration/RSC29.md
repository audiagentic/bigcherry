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

2026-11-30 candidate slice: relocate engine-independent bc_plan_check.h/cpp from rad0011 generated files into owned serving, byte-identical, add one source-list entry within existing rad0070 CMake hook. Leave native-dependent bc_plan_memory wrapper in patch. 2 fewer created edits, 13,822 fewer inserted patch bytes; upstream anchors unchanged. rad0070 reap anchor accepts indentation on both reviewed pins, exact unique match; 4 managed entry mechanics tests now pass (old fixture had stale indentation). 8 plan memory mechanics + 8 component coupling tests pass; full composed tree differs only by CMake line and relocation, final native rewrite gate passes. No changes to admission, ledger or runtime behavior by design. Full compiled plan flags test and runtime qualification outstanding; no heavy build while R9700 lease held. No trace demotion.

## Change Log

- 2026-11-30T04:23:22.692283+00:00 (created-by): Created by agent
- 2026-11-30T05:55:44.824263+00:00 (updated-by): Updated: section:notes
