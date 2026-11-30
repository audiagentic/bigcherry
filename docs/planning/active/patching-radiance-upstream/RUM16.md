---
id: RUM16
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-11-30T04:23:35.473954+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P2
---

# Contract retained patches to missing native seams after baseline bump

## Description

REL02 preflight RV4854 records native overlap; finish larger reductions after first qualified 2.4.x. Distinct from provider and serving migration; no new scheduler/allocator or format feature.

## Steps

1. Derive package/anchor/dependency inventory from actual recipe and upstream source, compare old and candidate call sites. 2. Focus on rad0016 band winner, rad0020/25–30 pipeline, rad0022 tuning carrier, rad0036 admission, rad0048–54 KV format seams and diagnostics. 3. Use native history-end snapshot, dead sweep, tier failure reporting, park restore and preemption timing; remove only redundant local logic. 4. Archive equivalent packages or narrow edits; coordinate VTP/RSC26/28 owners, no repeated domain qualification.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/patches, recipes.toml, upstream abi/core/libr4d; existing parity guide, RCS26/27 and MEN17/24.

## Validation

Source counterexample first; same-pin isolated native vs retained contract tests, exact ABI/row/chain, scheduler error and cache bytes, independent quality and affected performance.

## Effort & Risk



## Standards



## Acceptance Criteria

Each reduction has native successor/remaining delta and exact evidence, archive intact, no changed default or capability without approval, lower actual maintained footprint. Only source-proven small reductions join initial bump.

## Notes

## Change Log

- 2026-11-30T04:23:35.473954+00:00 (created-by): Created by agent
