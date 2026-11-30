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

2026-11-30 first bounded slice on REL02 candidate: rad0022 redundant cstdlib include anchor removed (native engine_bringup.cpp already includes it); rad0023 validated diagnostic now selected only by radiance-diag, no dependent patches or libr3 rewrite references, tool and source preserved. rad0031 retained because rad0032 requires its timeline kernel signature. Removed three empty patch sets, exact resolved source order unchanged except intended rad0023 membership. Stock 36 to 35 patches, 8 fewer anchors; all-composed union 42 patches/659 anchors/84 files, 1 fewer anchor overall. Compared entire old/new production tree: only engine_bringup.cpp (one redundant include) and r4d_ar_oneshot_Nrank_exact.hip (byte-identical to native) differ; gate1 clean; 17 focused offline tests passed. Scope is candidate only; production loses one-shot trace capture, use radiance-diag; full syntax/build and runtime quality/performance still required. Preserve owned kernel implementations. Further seam contraction after baseline.

## Change Log

- 2026-11-30T04:23:35.473954+00:00 (created-by): Created by agent
- 2026-11-30T05:31:26.499159+00:00 (updated-by): Updated: section:notes
