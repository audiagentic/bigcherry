---
id: RUM44
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-08T01:19:39.029867+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
work: S
priority: P3
---

# Two single translation units set the floor of a cold lane build: r4d_ds41_ggml.hip (528 s) and r4d_hc_bf16.hip (461 s)

## Description

With the components building concurrently (the component-parallel driver), a cold lane build is bounded below by its two longest single translation units: libr2 `r4d_ds41_ggml.hip` (528 s) and libr3 `r4d_hc_bf16.hip` (461 s), measured from the per-component .ninja_log of the lane build of 2026-12-08 (total 1558 s serial, 1431 s concurrent on a cold cache with other load). Both are libr4d unit sources compiled once per gfx target; per-TU parallelism cannot split a unit.


## Steps

- [ ] 1. Candidate only if cheap: split the unit or cut its template instantiations (check which instantiations dominate with -ftime-trace on the one TU, card-free). No speculative work: if the split changes asm of any row, the all-rows asm compare is the gate; if not cheap, close this item.


## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

The lane build time on a cold ccache before/after; the all-rows asm compare of the unit equal.


## Effort & Risk

Small if the instantiations are reducible in BigCherry-owned wrappers; otherwise an upstream change, then not worth it (warm-cache builds hit ccache on these units).


## Standards



## Acceptance Criteria

Either the two units are no longer the floor of a cold lane build, or the item is closed with the -ftime-trace finding.


## Notes

## Change Log

- 2026-12-08T01:19:39.029867+00:00 (created-by): Created by bigcherry-2
