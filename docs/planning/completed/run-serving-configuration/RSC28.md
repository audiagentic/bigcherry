---
id: RSC28
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-11-29T23:57:33.858244+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P2
---

# RAM offload with RDNA2 (gfx1030): helper layouts first, engine-rank support as a separate decision (next release)

## Description

Owner 2026-11-30: RDNA2 RAM offload moves to the next bump. Split from RSC26. archs.toml allows gfx1030 as a helper only (libr2). A search of upstream v2.3.0 library sources found no gather_rows/scatter_rows (the KV tier copy ops) in libr2.

## Steps



## Detailed Solution & Technical Design

First confirm whether a gfx1030 helper ever holds conversation KV; test RAM restore with the helper active (Flash-Next). If a gfx1030 card must hold conversation KV it needs gather/scatter copy kernels; running the main model on it also needs the other engine-rank kernels and TP support, a separate owner decision.

## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria

RDNA2's role in RAM offload is stated from tests; an unsupported layout turns the tier off and says which card and why.

## Notes

2026-12-22 (AEDT) folded into RSC31 (cache follow-ons that do not gate production).

## Change Log

- 2026-11-29T23:57:33.858244+00:00 (created-by): Created by agent
- 2026-11-29T23:57:48.426540+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:acceptance_criteria
- 2026-12-22T05:52:36.770991+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:52:36.864897+00:00 (state-transition): State: pending → superseded
