---
id: ENG13
order: 0
plan: tuning-radiance-engine
state: deprecated
created-at: '2026-12-08T11:38:23.829545+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: independent draft horizon and tree width

## Description

Depends native tree verification and ENG11 for performance.

## Steps

Separate power-of-two draft block from node budget. Compare d3/d7 linear, d3 trees 3/7/15, d7 trees 7/15/31 where admitted. Preserve baseline path and reject unsupported geometry.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Actual graph/node topology receipts; paired ABBA, quality, accepted tokens per step, selector/verify/commit time and traffic.

## Effort & Risk



## Standards



## Acceptance Criteria

Select measured best useful tokens/ms at matched quality, not highest acceptance. No production tuning without evidence.

## Notes

Programme: ENG11–ENG17 / RSC37. Prerequisites: ENG12 tree correctness, ENG11 managed baseline. Provides measured tree geometries and matched-context candidate traces to ENG14, ENG15, ENG16, ENG17 and RSC37.

## Change Log

- 2026-12-08T11:38:23.829545+00:00 (created-by): Created by agent
- 2026-12-08T11:44:49.438306+00:00 (updated-by): Updated: section:notes
- 2026-12-09T05:54:14.034058+00:00 (state-transition): State: pending → deprecated
