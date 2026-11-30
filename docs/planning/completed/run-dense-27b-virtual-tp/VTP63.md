---
id: VTP63
order: 0
plan: run-dense-27b-virtual-tp
state: superseded
created-at: '2026-11-29T23:44:59.356467+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P2
---

# Qualify medium-prompt concurrency settings beyond the accepted 4096 target

## Description

Split from VTP59. The owner accepted the 4096-token target for the shipped IQ8R TP2 layout; VTP59's wider acceptance was not run and is not claimed: boundary cells (concurrency 2 and 6, page, speculative-row, session-limit and KV-pressure boundaries), staggered and mixed arrivals beyond what VTP59 recorded, the other Flash-Next and dense layouts, per-class noise and latency budgets, and MRC08 cohort records / MEN17 runtime-gate binding (both pending). Not needed for the 2.3 to next-pin bump. The owner's 4096 acceptance (2026-11-29) was given for both the TP3 q8 and TP2 short configs, after seeing the longer single pause.

## Steps

1. Run only the uncovered cells above against the shipped settings, using VTP59's recorded method and evidence; do not repeat cells VTP59 already recorded. 2. Declare per-class noise and latency budgets, the longest single event gap included, before judging. 3. Bind MRC08 cohort records and the MEN17 runtime gate once those items exist.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Matched, repeated, fresh-start cohorts with exact prompt and output token counts, effective settings recorded, and a quality score for any changed setting.

## Effort & Risk



## Standards



## Acceptance Criteria

Each uncovered cell is recorded or explicitly dropped with its reason; any regression is classified; a setting changes only with owner acceptance.

## Notes

2026-11-30 RV4898: superseded by existing owner. VTP60 owns remaining actual serving boundary cells with exact VTP59 reuse, declared budgets, staggered arrivals, MRC08/MEN17 and owner decision. Not a bump prerequisite.

## Change Log

- 2026-11-29T23:44:59.356467+00:00 (created-by): Created by agent
- 2026-11-29T23:45:46.899220+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria

## Reviews

- RV4898
- 2026-11-30T05:58:13.868101+00:00 (updated-by): Updated: section:notes
- 2026-11-30T06:00:43.103722+00:00 (state-transition): State: pending → superseded
