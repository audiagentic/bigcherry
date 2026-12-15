---
id: ENG17
order: 0
plan: tuning-radiance-engine
state: superseded
created-at: '2026-12-08T11:38:55.677443+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: advanced drafter and carryover research

## Description

Depends matched-context tracing; compare against fresh and recycled trees.

## Steps

Audit candidate recall and Markov selector, branch-aware prediction, carryover hidden-state training and overlap. Isolate checkpoint from engine changes; no state reuse without proof.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Held-out recall, accepted length and throughput at matched quality; model provenance and reproducible recipe.

## Effort & Risk



## Standards



## Acceptance Criteria

Measured improvement beyond baseline; no checkpoint publication or serving activation before qualification.

## Notes

Programme: ENG11–ENG17 / RSC37. Prerequisites: ENG13 matched-context tracing; compare ENG14/ENG15 where applicable. Independent offline research may overlap. Optional research, not a blocker for RSC37 unless its changes are selected.

Parked 2026-12-09: tree speculation showed +2% on the 27B at a fixed 1.5 ms step cost, and ENG12-16 and RSC37 are deprecated. Reopen only with a harness-measurable expected gain.

2026-12-15 superseded: already parked 2026-12-09 (tree speculation +2% on the 27B at a fixed 1.5 ms step cost); no harness-measurable gain named. Reopen only with one.

## Change Log

- 2026-12-08T11:38:55.677443+00:00 (created-by): Created by agent
- 2026-12-08T11:45:29.468220+00:00 (updated-by): Updated: section:notes
- 2026-12-09T05:54:49.160901+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:52:28.211453+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:53:03.120782+00:00 (state-transition): State: pending → superseded
