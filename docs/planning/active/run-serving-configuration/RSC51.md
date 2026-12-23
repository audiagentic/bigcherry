---
id: RSC51
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-23T22:50:03.083505+00:00'
breadth: ''
skill: ''
created-by: bigcherry-4
priority: P3
work: S
---

# First measuring start guesses a host pool the measurement then rejects, costing one extra measuring round

## Description

A fresh flashnext-4gpu start measures four times: the plan is first measured with a 9216 MiB host pool, the measured inputs need 12034 MiB, so it measures again, then twice more for engine_units (746 then 737). Seen on 2026-12-19 and 2026-12-23, so it predates RSC47. The first round is wasted when the first guess could be derived from the inputs.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

No work at first (team lead, 2026-12-23). Later the same day the lead asked for the plan: predict the host pool from measured inputs before round 1, and accept a small engine_units refinement without another full round, derived from the held count with no literal tolerance. Each round takes about 55 s even when the files are already cached.

Recorded first as RSC50; renumbered because another open change takes that ID.

## Change Log

- 2026-12-23T22:50:03.083505+00:00 (created-by): Created by bigcherry-4
- 2026-12-23T22:50:08.659232+00:00 (updated-by): Updated: section:description, section:notes
