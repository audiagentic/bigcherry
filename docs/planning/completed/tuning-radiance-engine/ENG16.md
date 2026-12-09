---
id: ENG16
order: 0
plan: tuning-radiance-engine
state: deprecated
created-at: '2026-12-08T11:38:47.680866+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: GPU and heterogeneous tree optimisation

## Description

Depends tree verification and width; recycling-specific work after persistent recycling.

## Steps

Profile tree attention, GDN replay vs snapshots, HC/conv commit, candidate merge/prune, rank-consistent selection, host collectives and batched expert dispatch. Reuse native kernels; only change measured bottlenecks.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Per-op and end-to-end ABBA, branch-state oracle, rank agreement, memory and communication measurements with exclusive leases.

## Effort & Risk



## Standards



## Acceptance Criteria

Measured net gain at matched quality, no state/rank or memory regression.

## Notes

Programme: ENG11–ENG17 / RSC37. Prerequisites: ENG11 baseline, ENG12 correctness and ENG13 geometry results; recycling-specific work additionally depends on ENG14 and ENG15. Supplies measured optimisation evidence to RSC37.

## Change Log

- 2026-12-08T11:38:47.680866+00:00 (created-by): Created by agent
- 2026-12-08T11:45:21.144817+00:00 (updated-by): Updated: section:notes
- 2026-12-09T05:54:29.374568+00:00 (state-transition): State: pending → deprecated
