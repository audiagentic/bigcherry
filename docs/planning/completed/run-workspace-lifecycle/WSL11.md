---
id: WSL11
order: 0
plan: run-workspace-lifecycle
state: superseded
created-at: '2026-12-20T21:02:54.018274+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
work: S
priority: P2
---

# Keep the work disks from filling: build, stamp-capture and scratch retention with a free-space floor

## Description

On 2026-12-21 <dev-root> was 96 percent full (141 GB free; later 83 percent after the lead deleted files) while <work-root>/builds held 537 GB and bigcherry scratch 93 GB. Stamp captures and 2.9.0 Qwen4 comparison files were deleted to make room, which is why the 2.9.0 against 2.11 MoE-down evidence cannot be re-read. Builds, per-experiment captures and gate temp directories (45 old Gate E temp dirs, 63 GB, were an open question to the owner) grow without a floor.

## Steps

1. Measure what is large and why (builds per plan id, scratch by task, gate temp dirs). 2. Set a retention rule: keep the last build per active branch and each release's build; keep stamp captures and kbench fixtures that back an open plan item (copy the small evidence into docs/evidence instead). 3. Add a free-space floor to long jobs and the lease wrapper so a capture refuses to start below it. 4. Clean only with the existing clean command and the owner's approval; nothing is deleted by this item on its own.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

A listing of space by owner and age; a start refused below the floor in a dry run.

## Effort & Risk

Small; deleting files needs the owner's say.

## Standards



## Acceptance Criteria

Both disks stay under 85 percent in normal use, and no open plan item loses its evidence to a cleanup.

## Notes

2026-12-22 (AEDT): superseded, merged into BRC07.

## Change Log

- 2026-12-20T21:02:54.018274+00:00 (created-by): Created by bigcherry-2
- 2026-12-20T21:03:49.591369+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-21T23:32:14.033631+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:32:19.691551+00:00 (state-transition): State: pending → superseded
