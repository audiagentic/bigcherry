---
id: RUM59
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-20T05:39:26.937019+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-1
priority: P1
work: M
---

# Cheaper bump rounds: the pin-bump orchestrator reports all failures and resumes after fixes

## Description

The 2.10.1 bump was slow mostly because each round of the orchestrator showed one problem and each fix needed hand work to resume. Phase 1 (tool, this change) removes that. Phase 2 (own less code) and phase 3 (early warning) reduce how much each bump can break; they start after the 2.10.1 bump and before the 2.11.0 one.

## Steps

Phase 1, orchestrator: (1) the compile phase runs every check it can before stopping, and reports all failures in one envelope; (2) the lane build's run id includes the controller commit, so a resume after a fix does not collide with the previous commit's immutable artifacts; (3) the run commits its own release records when it stops, so the next start is not refused as dirty; (4) a committed change to the patch list is accepted on resume by recomposing from pristine upstream. Phase 2: compare each owned libr3d-bc table and copied kernel with upstream's 2.10 library kernel by kernel and hand back what upstream now does as well; regenerate mechanical records (row and op lists) by command with the difference shown for review. Phase 3: a card-free compose and build check against each new upstream tag or main. Not in phase 1: keeping one failed component build from cancelling the other component builds.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

tools/tests/release pin-bump tests pass, with a test for each of the four behaviours.

## Effort & Risk



## Standards



## Acceptance Criteria

After a fix commit, `pin-bump <tag> --resume` continues with no files moved by hand and no manual commit, and one stop lists every failing check.

## Notes

2026-12-22 (AEDT): completed. Phase 1 is on main (#3255: tools/bigcherry/release/pin_bump.py, PIN_BUMP.md). tools/tests/release/test_pin_bump.py: 93 passed on main at 83e8a5570, including reports-every-failing-check, resume-after-patch-list-change and lane-build-retry cases. Phase 2 (own less code) stays with RUM55 and phase 3 (compose against upstream tags) with RUM60.

## Change Log

- 2026-12-20T05:39:26.937019+00:00 (created-by): Created by bigcherry-1
- 2026-12-20T05:39:53.910994+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-20T05:41:47.832655+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T23:32:36.774968+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:32:42.530546+00:00 (state-transition): State: in_progress → completed
