---
id: RUM58
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-19T22:49:10.071487+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Replace rad0017's copied all-reduce sections with hooks in upstream's code

## Description

rad0017 replaces upstream's all-reduce rendezvous and lifecycle sections with two copied headers (about 800 lines). Upstream fixes do not reach our builds and the copies must be edited again by later patches (rad0021, rad0032). The shared rendezvous itself is needed: qwen27b-tp3 runs libr3d-bc (XTX) and libr4d (R9700) ranks in one group.

## Steps



## Detailed Solution & Technical Design

Keep upstream's code. Small hooks in kernelcommon/rad_ar_entry.h, under a macro that only libr4d's wrapper (and libr3d-bc, built from it) defines, call a new file of ours: the group's rendezvous from the engine's shared slot; failure wake-up in the barrier; wake-up and deferred buffer cleanup when a rank's build fails. Delete bc_ar_rendezvous_impl.h, bc_ar_lifecycle_impl.h, the ENTRY_OWNED edits of rad0021 and rad0032, and the all_reduce_wire4 setting (it only printed a message). At the bump, delete the failure hooks that upstream 2.10+ now provides.

## Code Samples & Guidance



## Files



## Validation

bc_shared_slot_test and the patch tests pass; libr4d and libr3d-bc build; no kernel differs from the reference; one short card start of qwen27b-tp3-q8 (mixed XTX and R9700 group) declares and serves.

## Effort & Risk



## Standards



## Acceptance Criteria

No copied upstream section remains in rad0017; the mixed-card group starts; a failed rank still wakes its peers.

## Notes

2026-12-22 (AEDT) kept (lead's decision) as a slice of bigcherry-2's kernel-layout plan: replace the copied all-reduce sections of rad0017 with hooks, one mixed-card start, and show a failed rank wakes its peers.

2026-12-22 (AEDT) superseded by KSR05 (one kernel-layout plan, lead's decision); open steps moved there.

## Change Log

- 2026-12-19T22:49:10.071487+00:00 (created-by): Created by agent
- 2026-12-19T22:49:38.308574+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-22T02:21:10.929839+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:24:40.533661+00:00 (state-transition): State: pending → superseded
