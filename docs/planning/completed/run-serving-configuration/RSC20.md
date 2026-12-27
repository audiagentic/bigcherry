---
id: RSC20
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-29T03:19:37.819473+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
priority: P2
---

# Scheduler error handling left after RSC18: loan recall device errors and optional ensure_from callers

## Description

Left open when RSC18 closed (docs/evidence/2026-11-29-rsc18-scheduler-tests and 2026-11-29-rsc18-tp3-cohort). (1) It is not shown that serving can safely continue after a loan recall fails with a device error; this behaviour predates rad0073. (2) Four optional-work callers of ensure_from skip on any negative status, including a device error.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

A host test carried by rad0073 and run by the host gate: every ensure() call of a mixed run is failed in turn for a step issued ahead, a serial head and a block drafter. sched_test on the composed 2.12 source, CPU build with no device: 370 cases, 634427 checks, no failure. The held-back regrow, issued-ahead, lookahead and block-depth paths were each reached. No scheduler change, so no timing pair. With the running-growth change of rad0073 disabled, the three new cases fail and no other case does.

## Effort & Risk



## Standards



## Acceptance Criteria

A device error from any of the scheduler's KV growth calls is shown by a test to fail at most the request that asked and to damage no other, including the four optional ensure_from callers. Any scheduler change shows no reproducible slowdown in same-day pairs. The helper-kill and first-cause scenarios taken over from RAD27, and a real loan recall failing on an engine, are RSC43.

## Notes

2026-11-30 RV4891: RAD27 first-cause helper fault acceptance transferred here alongside recall and four optional ensure_from device-error cases. Existing helper sticky fault not proof of request propagation. Reuse archived RAD27 exact scenarios and established fault injection, original terminal reason/helper identity and safe unrelated request behavior, no weakening or new pass.

2026-12-22: closed for the scheduler side; no runtime change. The test is host-side with a fake KV and runs through its experiment, not in CI.

2026-12-27: correction. The scheduler test and its experiment were never merged; they are kept as [a diff](../../../evidence/2026-12-27-unmerged-branches/kv-growth-fault-test.diff) against 2.12. rad0073 has no regression test on main until it is ported.

## Change Log

- 2026-11-29T03:19:37.819473+00:00 (created-by): Created by agent
- 2026-11-29T03:19:51.163619+00:00 (updated-by): Updated: section:description, section:acceptance_criteria

## Reviews

- RV4891
- 2026-11-30T04:55:18.672577+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:58:20.081175+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:03:48.655603+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-22T09:04:22.090961+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria, section:notes
- 2026-12-22T09:04:22.175234+00:00 (state-transition): State: pending → completed
