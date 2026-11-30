---
id: RSC20
order: 0
plan: run-serving-configuration
state: pending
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



## Effort & Risk



## Standards



## Acceptance Criteria

Each case is either shown safe by a test or fixed so the device error is reported and unrelated requests are not damaged; any scheduler change shows no reproducible slowdown in same-day pairs.

Transferred RAD27: preserve the original helper fault as the first terminal request and log reason, helper rank and process identity where known. Test fault propagation before admission, during an active request and during teardown; distinguish secondary device errors and verify safe handling of unrelated requests. All existing scheduler error gates remain.

RAD27 archived contract additionally requires supported native plugin terminal-reason seam, original helper index/PID rather than secondary OOM/device/shape error, every scenario in rad20-helper-kill.sh or equivalent maintained fault injection. Preserve existing RSC20 matched same-day no-slowdown gate.

## Notes

2026-11-30 RV4891: RAD27 first-cause helper fault acceptance transferred here alongside recall and four optional ensure_from device-error cases. Existing helper sticky fault not proof of request propagation. Reuse archived RAD27 exact scenarios and established fault injection, original terminal reason/helper identity and safe unrelated request behavior, no weakening or new pass.

## Change Log

- 2026-11-29T03:19:37.819473+00:00 (created-by): Created by agent
- 2026-11-29T03:19:51.163619+00:00 (updated-by): Updated: section:description, section:acceptance_criteria

## Reviews

- RV4891
- 2026-11-30T04:55:18.672577+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:58:20.081175+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:03:48.655603+00:00 (updated-by): Updated: section:acceptance_criteria
