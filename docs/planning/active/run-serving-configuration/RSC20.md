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

## Notes



## Change Log

- 2026-11-29T03:19:37.819473+00:00 (created-by): Created by agent
- 2026-11-29T03:19:51.163619+00:00 (updated-by): Updated: section:description, section:acceptance_criteria
