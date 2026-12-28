---
id: RSC43
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-12-22T09:04:13.942210+00:00'
breadth: ''
skill: intermediate
created-by: agent
work: M
priority: P3
---

# A helper process that dies while expert loans are live: the request error names the helper and other requests are unharmed

## Description

**Merged into [RUM31](../../active/patching-radiance-upstream/RUM31.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Split from RSC20 (from RAD27). Do it when a helper process dies while loans are live and serving reports a secondary error or harms another request. Today the engine can label such a failure 'out of memory', 'device error' or an unsupported shape instead of naming the helper. It is also not yet shown on a real engine that serving continues after a loan recall fails with a device error; RSC20 showed only the scheduler's side with a fake KV.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria

The original helper fault is the request's terminal reason and is logged with the helper index and PID, not a secondary out-of-memory, device or shape error. Propagation is tested before admission, during an active request and during teardown, and unrelated requests are handled safely. Every scenario in rad20-helper-kill.sh, or equivalent maintained fault injection, names the dead helper. The engine takes the reason through a supported plugin seam. A scheduler change shows no reproducible slowdown in same-day pairs; existing scheduler error gates remain.

## Notes

Not scheduled: no scheduler change until the trigger occurs.

## Change Log

- 2026-12-22T09:04:13.942210+00:00 (created-by): Created by agent
- 2026-12-22T09:04:21.958046+00:00 (updated-by): Updated: section:description, section:acceptance_criteria, section:notes
- 2026-12-24T08:11:48.989492+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:14.190584+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:20.883866+00:00 (state-transition): State: pending → superseded
