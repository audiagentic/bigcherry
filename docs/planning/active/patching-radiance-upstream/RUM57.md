---
id: RUM57
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T15:16:19.428526+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Fix the helper stop on the fifth forced expert move

## Description

A Flash-Next helper process stops on the shared fault flag during the fifth forced expert swap (four commit); the other helpers follow. Seen on the four-card set, both XTX-to-XTX and XTX-to-6900XT, on the build before the RUM54 effect-gate fix and on it, so the fault is older than that fix. Installed releases do not move experts by live policy; the RUM54 fix would make moves happen, so this must be understood before that fix is served. Root cause not established.

## Steps

1. Reproduce: bc-serve quality flashnext-4gpu with --lab-experiment holding auto_swap a_layer 0 a_expert 1, repeat 24, pace_requests 16; helper0 stops at transaction 5 (request_stop, worker_lanes.h:185 on the earlier build). 2. Find which check raises the fault and why the fifth transaction differs. 3. Fix, and add the case to the card-free session tests if the fake engine can express it.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

The repro commits all 24 swaps with no helper stop, and replies match the no-move run where numerics allow (KLD comparison).

## Effort & Risk



## Standards



## Acceptance Criteria

No helper stops under repeated forced or policy moves on the four-card set.

## Notes



## Change Log

- 2026-12-19T15:16:19.428526+00:00 (created-by): Created by agent
- 2026-12-19T15:16:29.417354+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
