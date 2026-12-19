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

# Fix wrong output and helper stop after forced expert moves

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

2026-12-20 measurements (four-card Flash-Next, rad-kld-corpus-4, 8240 positions, reference recorded on the same layout with no moves; control KL mean 1.25e-7, top1 100%). Four forced XTX-to-XTX swaps committed, none aborted: KL mean 0.0455, p99 0.534, max 3.59, top1 91.7%. XTX-to-6900XT swaps: mean 0.0433, p99 0.54, top1 91.7%. Same figures on the build before the RUM54 effect-gate fix, so both faults are older than it. Same-architecture swaps are as bad as cross-architecture ones, so this is not placement numerics: moved experts are computed or routed wrongly. Schedule: --lab-experiment auto_swap a_layer 0 a_expert 1, repeat 4, pace_requests 16; with repeat 24 helper0 stops at the fifth transaction. Root cause not established.

## Change Log

- 2026-12-19T15:16:19.428526+00:00 (created-by): Created by agent
- 2026-12-19T15:16:29.417354+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T15:36:56.826886+00:00 (updated-by): Updated: section:title, section:notes
