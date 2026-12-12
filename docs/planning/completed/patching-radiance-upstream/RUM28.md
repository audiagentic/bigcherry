---
id: RUM28
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-05T20:53:08.094344+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Find the Radiance 2.5.0 host-side prefill and first-token loss on Flash-Next

## Description

Radiance 2.5.0 was accepted by the owner on 2026-12-06 with a small Flash-Next loss against 2.4.1: long-prompt prefill 1.0-1.3% slower, cold time to first token 0.8-1.2% longer (about 100 ms on 10 s), 8-session time to first token 0.7-0.9% longer; decode level. Find where the host time goes and recover it.

## Steps

- [ ] Add temporary per-step host timestamps to a 2.4.1 and a 2.5.0 build and locate the extra time on the fill path
- [ ] Fix it in our patches or components, or report it upstream if it is the engine's own scheduler
- [ ] Remove the temporary timestamps

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- Same-session parity of the two versions, two launches each.

## Effort & Risk



## Standards



## Acceptance Criteria

- The extra time is attributed to a named code path, and is either recovered or reported upstream with the measurement.

## Notes

Ruled out (RUM27): kernel selection (same row for all 334 questions), engine kernel time per call, MoE device code, helper stages, startup memory plan. 2.5.0 rewrites much of core/sched. Fill times are bimodal on both builds; 2.5.0 is mainly worse in the slower group.

2026-12-06: runs beside RUM26 and must close before its performance acceptance. The 2.5.0 handcrafted anchor shows cold and 8-session first token +0.9%, document prefill -0.35%. Attribute with matched host-stage timing (scheduler, batch build, issue, helper waits, completion) and examine the slow group of fills; remove temporary instrumentation. An upstream issue alone does not satisfy RUM26.

## Change Log

- 2026-12-05T20:53:08.094344+00:00 (created-by): Created by agent
- 2026-12-05T20:53:23.839226+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-05T23:04:11.087652+00:00 (updated-by): Updated: priority='P1', section:notes
- 2026-12-12T13:56:16.701479+00:00 (state-transition): State: pending → superseded
