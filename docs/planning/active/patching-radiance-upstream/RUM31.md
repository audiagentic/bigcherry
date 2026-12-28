---
id: RUM31
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-05T23:30:44.964996+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P2
work: M
---

# Helper route completeness: prove every helper returned exactly the experts it was asked for

## Description

**Later.** Set aside on 15 December 2026. Resume when a wrong output is traced to a helper, or when the helper path is next changed. Open, but nobody works on it now.

WHAT: before the engine uses helper results, check that each helper returned exactly the experts it was asked for, with the right weights. The expected set per helper is derived from the router output before local masking or fused injection, independently of what is published to the helper.

WHY: serving has no such check. The transport checks that a result matches the request's declared route count, which does not prove that count or its contents are what the router chose; an omitted expert would give a silently wrong answer. Not known to have happened.

WHEN: after helpers run on the engine's own blocks and executor (RUM26), so the check is built once on the final path. Bring it forward if wrong output is traced to a helper or the hand-off.

HISTORY: a host library and model were built 2026-12-03/04 and wired into serving; the wiring swept every route on every layer and step with no consumer, its budget was never supplied and every remote-helper start was refused, so it was removed (58ac80a75). The library, model and tests are parked in tools/lab/radiance/route-completeness. Design: docs/design/f3-native-route-completeness.md.

## Steps

- [ ] Re-read the design against the helper path as RUM26 leaves it; decide whether the check is still needed there and which parts of the parked library apply
- [ ] Decide where the expected set is taken, preferably an engine extension point or the smallest generic core hook, not a new source patch
- [ ] Wire it with a consumer and its memory budget supplied by the product path in the same change
- [ ] Omission tests on the real native path, including empty and split routes
- [ ] Delete the lab directory (graduated or dropped)

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- tools/lab/radiance/route-completeness/run.sh for the parked host behaviour.
- Omission tests on the real path, a helper start of Flash-Next, and a same-session speed comparison.

## Effort & Risk



## Standards



## Acceptance Criteria

- An omitted, duplicated or wrong expert from a helper is detected before its result is used, and fails the request with a named reason.
- No measurable loss of prefill or decode speed.
- A remote-helper start works with the production configuration.
- Or a recorded decision that the final path cannot omit a result, with the lab directory deleted.

## Notes

Related: RUM26. The route cells of the Qwen4 lab probe (routes.cpp) were removed: they included a header already gone from the tree.

2026-12-15 review. Unchanged in intent, waits on RUM26's final path; no slice before then. Parked, not dropped: not known to have gone wrong in serving, so there is no measurable gain to name. If wrong output is ever traced to a helper, this comes forward.

## Change Log

- 2026-12-05T23:30:44.964996+00:00 (created-by): Created by agent
- 2026-12-05T23:31:01.479744+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-15T12:46:31.240098+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:41:47.640962+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:13.799838+00:00 (state-transition): State: deferred → pending
