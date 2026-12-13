---
id: RUM40
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-07T04:17:37.204312+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P2
---

# Upstream hook for card selection: a plugin answers which cards may host a model

## Description

Radiance 2.6.0 decides which cards may host a tensor-parallel model inside the fleet, with one fixed rule: every rank of an engine must share a GPU architecture. Mixed-architecture worlds (two RDNA3 cards with an RDNA4 card) are a BigCherry layout, so rad0098 changes that decision in core code at four places. This item proposes an extension point so the decision belongs to a plugin and the core patch can go.


## Steps

- [x] 1. Write the proposal as an upstream issue/PR description in our own words (below), with the four decision sites as the motivating cases.
- [ ] 2. Agree the shape with the extension-points work (RUM plan owner); no building before that work picks it up.
- [ ] 3. When upstream carries it: implement the answer in a BigCherry plugin (explicit ranks and `cards:` lists admitted, an opt-in for implicit mixed worlds) and retire rad0098.


## Detailed Solution & Technical Design

Where the fleet asks which cards may host this model, a plugin may answer. The fleet gives the plugin the candidate cards (with their architecture, memory and PCI address), the model's tensor-parallel width and what the model's own config already says (a cards list, an explicit rank list); the plugin returns the grouping of cards that may form one engine, in order, or a refusal with a reason. The stock answer is the current rule, so nothing changes without a plugin.

Properties the hook needs:
- one question, asked at every place the fleet decides or validates a group (choosing cards, a parked model's return, reload, startup), so no site keeps its own copy of the rule;
- the answer is data (ordered groups plus a reason), not a boolean per site, so the fleet and the engine stay consistent;
- the engine's own device check consults the same answer, so an admitted mixed group reaches code selection per rank (what rad0016 does today by explicit list);
- nothing keys on a model, architecture or card type; the config decides, and a documented opt-in covers the case where the planner chooses.

Until then: rad0098 holds the four call sites, and `test_rad0098_explicit_rank_arch.test_every_one_architecture_rule_in_the_pinned_core_is_accounted_for` fails a bump when upstream adds another site or caller.


## Code Samples & Guidance



## Files

- `core/fleet/fleet.cpp` (the four decision sites); `core/engine_bringup.cpp` (device check); `engines/radiance/patches/rad0098_explicit_rank_arch/`


## Validation

Card-free: the pinned-core site enumeration test stays green on every bump; once the hook exists, the same mixed-world shapes (cards list, explicit ranks, implicit with opt-in) are asserted against a plugin answer.

Closed as a proposal; the card-selection hook and its motivating cases are documented.

## Effort & Risk

Medium. The risk is upstream not wanting a plugin-visible placement hook; the fallback is to keep rad0098, whose guard test makes any new upstream rule fail the bump rather than a Gate E run.


## Standards

None beyond the planning standards.


## Acceptance Criteria

An upstream-ready written proposal exists; rad0098 is retired only after the hook ships and a mixed-architecture start passes Gate E.

- The card-selection hook proposal is written; rad0098 remains the recorded seam.
- Implementation waits for upstream adoption.

## Notes

Closed 2026-12-13 on the RUM16 reconciliation.

## Change Log

- 2026-12-07T04:17:37.204312+00:00 (created-by): Created by agent
- 2026-12-13T11:29:37.602173+00:00 (state-transition): State: pending → completed
