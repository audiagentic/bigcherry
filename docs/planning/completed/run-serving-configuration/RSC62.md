---
id: RSC62
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-12-25T09:35:30.595773+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: L
---

# Unused memory of the engine card holds helper-owned experts too

## Description

**Merged into [RSC56](../../active/run-serving-configuration/RSC56.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Taken out of RSC58 (sections 4, 6, 7 and 8), where the design and its risks are written.

The engine lends cache and working memory that is not in use to its own overflow experts. Experts owned by a helper are left out. So a layout with helpers leaves that memory empty and sends the work to another card.

flashnext-4gpu could lend up to about 8.7 GiB of cache while it is little used and 1.46 GiB of working memory in decode, and is held to 77 MiB. That is room for up to about 3,500 more experts beside the 5,700 on the card (*estimate*). RSC58 measured the hand-over at about 39 us in every layer, also in layers without work for the helper.

## Steps

1. **Replay, no card needed.** Recorded Flash-Next routes with 5,700 and with 9,200 experts on the engine card: expert calls that still go to helpers, layers without any call, and the added work on the engine card. Split by 1 and 8 clients.
2. **Prediction and stop rule.** Predicted ms a step at 1 and 8 clients. If the prediction is under 3 % of the step at both, stop and tell the owner.
3. **Skip the publish in layers without a route** (S2 of RSC58). It saves an estimated 0.6 to 0.7 ms a step on Qwen4 and is needed for the gain here: without it a layer with no call still pays. Own change, own before and after.
4. Check whether the expert mover can take units that the planner marks as never read on the engine card.
5. Design from RSC58 section 7, reviewed by the second planner before any code.
6. Build, card runs, then the owner decides on layouts.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- Every route is computed exactly once across an arrival and a departure of an expert (counted, not sampled).
- Memory goes back in time when the cache grows: a 54K prompt on a nearly full cache, no failed request.
- Host memory for the extra copies is counted at the start.
- Decode at 1, 4 and 8 clients on flashnext-4gpu, before and after, two starts each. No loss in any cell.
- Layouts without helpers do not change.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] Replay result and prediction written here before any build
- [ ] Publish skipped in layers without a route, measured
- [ ] Decode on flashnext-4gpu faster at 1 client and not slower at 4 and 8, or the owner has decided to stop

## Notes

2026-12-25, before step 1:

- No recorded Flash-Next routes are left, so step 1 works from the expert counts in `tools/lab/radiance/heat` and a real owner map. A short recording on the cards is asked for only if the range of the prediction crosses the stop rule.
- First look at the counts (10 experts a token assumed, rows independent): with 9,200 instead of 5,700 experts on the engine card, 19 % instead of 34 % of the calls leave it. At 4 rows and more practically every layer still has such a call. The hand-over therefore stays, and skipping the publish in layers without a call gains nothing on Flash-Next. The upper bound of 3 ms a step in RSC58 section 6 is too high. What can be gained is less load on the helpers, against more work on the engine card.
- Step 1: codex-rum64-212; review: bigcherry-3.

2026-12-25, correction from codex's check of the owner map: on flashnext-4gpu the two XTX helpers serve 37.1 of 40 expert calls in an active layer of a four-row step. The layout gives them the busiest experts; the engine card does not hold them. The first look above assumed that it does, so its shares do not describe this layout. Step 1 uses the real owner map and prices two choices of experts to copy into the engine card: the busiest, and those that lower the slowest card's time most. One recording of at most 15 minutes is agreed if the range crosses 3 %.

2026-12-25, parked by the lead. The calculation gives -0.4 to +1.4 ms a step with one client and 0 to +6.7 ms with eight on an empty cache, and less than 3 % with a full one. One remaining step: the recording of 15 minutes that decides it, bigcherry-4, when the lead takes it up again. The logging build and the script that checks it are being prepared by codex.

2026-12-27: the private route recorder for the helper is kept as [a diff](../../../evidence/2026-12-27-unmerged-branches/rsc62-route-trace.diff).

## Change Log

- 2026-12-25T09:35:30.595773+00:00 (created-by): Created by agent
- 2026-12-25T09:40:45.102381+00:00 (updated-by): Updated: section:notes
- 2026-12-25T09:46:27.717314+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.939502+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.248576+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:13.262124+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:18.803494+00:00 (state-transition): State: pending → superseded
