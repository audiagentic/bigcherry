---
id: GLM16
order: 9
plan: run-glimmer-tp3
state: completed
created-at: '2026-12-27T11:54:34.347278+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P2
work: M
---

# Glimmer on three cards: faster decode steps at many clients

## Description

The production Glimmer layout sets `ts_coded_min=524288`. [Coded exchange](../../../evidence/2026-12-29-glm16-exchange/README.md) improved eight-client code review throughput by 2.48% and 6.03% in opposite orders. Shared capacity fell by 2,064 tokens to 2,426,400 and pinned exchange buffers grew from about 501 to 869 MiB. The 2140.0.0 serving screen closed the separate 32-row exchange trial.

## Steps

1. [x] Check coded exchange on three cards with short drafting. Both orders tested on 2130.9.0. The threshold of 524,288 elements needs 79 rows at width 6,656. Only steps carrying prompts can reach it.
2. [x] Close the size-specific exchange trial. The [2140.0.0 grid and serving screen](../../../evidence/2026-12-29-glm16-exchange/grid.md) found adjacent grid wins at 32 and 36 rows. The private 32-row serving arm was slower in the first order and 0.194 ms faster in the reverse order. It missed the repeatability rule. The link probe is closed for this range.
3. [x] Close the two-group replay at today's maximum of 32 rows. The earlier replay lost 1.9 ms at 48. Reopen at 56 rows or more.
4. [x] Park the local junction until the kernel is touched again. Its best observed saving was 78 µs across 104 junctions.
5. [x] Leave the native IQ8R selector with [GLM11](../../active/run-glimmer-tp3/GLM11.md). Keep upstream until the alternative wins across the shape range.

## Detailed Solution & Technical Design

At 32 rows 8×8 saved 6.28–11.30 µs per call over 4×2. With 105 calls this could save 0.66–1.19 ms, but the calls were back to back. It also won at 24 and lost at 8, 16 and 40. The 20- and 28-row points remain unknown. The existing low piece count stops at four and the block count is shared across sizes. The library builds from upstream, so test again after the upgrade before adding controls.

### Earlier design and bounds

The measurements, the engine design of the two groups and the pseudocode of the junction are in [GLM15](../../completed/run-glimmer-tp3/GLM15.md). Only what decides the steps is repeated here.

| Step | Known | Expected |
|---|---|---|
| 1 | Used only for exchanges that run alone. Pinned host memory for the exchange grows from 468 to 823 MiB, all cards together | 3.9 % more tokens at eight clients with mixed prompts; a decode-only step stays as it is |
| 2 | One direction of the link gives 6.6 to 7.0 GB/s. In a launch of up to about 1.3 MB both directions together give no more than that; beyond it the card reaches 11 to 12.6 GB/s. A decode exchange moves 0.4 to 0.9 MB on this card | A full overlap would save up to about 3 ms at 32 rows and 8 ms at 64. An upper bound, not a forecast |
| 3 | Replay of the whole decode trunk: 1.8 to 2.1 ms less at 64 rows, 1.2 less at 56, 1.9 more at 48. The halves give the bytes of ordinary batches of the same clients | 2 to 3 % with eight clients, nothing with four |
| 4 | 104 junctions: 56 µs slower at 8 rows, 78 µs faster at 32, 42 µs slower at 64 | About 0.1 ms between 17 and 48 rows |

Exchange code goes into the exchange library of KSR13, not into libr3d-bc or a patch of libr4d.

Step 3 keeps one scheduled batch, one admission, one output head, one sampler and one commit. It cuts only the trunk of a pure verification step, at the client boundary nearest to half, from `min_rows` rows. The cut follows from the batch alone, so the cards need no extra meeting.

No model name, card or slot in a rule: what applies follows from the measured rows and rates.

## Code Samples & Guidance



## Files

- layouts/radiance: the three-card Glimmer layouts (step 1)
- engines/radiance/components/kernel-shared/exchange (from KSR13): exchange forms
- a new engine patch for step 3
- libr3d-bc and libr4d-bc: the junction row, if step 4 is built

## Validation

The coded pair and its reverse used stock power, identical inputs and a known-answer canary. On 2140.0.0 the unstamped grid used 200 calls per setting in each order, taking the slowest rank for each call. It passed 120 byte checks per rank plus a check after each timed arm. The A/B/B/A serving screen used the same private build and stock power for all starts. Both B starts logged the 8×8 band on all three ranks. All four starts answered correctly and stopped cleanly. The easy-step change failed the requirement to beat repeat spread in both orders. Code-review throughput stayed within repeat spread.

## Effort & Risk

Steps 1 and 2 are minutes of card time. Step 3 is the large one: it changes the engine's step, and its gain is small and only near full batches. Step 4 is small. If XTX kernels become faster, step 3 gains less, which is why its replay is repeated first.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- docs/reference/patches/PATCH_AUTHORING.md

## Acceptance Criteria

- Each step has shipped limited to where it wins, or is closed with the measurement that shows why.
- No client count is slower than before beyond the spread, answers are right and nothing faults.
- The three-card figures at one, four and eight clients are recorded beside the two-card ones of GLM15.

## Notes

2026-12-27. Owner: library work and patch reduction come before the speed plans. New work here starts after that; the order is in [KSR05](../../completed/tuning-kernel-specialisation/KSR05.md), "Order across the plans".

2026-12-27. Opened when GLM15 closed, for its steps 6c2, 6d and 6f and for switching on the coded exchange. No new work was added.

2026-12-27, deferred as speed work, by the owner's order: management, deployment and clean-up first. The two link benches of step 2 are out of the queue.

29 December 2026: the repeat of the exchange grid at 20 to 36 rows becomes possible with Radiance 2.14.0 (RUM79).

## Change Log

- 2026-12-27T11:54:34.347278+00:00 (created-by): Created by bigcherry-3
- 2026-12-27T11:55:00.521782+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-27T11:55:27.303935+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:notes
- 2026-12-27T12:20:41.638023+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.074661+00:00 (state-transition): State: deferred → pending
- 2026-12-28T11:53:48.674334+00:00 (updated-by): Updated: order=16
- 2026-12-28T23:40:36.091393+00:00 (updated-by): Updated: order=8
- 2026-12-29T01:03:11.562874+00:00 (state-transition): State: pending → in_progress

## Reviews

- RV9896
- 2026-12-29T01:12:54.481890+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation
- 2026-12-29T01:12:54.636642+00:00 (state-transition): State: in_progress → deferred
- 2026-12-29T05:56:27.028986+00:00 (updated-by): Updated: section:description
- 2026-12-29T10:24:20.753547+00:00 (updated-by): Updated: order=9, section:notes
- 2026-12-29T17:32:07.680585+00:00 (state-transition): State: deferred → pending
- 2026-12-29T17:35:01.680054+00:00 (state-transition): State: pending → in_progress
- RV9900
- 2026-12-29T18:27:02.704681+00:00 (updated-by): Updated: section:description, section:steps, section:validation
- 2026-12-29T18:27:07.290374+00:00 (state-transition): State: in_progress → completed
