---
id: GLM16
order: 8
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-27T11:54:34.347278+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P2
work: M
---

# Glimmer on three cards: faster decode steps at many clients

## Description

**Queued, 29 December 2026.** Step 1 comes first: one start with the coded exchange on. A change of the production layout needs the owner.

Three-card Glimmer with the 16/8 cache is in production ([GLM15](../../completed/run-glimmer-tp3/GLM15.md)). It holds 55 % more shared cache than two cards, and at four and eight busy clients it is slower: 59.5 against 53.6 ms a step at eight. What could still make it faster was open when GLM15 closed and continues here. The owner's order is three cards ahead of two; any repeatable gain ships.

Review: bigcherry-3.

## Steps

1. [ ] **Switch the coded exchange on** (GLM15 6c, #3912) in the three-card layouts: `ts_coded_min=524288`, once a release has it. Served A B B A on this layout: 561 to 564 against 541 tok/s at eight clients with mixed prompts, everything else level. No new measurement; one start to see `coded3 rank=` on all three cards. bigcherry-4.
2. [ ] **Link of the R9700** (GLM15 6c2). Two benches are built and wait for a free gap; neither loads a model. The probe shows why the card sends and receives in turn until about 1.3 MB of a launch have passed. The exchange bench compares four blocks with two and eight pieces and eight blocks with eight, with and without reading both peers first. Then decide: a change of the exchange, a setting, or closed. codex-nck13; cards bigcherry-4.
3. [ ] **Two overlapping groups of clients in decode** (GLM15 6f). Engine version, off by default. After KSR13 and the XTX decode kernels; first one more replay on that build at 56 and 64 rows, because faster kernels move the point from which it pays. codex-rum64-212; cards bigcherry-4.
4. [ ] **Local junction** (GLM15 6d, #3873): post norm, residual and the next norm in one launch, only at the row counts where it wins. After step 2. codex-nck13.

5. [ ] **IQ8R at 17 to 64 rows on the XTX**, from [GLM11](../../active/run-glimmer-tp3/GLM11.md): one rule on M, N, K and alignment that picks the shapes where the native kernel wins. Figures and commits are in GLM11's notes.

## Detailed Solution & Technical Design

The measurements, the engine design of the two groups and the pseudocode of the junction are in [GLM15](../../completed/run-glimmer-tp3/GLM15.md). Only what decides the steps is repeated here.

| Step | Known | Expected |
|---|---|---|
| 1 | Used only for exchanges that run alone. Pinned host memory for the exchange grows from 468 to 823 MiB, all cards together | 3.9 % more tokens at eight clients with mixed prompts; a decode-only step stays as it is |
| 2 | One direction of the link gives 6.6 to 7.0 GB/s. In a launch of up to about 1.3 MB both directions together give no more than that; beyond it the card reaches 11 to 12.6 GB/s. A decode exchange moves 0.4 to 0.9 MB on this card | A full overlap would save up to about 3 ms at 32 rows and 8 ms at 64. An upper bound, not a forecast |
| 3 | Replay of the whole decode trunk: 1.8 to 2.1 ms less at 64 rows, 1.2 less at 56, 1.9 more at 48. The halves give the bytes of ordinary batches of the same clients | 2 to 3 % with eight clients, nothing with four |
| 4 | 104 junctions: 56 µs slower at 8 rows, 78 µs faster at 32, 42 µs slower at 64 | About 0.1 ms between 17 and 48 rows |

Step 2 decides in this order:

```text
probe on the R9700: rate of each piece, distance between the blocks,
                    same bytes again in one place, pauses between launches
  blocks drift apart     -> start them with that offset; bench on three cards
  clock or link state    -> does it survive the pauses of a decode step? if not, closed
  neither                -> closed: the limit of this card or slot in short transfers
exchange bench:           -> a grid that is faster in both orders at 24 to 64 rows
                             gets a block count of its own for small messages;
                             prompts keep theirs
```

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

Test only what a step touches, on the three-card Glimmer layout.

- Step 1: one start with known answers.
- Step 2: benches without a model. Every output byte is compared on every card. A served A B B A at eight clients only if a form wins.
- Step 3: host tests for the cut and the fallback; bytes of both halves against ordinary batches; a cancel with reused pages; 50 replays. Then one served A B B A at one, four and eight clients with known answers.
- Step 4: bytes on both cards, then the chained time beside the three launches in both orders.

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

## Change Log

- 2026-12-27T11:54:34.347278+00:00 (created-by): Created by bigcherry-3
- 2026-12-27T11:55:00.521782+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-27T11:55:27.303935+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:notes
- 2026-12-27T12:20:41.638023+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.074661+00:00 (state-transition): State: deferred → pending
- 2026-12-28T11:53:48.674334+00:00 (updated-by): Updated: order=16
- 2026-12-28T23:40:36.091393+00:00 (updated-by): Updated: order=8
