---
id: ENG41
order: 0
plan: tuning-radiance-engine
state: pending
created-at: '2027-01-02T17:11:02.885588+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P2
---

# Image encoder on one card instead of every card

## Description

Plan only, from reading a community fork (Radiance Omni, commit 80c631ccf, Apache 2.0). Nothing of it was run. No download needed.

With several engine cards, Radiance 2.14.0 keeps the whole image encoder on every card and runs it on every card. Only the first card's result is used. The fork loads and runs it on the first card only.

**Expected gain, without slower pictures:**

| Layout | Today | With one encoder |
|---|---|---|
| Qwen4 on three cards | 852 MiB on each card | 852 MiB free on two cards; more cache only if one of those two sets the limit |
| 27B on three cards | 879 MiB on each card | about 35,000 more cache tokens (4 %), if the R9700 is not the card that keeps it; it sets the limit |
| NemoChonk, Glimmer | encoder in RAM, read by all three cards at once | no cache gain; pictures may be read faster, as one card instead of three uses the PCIe bus. Not estimated |
| Flash-Next | one engine card | nothing |

The fork reports 852 MiB saved on Qwen4 and 3.24 GiB on Glimmer's second card.

## Steps

1. [ ] **Source check, no cards.** Confirm in 2.14.0 that no other card reads the encoder's output or weights, for Qwen4, the 27B, NemoChonk and Glimmer. Work out the cache tokens each layout gains, and name the card that sets the limit.
2. [ ] **Stop here** if neither Qwen4 nor the 27B gains cache.
3. [ ] **Build** the patch: the rule below, the memory plan, the encoder pass, and the image setting that is written in the start log.
4. [ ] **One start each** of Qwen4 and the 27B, with and without: a small and a 2048 x 2048 picture, time to the first token, the pause of a running reply, cache tokens. Then the same pictures on NemoChonk and Glimmer.
5. [ ] If pictures get faster with the encoder in RAM, look again at [ENG24](ENG24.md) and step 2 of [RUM91](../patching-radiance-upstream/RUM91.md).

## Detailed Solution & Technical Design

**The rule, read from the program and not from a model name.** One card may do it alone when the encoder's operations exchange nothing between cards, use only weights that every card holds in full, and no other operation reads the encoder's buffers or weights. If any of this fails, every card keeps its copy as today.

**Which card.** The fork always takes the first. Our cards are unequal, so the card with the most room left after the experts would be better. 2.14.0 takes the result from the first card in several places; step 1 says what a free choice costs. The first card is enough for the 27B, where the R9700 is not first.

**The pass.** The other cards skip it but must stay in step with the first, also on an error and when a model is unloaded. The picture's rows reach them as now, with the next prompt step.

The result of a picture is the same to the bit, as it already comes from one card.

## Code Samples & Guidance



## Files

- one patch package for the memory plan (`core/place/planner.cpp`) and the encoder pass (`core/engine_mm.cpp`), only after step 2
- the image text in the features page and the model pages, in the same pull request

## Validation

- Picture answers are identical with and without.
- The start log's memory for each card matches the plan.
- An error during a picture ends that request and leaves no card waiting.
- Text-only requests are as fast as before.

## Effort & Risk

Medium. One to two days, half an hour of cards. Risk: a card waits for a pass that the others skip; the error test covers it.

## Standards



## Acceptance Criteria

- [ ] Cache tokens and picture times are recorded for each layout that gains, or the item is closed at step 2 with the reason.

## Notes



## Change Log

- 2027-01-02T17:11:02.885588+00:00 (created-by): Created by bigcherry-3
- 2027-01-02T17:11:51.904622+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
