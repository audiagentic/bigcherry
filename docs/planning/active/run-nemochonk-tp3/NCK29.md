---
id: NCK29
order: 34
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-30T04:08:59.169693+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
work: S
priority: P3
---

# NemoChonk: draft over a short vocabulary

## Description

Asked for by the owner on 30 December 2026. Plan only.

NemoChonk's drafter scores all 262,144 tokens of the vocabulary for each drafted token. Most text uses a small part of them. Radiance 2.14.0 can let this drafter score a list of frequent tokens only (`draft-vocab`, `draft-vocab-rows`, 49,152 by default). The model still checks every draft, so the output rule stays the same. A token outside the list cannot be drafted, only written by the model.

**Expected gain: small.** The drafter's output product took 0.3 ms of a step of about 11 ms with one client (NCK26, 23 December). At most about 2 % faster, less what is lost on rare tokens. It is the only production model with this option; the others use block drafters with their own small scoring step.

## Steps

1. [ ] **Token list, no cards.** Count tokens with the model's own tokenizer over the texts of our standard tests and public code, and rank them. Do not use private conversations. Report how many tokens of unseen text 32,768 and 49,152 entries cover, for code, prose and other languages.
2. [ ] **Source check.** A community fork reports wrong draft tokens with this option on several cards after a kernel change, with a large speed loss. Check whether 2.14.0 has the correction.
3. [ ] **One start** of the production layout made for this: list off, 49,152, 32,768. One, four and eight clients, code, prose and one non-English text. Record accepted drafts, step time and tokens a second.
4. [ ] One recommendation. If it wins, the list becomes a data file that belongs to the model, not to the layout.

## Detailed Solution & Technical Design

The option needs `draft-coupling: on`, which the layout has. The list is shared by the three cards in even parts, although our vocabulary shares are not even; the source check must confirm that this is accepted with uneven ownership.

Replaces the short vocabulary in step 5 of [NCK23](NCK23.md).

## Code Samples & Guidance



## Files

- `layouts/radiance/production/nemochonk-tp3-xtx.yaml`, only after the owner agrees
- a small tool for the ranked list, with its test

## Validation

Coverage table from step 1 on text that was not used for the ranking. Greedy answers without drafting and with each list are the same, except near ties already known. Paired runs in both orders if the first shows a gain.

## Effort & Risk

Small. Risk: other languages and rare code names are drafted less well, so test them separately.

## Standards



## Acceptance Criteria

- [ ] The measured change is recorded for 1, 4 and 8 clients.
- [ ] No text type is slower, or the option stays off.

## Notes

## Change Log

- 2026-12-30T04:08:59.169693+00:00 (created-by): Created by bigcherry-3
