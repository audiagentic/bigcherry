---
id: NCK30
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2027-01-02T17:11:02.709121+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P2
---

# NemoChonk: a block drafter in place of the built-in one

## Description

Plan only, from reading a community fork (Radiance Omni, commit 80c631ccf, Apache 2.0). Nothing of it was run.

NemoChonk drafts up to three tokens with its built-in drafter, one pass for each token. A block drafter proposes all of them in one pass. `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` is one made for this model. The model still checks every draft, so the output rule stays the same.

**Expected gain: 0 to 7 % with one client, 0 to 4 % with four or eight.** The fork reports +7.0, +4.2 and +3.1 % with three drafts, and prompts of 8K 2.5 % slower. That was on two R9700 with direct card-to-card transfer, which we do not have. Our drafter is already adaptive and coupled, so some of that gain may be used up.

**Cache: unknown for us.** The fork reports 29 % more tokens, with a file 1.01 GiB smaller and another cache format. Our cache limit is set by the fullest of three cards, so step 2 works it out.

**Needs the owner's approval for a download:** 1.04 GiB, under the licence of the base model (Mistral open-weight licence, not Apache).

## Steps

1. [ ] **Source check, no cards, no download.** 2.14.0 can run a block drafter on this model, but only one that reads whole blocks (the TensorFold kind). This one reads the input of chosen sublayers and the final output (`tap_mode: readout`, layers 5, 21, 39, 57 and 72). 2.14.0 does not know that mode, and would refuse layer 72 or read the wrong layers. List the edits, and the drafter's kernels (16 query and 2 key heads, window 2,048) missing on the XTX.
2. [ ] **Memory, no cards.** Drafter at 8 bits, whole on each card as 2.14.0 places it by default, against the built-in drafter and its cache. Report the cache tokens for the production shares.
3. [ ] **Stop here** if a card loses cache or a kernel family is missing. Otherwise ask for the download.
4. [ ] **Build:** the tap mode as a patch, and the drafter added to a copy of our model file at 8 bits.
5. [ ] **One start** of the production layout with each drafter: 1, 4 and 8 clients, code and prose, and one 64K prompt. Record tokens accepted in a step, step time, tokens a second and cache tokens. Repeat in both orders only on a gain.
6. [ ] One recommendation to the owner.

## Detailed Solution & Technical Design

Three drafts, not the 15 the drafter can make: the fork found 3 faster than 7 and 15. Its author gives 3.09 accepted tokens a step at 15 drafts against 2.43 for the built-in drafter at 3; with 3 drafts the difference is smaller.

The drafter shares the model's 8-bit output matrix. The fork also offers a 2-bit copy of it for the first choice of candidates; leave that out unless the 8-bit one is too slow. Weights stay at 8 bits and the cache at 16/8.

The drafter keeps its own small cache with a fixed window, so a resumed conversation needs its rows in the snapshot, as on the 27B (`checkpoint-draft-window`).

[NCK29](NCK29.md) (short vocabulary for the built-in drafter) has no use if this one wins.

## Code Samples & Guidance



## Files

- one patch package for `arch/mistrallarge5`, only after step 3
- `layouts/radiance/production/nemochonk-tp3-xtx.yaml`, only after the owner agrees

## Validation

- Greedy answers without drafting and with each drafter are the same, except near ties already known.
- A resumed conversation accepts as many drafts as a fresh one.
- Paired runs in both orders if the first shows a gain.

## Effort & Risk

Medium. About a day for the patch and the file, half an hour of cards. Risk: the wrong layers feed the drafter and it only looks like a weak drafter; compare the accepted tokens with the author's table first.

## Standards



## Acceptance Criteria

- [ ] Speed at 1, 4 and 8 clients, prompt speed and cache tokens are recorded against the production drafter, or the item is closed at step 3 with the reason.

## Notes



## Change Log

- 2027-01-02T17:11:02.709121+00:00 (created-by): Created by bigcherry-3
- 2027-01-02T17:11:51.702717+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
