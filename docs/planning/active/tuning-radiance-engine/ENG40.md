---
id: ENG40
order: 0
plan: tuning-radiance-engine
state: pending
created-at: '2027-01-02T17:11:02.802414+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P2
---

# Flash-Next: a block drafter in place of the built-in one

## Description

Plan only, from reading a community fork (Radiance Omni, commit 80c631ccf, Apache 2.0). Nothing of it was run.

Flash-Next drafts up to four tokens with its built-in drafter, one pass for each token. `incoai/Qwen3.8-Flash-Next-DFlash2` is a block drafter for this model and proposes up to seven in one pass. The model still checks every draft, so the output rule stays the same.

**Expected gain: about 10 to 20 % in replies, if it carries over to our layout.** The best evidence is the drafter's own model card: 13 to 24 % faster than the built-in drafter with one client and 17 to 23 % with eight, both with three drafts, on one NVIDIA card. The fork reports +19 % with one client, +55 % with four and +41 % with eight on two R9700, but its two sides also differ in cache format and other settings, so those figures do not show the drafter alone. Our layout has adaptive depth and a tree check, which the compared versions lack.

**Needs the owner's approval for a download:** 1.12 GiB, Apache 2.0.

## Steps

1. [ ] **Source check, no cards, no download.** Confirm the missing part in 2.14.0 (below), that the drafter's kernels exist for the R9700, and that drafting works with experts on helper cards and with the tree check.
2. [ ] **Memory, no cards.** The drafter at 8 bits on the R9700, less the built-in drafter that it replaces. Report the change in cache tokens.
3. [ ] Ask for the download.
4. [ ] **Build:** the tap mode as one small patch, and the drafter added to a copy of our model file at 8 bits.
5. [ ] **One start** of `flashnext-4gpu` with each drafter: 1, 4 and 8 clients, code and prose, one 64K prompt. Three drafts first, then up to seven with adaptive depth. Record tokens accepted in a step, step time, experts computed away from their card and cache tokens. Repeat in both orders only on a gain.
6. [ ] One recommendation to the owner.

## Detailed Solution & Technical Design

**What 2.14.0 has.** It runs block drafters on this model family, and feeds them the input of the next layer's attention. That suits the Qwen4 drafter we use. This drafter was trained on something else: the average of the model's four parallel streams after layers 5, 15, 25, 35 and 45. 2.14.0 has no setting for it, and with the wrong input the fork measured 21 to 41 % slower than the built-in drafter. So do not test it without the patch.

**The patch.** Read `draft.dflash_config.tap_mode` from the model file. For `hc_mean`, average the four streams once a layer is complete, with the existing `pool_rows` operation at k = 4. Two places need care: a layer that joins its write with the next layer's read must not do so at a tapped layer, and the n-gram table adds into the stream at one layer, so the average must be taken before that. Files without the setting stay exactly as they are.

**What may differ for us.** More drafts a step means more different experts a step, and most of ours are on helper cards. Step time decides, not accepted tokens.

Weights of the drafter at 8 bits, cache int8 as today. The fork's other cache formats are not part of this.

## Code Samples & Guidance



## Files

- one patch package for `arch/qwen4exp_fp8`, only after the download is approved
- `layouts/radiance/production/flashnext-4gpu.yaml`, only after the owner agrees

## Validation

- Greedy answers without drafting and with each drafter are the same, except near ties already known.
- Accepted tokens in a step come near the drafter's own table (2.8 to 3.3 with three drafts) before any speed is judged.
- Qwen4 with its block drafter builds the same program as before the patch.
- A resumed conversation accepts as many drafts as a fresh one.

## Effort & Risk

Medium. The patch is small, about a day with the file and tests; half an hour of cards. Risk: the gain is lost in helper traffic.

## Standards



## Acceptance Criteria

- [ ] Speed at 1, 4 and 8 clients, prompt speed and cache tokens are recorded against the production drafter, or the item is closed with the reason.

## Notes



## Change Log

- 2027-01-02T17:11:02.802414+00:00 (created-by): Created by bigcherry-3
- 2027-01-02T17:11:51.793273+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
