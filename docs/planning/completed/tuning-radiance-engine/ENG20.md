---
id: ENG20
order: 0
plan: tuning-radiance-engine
state: completed
created-at: '2026-12-09T05:42:53.591303+00:00'
breadth: ''
skill: basic
created-by: bigcherry-1
work: S
priority: P1
---

# Qwen4 draft tokens: try more than 3 on the shipped config, as 27B went 3 to 7 (canary first, then ABBA)

## Description

Qwen4 decodes about 200 tok/s with 3 drafts, 13.2 ms a step and 2.6 tokens a step; the 27B gained 30 to 45 percent going from 3 to 7 drafts. Try more draft tokens on Qwen4, settings only, with draft-short-from as on the 27B.

## Steps

1. Canary on the installed release: arm_yaml settings num-speculative-tokens 5 and 7 (and draft-short-from 2), one prompt, check start and text. 2. If a canary shows a signal, ABBA over four prompts plus an eight-stream load, decode and prefill separate, tokens per step and ms per step. 3. If it wins with no regression, change the shipped Qwen4 configs and variants and regenerate fixtures as for the 27B (PR 2522).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Evidence: docs/evidence/2026-12-09-qwen4-draft-count (IQ4R tp2: depth 7 wins code +30% and four requests together +5 to +14% but loses explain, reason, story and the long prompt by 9 to 33%; depth 5 did not start); docs/evidence/2026-12-14-qwen4-tp2-xtx-contexts (depth 1/3/7 = 9.43/10.76/12.19 ms a step, 1.74/2.71/2.81 tokens a step, depth 3 stays); 2026-12-16 Qwen4 IQ8R window (depth 4 does not plan: the measuring engine fails with 4 speculative tokens; the merged DFlash2 drafter takes 3 or 7 only).

## Effort & Risk



## Standards



## Acceptance Criteria

Met: per-prompt results for 3 and 7 drafts recorded on the shipped IQ4R tp2 config and a plan failure for depths 4 and 5 recorded; the shipped default stays 3 because 7 regresses four of six prompts. Load-adaptive depth remains VTP40 / ENG02 territory; no further settings-only depth test exists for Qwen4.

## Notes

Supersedes the open question of whether tree work (ENG12 to ENG16, RSC37) is needed: a chain depth test is far cheaper.

Screening result 2026-12-09 (docs/evidence/2026-12-09-qwen4-draft-count): on the shipped qwen4-tp2-xtx-iq4r, 7 drafts win code (+30%) and four requests together (+5 to +14%) but lose explain, reason, story and the long prompt (-9 to -33%); 5 drafts did not start (engine incomplete plan, not investigated). Shipped default stays 3. Open: why 5 fails to start; whether a depth between 3 and 5 or load-adaptive depth (VTP40) helps; chosen text differs between 3 and 7 drafts on all six requests (27B: 3 of 12), unexplained.

## Change Log

- 2026-12-09T05:42:53.591303+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T05:43:55.309287+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T05:49:53.078849+00:00 (updated-by): Updated: section:notes
- 2026-12-15T20:15:15.325543+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-15T20:15:20.649343+00:00 (state-transition): State: pending → completed
