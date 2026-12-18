---
id: ENG19
order: 0
plan: tuning-radiance-engine
state: completed
created-at: '2026-12-09T05:42:48.478828+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-1
work: M
priority: P1
---

# Qwen4: baseline the shipped configs and decide the helper setup (200 tok/s) as the shipped one

## Description

The Qwen4 figures we hold (177.7 tok/s current build, 200.2 earlier build, 13.2 ms a step, 459-token prompt, one run each) come from the experimental helper setup, not a shipped config. The shipped Qwen4 configs (qwen4-tp2-xtx-iq4r, qwen4-r9700-iq4r) have no helper. Measure the shipped configs, compare with the helper setup, and decide which becomes the shipped Qwen4 setup.

## Steps

1. Measure the shipped Qwen4 configs on the installed release: decode and prefill separately, one request and several together, a long prompt. 2. Measure the helper setup on the same prompts with graph pruning (PR 2530). 3. Report both and decide; if the helper setup wins, do RUM47 and RHP23 to ship it. 4. Record the numbers in docs/evidence and the workload index.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Closed 2026-12-15 with the decision: the Qwen4 helper setup is not the shipped setup. docs/evidence/2026-12-15-qwen4-helper-layouts measured the helper layouts slower than the same cards without a helper (95 against 229 tok/s on layout a, 96 against 154 on layout b), with KL at the floor after the #2911 fix. The shipped Qwen4 configs (qwen4-tp2-xtx-iq4r, qwen4-r9700-iq4r) stay helper-free. The earlier 200 tok/s figure came from an experimental setup and is not a shipping target.

## Effort & Risk



## Standards



## Acceptance Criteria

Decode and prefill rates for each Qwen4 config recorded (docs/evidence/2026-12-15-qwen4-helper-layouts and the Gate E rows); the decision not to ship the helper setup is written here. Further Qwen4 speed work is the single-engine trunk slices of the consolidated Radiance plan.

## Notes

Prod target is the 27B; Qwen4 is one of the four models that must work.

## Change Log

- 2026-12-09T05:42:48.478828+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T05:43:50.215694+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-15T12:52:22.847312+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-15T12:52:57.887861+00:00 (state-transition): State: pending → completed
