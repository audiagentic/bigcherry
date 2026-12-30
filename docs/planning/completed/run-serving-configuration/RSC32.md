---
id: RSC32
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-12-02T05:52:45.662727+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
priority: P3
---

# Soak recall prompts the model misreads or over-answers (follow-up, not a gate)

## Description

**Merged into [RSC44](../../completed/run-serving-configuration/RSC44.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

In the RSC30 scaled soak (8 segments, 600 returns) 9 returns were not scored right; they are three prompts each returned three times with the same text whether the conversation was cold or restored, so none is a restore effect. They are kept here to revisit and resolve. Evidence: docs/evidence/2026-12-02-rsc30-ram-cache-fullsize (soak section) and the soak run records; the driver is in the lab folder merged with the reuse-pressure-72 workload.

## Steps

1. Segment 2, conversation 3: the planted setting was 26 and the model answered 2026 in every return (cold and restored): reproduce on the same prompt with the tier off and in chat mode (the soak used raw completions with no chat template); decide whether the question needs rewording (a bare number asked beside date facts) or whether it is the model. 2. Segment 2, conversation 0: the model answered 48 (correct) then quoted a log line containing numbers that look like planted values; the scorer penalised it. Decide the final-answer cut for raw mode (first role marker or special token, skipping a leading marker) and whether the question should ask for the answer only; re-score with the final rule. 3. Segment 3, conversation 9: the model answered 14 (correct) then quoted the next question; the cut rule did not stop at it. Same fix as step 2. 4. Make the soak scorer part of the lab driver with its own tests: cut rule, expected-value match, other-planted-value check, near-miss definition, invalid for truncated or empty, keeping the raw completion text so a reviewer can re-score. 5. Re-run the three prompts cold and restored after the changes and record the result.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Same prompts cold and restored give the same verdict; the scorer tests cover each of the three cases above.

## Effort & Risk



## Standards



## Acceptance Criteria

The three prompts are either right under a justified scorer and wording, or recorded as a model limitation with the evidence; none of this gates the RAM cache.

## Notes

2026-12-19 DEFERRED (owner approved). Resume with the next RAM-cache soak run and fold the scorer fixes into the driver then.

## Change Log

- 2026-12-02T05:52:45.662727+00:00 (created-by): Created by agent
- 2026-12-02T05:53:01.942550+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T07:41:34.089915+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:34:25.650344+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:14.948037+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:20.463359+00:00 (state-transition): State: pending → superseded
- 2026-12-30T04:56:28.355538+00:00 (updated-by): Updated: section:description
