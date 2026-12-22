---
id: MEN05
order: 5
plan: run-multi-engine
state: deprecated
created-at: '2026-10-08T20:36:28.043533+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P3
work: M
---

# Cross-engine quality check: same prompts, comparable distributions

## Description

Cross-engine speed comparisons require quality evidence tied to exact engine/source, model checkpoint and pack semantics, tokenizer, quant, KV, context, MTP and sampling. Logit/top-k metrics apply only where outputs are numerically comparable; unmatched quant/model arms require task-quality reporting and must not be presented as a quant-neutral engine comparison.

## Steps

1. Record source/build/ABI, model/checkpoint and pack digests, tokenizer and prompt IDs, quant/KV/context, effective feature state and MTP settings for every arm. Label MATCHED or UNMATCHED.
2. For comparable logits, measure finite outputs, next-token/top-1 agreement and TV/KLD against an explicit reference build/model at several context depths. Keep existing llama.cpp fidelity reproduction as a separate regression check.
3. Run fixed greedy and sampled continuations with temperature/top-k/top-p and RNG policy recorded. Include cold/warm and multi-turn cases where relevant.
4. For MTP, record requested and active depth, proposed and accepted tokens per step/distribution, verification cost and effective target tokens/s; requested MTP is not evidence it was active.
5. Compare a fixed set of realistic coding-agent tasks with blinded or rubric-based correctness, solve/refusal/error rate and end-to-end time-to-solution. For unmatched quant/model arms report a quality/performance tradeoff, not an engine speed ratio.
6. Attach the quality record to every paired speed result; report repetitions and dispersion.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/flash-next/flash-fidelity.sh, tools/lab/reference-vllm/

## Validation

Existing llama.cpp fidelity reproduction reports model/build, top-1 and TV/KLD. New records include exact arm identity, comparability label, sampling/RNG, MTP activation and accepted-token distribution, and coding-task scoring/time-to-solution. Invalid/nonfinite output fails the run.

## Effort & Risk



## Standards



## Acceptance Criteria

Every cross-engine performance comparison is accompanied by quality data bound to immutable arm identity. Comparable logits include top-1 and TV/KLD. Sampled generation, MTP behavior and realistic coding-task outcomes/time-to-solution are measured where applicable. Unmatched arms are reported explicitly without quant-neutral speed ratios.

## Notes

Independent of MEN03: can start as a plain lab script using the two existing launchers.

2026-11-30 RV4800: consume matched Radiance numerical evidence from RAD08. MEN05 retains cross-engine comparability, TV, task quality, speculation/generation and unmatched-arm reporting; no new parser or generic cross-engine KLD threshold.

2026-11-30 RV4862: historical Strata external comparison BCOP37 deprecated (bad output and unmatched coherent model), MEN29 completed metric schema not engine adoption. Only if supported external current engine is separately authorized, reuse exact native artifact/tokenizer/quant/workload and independent quality/evidence rules here; no inference from RAD49 topology. Preserve license/source provenance for any adopted technique. No new Strata qualification obligation.

2026-12-15 parked (owner direction 2026-12-15): multi-engine is not part of the programme; cross-engine quality comparison needs a second engine in service.

2026-12-22 (AEDT): closed as llama.cpp work. The comparison needs the llama.cpp arm, paused by the owner (docs/planning/LLAMACPP_PAUSE.md). Not met, not waived. Radiance numerical quality is owned by RAD08.

## Change Log

- 2026-10-08T20:36:28.043533+00:00 (created-by): Created by agent

## Reviews

- RV4236
- 2026-11-20T02:20:43.995620+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- RV4800
- 2026-11-30T01:02:48.238668+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:51:20.792921+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:52:38.818433+00:00 (updated-by): Updated: priority='P3', section:notes
- 2026-12-18T08:40:54.005659+00:00 (state-transition): State: pending → deferred
- 2026-12-21T23:33:23.819449+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:33:29.583196+00:00 (state-transition): State: deferred → deprecated
