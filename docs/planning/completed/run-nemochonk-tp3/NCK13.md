---
id: NCK13
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-21T18:51:10.100275+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P1
work: L
---

# Trace TP3 drift against TP1 and isolate reduction, architecture and routing effects

## Description

Isolate numerical drift and test the user-approved NCK07 paired gate. Keep the original direct TP3 versus TP1 metrics as diagnostics.

## Steps

1. Under the GPU lease reproduce the R9700 TP1 self-control and BF16 TP3 A then B on the identical IQ8R head, model digest, build, corpus, chunk size and exact wire. Disable drafts, helpers and pipelining. Record the first different block, tensor, rank and token.
2. Trace the first GDP mixer before and after its output projection, reduction and wide residual. Compare TP1 with a single-device replay of the TP3 partition, rounding points and summation order. Compare identical input tiles on gfx1100 and gfx1201 with a common arithmetic implementation.
3. Independently test FP32 local accumulation, FP32 transport and reduction with one final BF16 cast for GDP, dense, shared and routed latent outputs. Compare full and sharded FC2, including single-owner FC2. Measure extra link traffic, memory and latency.
4. Capture router scores, top-10 IDs and weights, tenth-to-eleventh margins and first changed membership per token and layer. Replay reference routes to distinguish amplification from the initial error. Check for disagreements between ranks.
5. Retest the smallest effective correction in A then B. Isolate BF16/I8 against the same TP3 BF16 control separately. Include coding, reasoning and long-context retrieval checks.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Radiance Nano architecture and collective patches, gfx1100 and gfx1201 kernel components, tools/lab/radiance/nck07_trial.py and docs/evidence/.

## Validation

Compare identical teacher-forced positions and per-layer errors, mean KL, p99.9 KL, top-1, PPL, 100 raw first-token ID and score repeats, prefill and decode. Test 32K, 262K and 1M cold retrieval for finalists.

## Effort & Risk



## Standards



## Acceptance Criteria

Publish reproducible traces, controlled comparisons, the paired mean KL and top-1 intervals from NCK07 and a correction or bounded unresolved cause. Report tail KL independently. Distinguish repeatability defects from differences between layouts.

## Notes

Targeted LDS wait restored stability across all 96 live rank/block projection checks. Forcing identical router decisions reduced relative error but left residual differences. 16-document paired gate passed. Keep direct TP1 distance as diagnostic. See docs/evidence/2026-12-22-nemochonk/README.md.

Both 2.12 GDP and INT8 paths passed the compiled LDS audit. All 5538 functions with barriers checked clean after the GDP tail correction. The 16-document quality result was reproduced on 2.12. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T18:51:10.100275+00:00 (created-by): Created by codex
- 2026-12-21T19:08:00.836067+00:00 (state-transition): State: pending → in_progress
- 2026-12-22T04:07:31.716774+00:00 (updated-by): Updated: section:description, section:acceptance_criteria
- 2026-12-22T04:45:31.435660+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:14:40.407687+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:14:55.372339+00:00 (state-transition): State: in_progress → completed
