---
id: KSR04
order: 0
plan: tuning-kernel-specialisation
state: pending
created-at: '2026-12-21T12:44:46.153248+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
---

# Specialise and fuse execution across supported models

## Description

All KSR01 targets equal. Select measured bottlenecks, use KSR02 findings and KSR03 library boundaries.

## Steps

Develop shape and architecture-specific fused paths for decode, prefill, speculation and distributed execution. Reuse native extensions/plugins and shared primitives. Benchmark individually and end-to-end; retain native fallback where supported. Use existing qualification and tuning mechanisms.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components, patches, recipes/configs, docs/evidence and owning plans

## Validation

Existing qualification and regression gates; lease before GPU work.

## Effort & Risk



## Standards



## Acceptance Criteria

Promoted variants show measured gains, correctness, speculative acceptance where relevant, hardware/layout compatibility and no unrelated regressions.

## Notes

## Change Log

- 2026-12-21T12:44:46.153248+00:00 (created-by): Created by agent

## Reviews

- RV9848
