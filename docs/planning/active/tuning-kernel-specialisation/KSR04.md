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

Profile each equal target before selecting fusion: Qwen4 35B attention/expert preparation; Qwen3.8 27B IQ8R/GDN/TP; FlashNext grouped experts and handoff; Glimmer 1.5 window attention/KV/FFN; NemoChonk MXFP4/GDP/latent reduction. Qualify upstream fused quant, QK norm/rope/gate, collective fusion, GDP and MXFP4 rows before replacements. Record one measured candidate per target.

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
- RV9853
- 2026-12-21T13:25:15.275778+00:00 (updated-by): Updated: section:detailed_solution
