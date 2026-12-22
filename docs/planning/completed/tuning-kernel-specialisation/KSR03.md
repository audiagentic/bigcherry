---
id: KSR03
order: 0
plan: tuning-kernel-specialisation
state: superseded
created-at: '2026-12-21T12:44:35.247462+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
---

# Refactor kernel libraries and retire redundant implementations

## Description

Migrate noncompliant implementations to native Radiance extensions/plugins/kernel libraries where possible. Existing RUM26/32/55/62 retain scoped ownership.

## Steps

S1 first consolidation: compare libr3d-bc and libr4d-bc had_quant_act_fp8.hip wrappers and their CMake/registry callers. Both call upstream rad_quant_act_fp8(..., true). Extract only shared wrapper/body if build inputs permit; preserve per-arch shim guards, symbols, constraints, priorities and fallback. Then audit w4_gemv_row.hip: already shares libr2d-bc/r2_w4_gemv_launch.h; do not duplicate compute, preserve base row and capacity-vs-live-M admission. Move any shared header to a neutral owner only with all callers and build identity inputs updated. Use RUM55 for patch migrations and RUM26 for private helper retirement. Demonstrate model-specific library only for a measured distinct fused path; no forced library per model.

## Detailed Solution & Technical Design

Use existing native ordered kernel libraries: build and register an owned row against pinned ABI with constraints, priority and layout/fallback inherited where applicable; list ahead of stock only for qualified configs. If a model-specific library is justified, use component.toml, CMake registration/exports, engine.toml build identity inputs, recipe/release membership and config library order; no custom loader. Validate card-free row table/ABI, compile affected targets, layout and scratch equality, selected AND issued row including fallback, byte/logit parity and leased workload A/B. Remove duplicate callers/units only in the same qualified migration. Preserve native fallback for unsupported shapes; exceptions need evidence.

## Code Samples & Guidance



## Files

engines/radiance/components, patches, recipes/configs, docs/evidence and owning plans

## Validation

Existing qualification and regression gates; lease before GPU work.

## Effort & Risk



## Standards



## Acceptance Criteria

Selected/issued row proof, numerical parity and leased performance gates; redundant code removed with evidence; exceptions documented.

## Notes



2026-12-22 (AEDT) superseded by KSR05 (one kernel-layout plan, lead's decision); open steps moved there.

## Change Log

- 2026-12-21T12:44:35.247462+00:00 (created-by): Created by agent

## Reviews

- RV9847
- RV9852
- 2026-12-21T13:25:05.286153+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T13:42:46.981962+00:00 (updated-by): Updated: section:steps
- 2026-12-21T13:44:13.186985+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-22T02:24:15.124344+00:00 (state-transition): State: pending → superseded
