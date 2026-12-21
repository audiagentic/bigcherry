---
id: KSR02
order: 0
plan: tuning-kernel-specialisation
state: pending
created-at: '2026-12-21T12:44:23.995005+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
---

# Audit kernels and upstream extension compliance

## Description

Inventory BC kernels, fused operations, libraries, plugins, patches and pinned upstream equivalents across KSR01 targets and supported GPUs.

## Steps

Record callers, selected/issued rows, format, architecture, model/shape dependencies, upstream equivalent and extension compliance. Classify retain/migrate/relocate/consolidate/replace/retire/specialise. Reconcile RUM26/32/55/62, RCS27, VTP36 and model plans.

## Detailed Solution & Technical Design

Compare production pin and v2.11.0; inventory registered, selected and issued rows separately, including fallback, physical layout and callers. Check Hadamard FP8 wrappers, shared W4 GEMV launcher, private helper kernels, gfx11 rewrites and attention rows. Reconcile GLM05/10/11, NCK03/10, ENG01/21 and existing RUM/RCS/VTP owners. Record evidence and disposition.

## Code Samples & Guidance



## Files

engines/radiance/components, patches, recipes/configs, docs/evidence and owning plans

## Validation

Existing qualification and regression gates; lease before GPU work.

## Effort & Risk



## Standards



## Acceptance Criteria

Tracked inventory covers maintained families and variants, existing owners, gaps, evidence-backed dispositions and candidate library boundaries.

## Notes



## Change Log

- 2026-12-21T12:44:23.995005+00:00 (created-by): Created by agent

## Reviews

- RV9846
- RV9851
- 2026-12-21T13:24:54.758171+00:00 (updated-by): Updated: section:detailed_solution
