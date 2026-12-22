---
id: KSR01
order: 0
plan: tuning-kernel-specialisation
state: superseded
created-at: '2026-12-21T12:44:13.122592+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
---

# Kernel consolidation and architecture specialisation programme

## Description

Equal targets: Qwen4 35B, Qwen3.8 27B, Qwen3.8 FlashNext, Glimmer 1.5, Mistral NemoChonk Nano and Flash. Improve performance and reduce maintained code. Prefer native Radiance kernel libraries, extensions and plugins; allow patches for best performance.

## Steps

S0 (KSR02): card-free inventory at the exact production pin, then one recorded workload per equal target using existing qualification evidence. S1 (KSR03): migrate one audited family through native ordered libraries and retire only proven redundant code. S2 (KSR04): screen one profiled opportunity per target; implement only measured wins. S1/S2 may overlap once that family is audited. Existing RUM26/32/55/62, RCS27, VTP36, GLM and NCK owners retain their implementation scope; KSR tracks cross-family ownership and new gaps.

## Detailed Solution & Technical Design

Adopt RUM32 ordered native kernel libraries and existing ABI/registration. Model libraries only where justified; no parallel dispatch. Audit each group before refactor and specialisation.

## Code Samples & Guidance



## Files

engines/radiance/components, patches, recipes/configs, docs/evidence and owning plans

## Validation

Existing qualification and regression gates; lease before GPU work.

## Effort & Risk



## Standards



## Acceptance Criteria

All targets assessed equally; existing owners reconciled; correctness and performance evidence linked.

## Notes



2026-12-22 (AEDT) superseded by KSR05 (one kernel-layout plan, lead's decision); open steps moved there.

## Change Log

- 2026-12-21T12:44:13.122592+00:00 (created-by): Created by agent

## Reviews

- RV9849
- RV9850
- 2026-12-21T13:24:40.762478+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T13:39:58.731386+00:00 (updated-by): Updated: section:steps
- 2026-12-22T02:24:03.341193+00:00 (state-transition): State: pending → superseded
