---
id: KSR02
order: 0
plan: tuning-kernel-specialisation
state: superseded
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

1. Freeze BC commit, recipe pin, build, ABI and config/model identities. Reference: 7faf2caf8 and Radiance 2.11.0 (127f1647).
2. Enumerate component CMake units, row tables, rewrites, shims, patch anchors and recipes; join by op/row, not file count. Compare pristine and composed source.
3. Map eligible, selected and issued rows using existing records and tuning inventory/execution_audit, including helper ranks and fallback; mark missing evidence unknown.
4. Produce a tracked inventory under docs/evidence/ksr02-kernel-inventory/ with source, owner, disposition, proof and next test per family.

## Detailed Solution & Technical Design

S0 seed profiles (engines/radiance/configs): qwen4-tp2-xtx-iq4r.yaml; qwen27b-tp3-long-q8.yaml; flashnext-4gpu.yaml (include gfx1030 and gfx1100 helpers); glimmer15-tp2-xtx-iq8r.yaml; candidates/nemochonk-r9700.yaml (Nano candidate, not release-qualified; Flash remains source-only until a control exists). Extend across other admitted configs, formats and ranks. Inventory fields: op/row, architecture, dtype/group, shape band and layout, source/build unit, constraints/priority, fallback, registered/selected/issued proof, current owner, upstream equivalent, disposition and next test. Use existing tools/bigcherry/tuning/inventory.py and execution_audit.py where applicable; no new registry. Record GLM05/10/11, NCK03/10, ENG01/21, RUM26/32/55/62 and VTP36/RCS27 ownership.

## Code Samples & Guidance



## Files

engines/radiance/components, patches, recipes/configs, docs/evidence and owning plans

## Validation

Existing qualification and regression gates; lease before GPU work.

## Effort & Risk



## Standards



## Acceptance Criteria

All maintained kernel families and registration variants accounted for, including built-but-unselected and experiment-only rows. Map all five seed workloads, supported ranks and fallback paths or record missing proof explicitly. Link existing owners, disposition, upstream extension/patch rationale and next test. Missing runtime evidence cannot justify retirement. The inventory is card-free first; only gather missing runtime evidence under lease.

## Notes

Review closeout: RV9846 is duplicated by a closed NCK03 review at docs/planning/completed/run-nemochonk-tp3/reviews/NCK03/RV9846.md (merged #3310). Planning API rejects the ambiguous ID with VAL-PLN-036. Findings incorporated via KSR02 S0 and RV9851; preserve both records and rekey active KSR02 review using a supported identity-repair operation before closing it. Current repair API supports duplicate items, not reviews.

Disposition vocabulary: retain, migrate to upstream extension, relocate to native owned library, consolidate, replace with upstream, retire, or specialise. First comparison groups are Hadamard FP8, W4 GEMV and helper lanes, gfx11 rewrites/attention, and the pinned upstream fused quant, recurrent, MXFP4 and collective families. Record actual proof, not a file-name inference.

Review identity repaired: active KSR02 RV9846 rekeyed to RV9857 using the Planning durable transaction and collection/item locks; original NCK03 RV9846 preserved byte-for-byte. RV9857 closed through the normal Planning API; no outstanding KSR review.

2026-12-22 (AEDT) superseded by KSR05 (one kernel-layout plan, lead's decision); open steps moved there.

## Change Log

- 2026-12-21T12:44:23.995005+00:00 (created-by): Created by agent

## Reviews

- RV9851
- 2026-12-21T13:24:54.758171+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T13:41:31.841318+00:00 (updated-by): Updated: section:steps
- 2026-12-21T13:42:36.533452+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T13:44:00.926392+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-21T13:45:40.694246+00:00 (updated-by): Updated: section:notes
- RV9857
- 2026-12-21T14:26:41.356953+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:24:09.270463+00:00 (state-transition): State: pending → superseded
