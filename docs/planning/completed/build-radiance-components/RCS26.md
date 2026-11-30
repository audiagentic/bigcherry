---
id: RCS26
order: 0
plan: build-radiance-components
state: superseded
created-at: '2026-11-26T01:36:23.064898+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Finish canonical affected-kernel selection and composition gates

## Description

Reuse r3_groups.cmake/tsv, patch registry, component.toml targets and origins.toml. Distinguish build group, qualification family and runtime row. Resolve complete canonical inventory including exclusions, affected units via compose_check and dependency closure. Unknown scope widens or blocks. Expand naming suffixes literally from validated owner/target metadata; parse lexical context, not isolated edit braces. Audit exceptions.

## Steps

1. Reuse delivered canonical inventory, origin mapping and compiler dependency closure; verify actual configured membership and exclusions. 2. Finish lexical naming/ownership exception audit with metadata-resolved literal suffixes and existing fixtures. 3. Wire existing affected-unit plan into pin-triage, compose and pin-bump automatically; unknown or removed scope widens and stale inputs refuse. RCS27 consumes this result for qualification and reuse.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

See docs/design/radiance-kernel-composition.md; extend existing owners.

## Validation

Actual configure inventory, synthetic new group/target, excluded and overlay units, shared headers, conditional branches, raw strings, nested namespaces, macros, attributes and ordinary helpers. Real lint and compose gates.

## Effort & Risk



## Standards



## Acceptance Criteria

One source per dimension; no duplicate taxonomy; no unsupported scope silently passes; existing build and release gates unchanged.

## Notes

2026-11-27: [Enhancement parity guide](../../../design/radiance-enhancement-parity.md) defines source counterexample, old/new actual recipe and per-block rewrite inventory and owner/row/closure proof before adoption. Use existing pin-triage, compose_check and origins, no second catalogue. Unknown scope widens affected compile closure; unresolved capability blocks retirement, not automatic full-engine assessment. Keep archived/shelved ownership evidence and advance last-integrated only after verified integration.

Detailed design and boundaries: docs/design/radiance-kernel-group-qualification.md. No active related item edited.

2026-11-26: PR1644 merged as f29a806e8. Follow-up uses compose_check local include closure, widens unresolved/header/removed paths to full inventory, imports existing pin-triage JSON changed_files. Real 115 canonical/109 configured units; stale manifest refused (six excluded units). Private composed build scratch prevents source-cache edits. Remaining: compiler dependency/complete lexical exception audit and automatic pin gate integration.

RV4754: use existing affected owner/row/family metadata for necessary baseline selection and coverage; broad catalogue redesign after baseline. No new composition framework.


2026-11-28 compiler dependency evidence: `unit_harness.py plan --deps-build <libr3 build>` scopes changed paths by that build's Ninja dependency log (what the compiler read per unit object) instead of the local include scan. On the 2.3.0 canonical build (130 units, 124 recorded objects): libr4d/r4d_gemm_8a8_prefill.h affects 1 unit, r4d_keyed.h 6, abi/rad_abi.h 118; a path no object records (CMakeLists, registry, removed or new files) still widens to the full inventory, and a stale record refuses. Remaining: wiring the plan into pin-bump/compose gates automatically, and the lexical exception audit.

2026-11-30 RV4823: compiler dependency scope and model/owner inventory already delivered; retain actual 130/124 build evidence and fail-closed closure. No second taxonomy, compiler scanner or build path. RCS27 absorbs RCS28 qualification integration; VTP60 independently owns scheduler screens.

2026-11-30 RV4899: superseded by existing owner. RCS27 owns independent offline affected-scope/lexical/compose/pin integration gate; no loss of compiler closure, exclusion, stale/unknown refusal or runtime scope requirements.

## Change Log

- 2026-11-26T01:36:23.064898+00:00 (created-by): Created by agent
- 2026-11-26T01:37:48.639355+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-11-26T05:06:55.737981+00:00 (updated-by): Updated: section:notes
- 2026-11-27T15:14:17.841665+00:00 (updated-by): Updated: section:notes
- 2026-11-28T09:26:51.890443+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4823
- 2026-11-30T02:30:50.732011+00:00 (updated-by): Updated: section:title, section:steps, section:notes
- RV4899
- 2026-11-30T05:58:21.146879+00:00 (updated-by): Updated: section:notes
- 2026-11-30T06:00:50.853619+00:00 (state-transition): State: pending → superseded
