---
id: RSC39
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-21T22:06:48.686054+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Build a shared Radiance feature catalogue from implementation and evidence owners

## Description

Start alongside NCK13–21 and RUM64. Collect features once across all model families and engine versions. Use the [feature checklist](README.md#shared-radiance-feature-checklist) as seed scope. Include upstream capabilities, BC extensions, experiments and proposals with explicit maturity.

## Steps

1. Inventory native options and adapter probes, component settings, patch and experiment metadata, kernel coverage and the seven MRC03 entries. Map many implementations to one stable capability ID and link source, minimum revision, controls, prerequisites, conflicts, fallback and evidence owner. Account for every discovered setting or classify it as an internal detail with reason.
2. Keep existing native settings and closed BC schema authoritative. Add capability descriptions beside their owning implementation, with shared identifiers across upstream replacements. Generate a searchable human table and machine-readable projection. Keep candidate ideas visible without making them selectable.
3. Separate compatibility, configured intent, admitted state, observed dispatch and measured benefit. Audit the positive-depth MTP inference in feature_state.cpp. Distinguish serial MTP, DFlash2 and unknown drafting from actual adapter and pack evidence. Preserve exact historical MRC03 coverage and version coordinated producer/reader changes when required.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/bigcherry/core/feature_registry.py, feature_states.py and schemas, engines/radiance/components/serving/feature_state.cpp, serving/contract/, tools/docs/generate_engine_enhancement_summaries.py, docs/reference/engines/radiance/, docs/guides/RADIANCE_EXTENSIONS.md

## Validation

Compare the generated inventory to both pins, patches, components, experiments and native controls. Test duplicate IDs, multiple providers, unimplemented proposals, unknown draft type, MTP and DFlash2 at equal depth, legacy snapshots and stale evidence.

## Effort & Risk



## Standards



## Acceptance Criteria

Every checklist row has a stable identity, provider or explicit proposal, applicable traits, controls, costs, refusal reason and test reference. Adding a provider or model does not duplicate the catalogue or change production expectations. The rendered catalogue distinguishes tentative options from measured recommendations.

## Notes

## Change Log

- 2026-12-21T22:06:48.686054+00:00 (created-by): Created by codex
