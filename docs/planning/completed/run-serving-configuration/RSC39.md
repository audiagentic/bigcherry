---
id: RSC39
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-21T22:06:48.686054+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Build a shared Radiance feature catalogue from implementation and evidence owners

## Description

Start alongside NCK13–21 and RUM64. Collect features once across all model families and engine versions. Use the [feature checklist](../../active/run-serving-configuration/README.md#shared-radiance-feature-checklist) as seed scope. Include upstream capabilities, BC extensions, experiments and proposals with explicit maturity.

## Steps

1. Inventory native options and adapter probes, component settings, patch and experiment metadata, kernel coverage and the seven MRC03 entries. Map many implementations to one stable capability ID and link source, minimum revision, controls, prerequisites, conflicts, fallback and evidence owner. Account for every discovered setting or classify it as an internal detail with reason.
2. Keep existing native settings and closed BC schema authoritative. Add capability descriptions beside their owning implementation, with shared identifiers across upstream replacements. Generate a searchable human table and machine-readable projection. Keep candidate ideas visible without making them selectable.
3. Separate compatibility, configured intent, admitted state, observed dispatch and measured benefit. Audit the positive-depth MTP inference in feature_state.cpp. Distinguish serial MTP, DFlash2 and unknown drafting from actual adapter and pack evidence. Preserve exact historical MRC03 coverage and version coordinated producer/reader changes when required.

Order: the catalogue (steps 1 to 3 above) first; the gap report and the shared tests build on it.

Merged from RSC40, gap report:
4. Accept container metadata, build and providers, ordered card roles, target context, concurrency and workload. Reuse native inspection and admission when a candidate exists; for an unfamiliar container report missing traits without choosing a different model or requiring a successful start.
5. Evaluate every capability from architecture, shapes, encodings, context and per-rank provider facts. Separate inapplicable, blocked, unknown, eligible but off, requested, effective and qualified. Show blockers, dependencies, conflicts, controls, source and the smallest next test; compare two configs or builds by feature ID.
6. Give a short gap summary and a complete JSON report, grouped into configuration changes, missing assets, adapter or kernel work, validation and intentional exclusions; link plan IDs, deduplicate across models, suggest single-variable variants. Explain stays read-only and defaults unchanged.

Merged from RSC41, shared tests and coverage:
7. Give each NCK hypothesis a shared capability and evidence owner. Extract common fixture, timing, correctness and refusal checks around real provider interfaces; model-specific packing, geometry, state, draft weights and routing stay in adapters. Reuse existing harnesses and never import lab tooling into production.
8. Run the smallest eligible test first, with a second compatible model and an incompatible case per reusable path (or record the missing prerequisite). Collect per-model and per-topology quality, capacity, latency and throughput before recommending defaults.
9. Backfill shipped profiles and candidates; generate a feature-by-config report and unresolved work; add config review and bump checks for unclassified options, lost capabilities, stale receipts and retired providers. Carry the same IDs through RUM64 to RUM67 and NCK21.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/bigcherry/core/feature_registry.py, feature_states.py and schemas, engines/radiance/components/serving/feature_state.cpp, serving/contract/, tools/docs/generate_engine_enhancement_summaries.py, docs/reference/engines/radiance/, docs/guides/RADIANCE_EXTENSIONS.md

## Validation

The table's links resolve, tools/tests/test_docs_catalog.py passes, and every patch of the 2.12 production set except
rad0036 has a read-only verdict against upstream 2.12.0 in its last section.

## Effort & Risk



## Standards



## Acceptance Criteria

Scope cut by the lead on 2026-12-22 (AEDT): no generated or machine-readable catalogue and no gap report. The
deliverable is the hand-written table in docs/reference/engines/radiance/models/features.md: each feature with what it
does, its control, the shipped configs that use it, its 2.12 status and its proof or "not measured". The earlier
criteria and steps 1 to 9 are not met and are not carried forward.

## Notes

2026-12-22 (AEDT) lead's decision: RSC40 and RSC41 folded in here, catalogue first. Their files, mappings and roster review (docs/evidence/2026-12-22-radiance-feature-review, RV9859) stay in the superseded items.

2026-12-22 (AEDT): the human catalogue table (features over plain Radiance, with controls, shipped configs, 2.12 status and proof) is docs/reference/engines/radiance/models/features.md, written from existing records only. It is hand-kept: the generated and machine-readable projection, stable capability IDs and the gap report (steps 1 to 9) are still open. Rows marked not measured or not checked are the known gaps.

## Change Log

- 2026-12-21T22:06:48.686054+00:00 (created-by): Created by codex
- 2026-12-22T05:56:33.466871+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-22T06:59:29.939370+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:03:08.543575+00:00 (state-transition): State: pending → completed
