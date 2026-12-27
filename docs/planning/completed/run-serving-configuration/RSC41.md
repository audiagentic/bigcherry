---
id: RSC41
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-12-21T22:07:05.030884+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Turn NCK13–21 experiments into reusable tests and keep feature coverage current

## Description

Develop shared tests in parallel with RSC39–40. Use the [NCK mapping](../../active/run-serving-configuration/README.md#shared-radiance-feature-checklist) to keep existing model trials and evidence while making policy, tests and feature decisions available to other models.

## Steps

1. Assign each NCK hypothesis to a shared capability and evidence owner. Extract common fixture, timing, correctness and refusal checks around actual provider interfaces. Keep model-specific tensor packing, geometry, recurrent state, draft weights and routing semantics in adapters. Reuse existing harnesses and never import lab tooling into production.
2. Run the smallest eligible test first. Use a second compatible model and an incompatible case per reusable path. Where no second implementation exists record the missing prerequisite. Collect per-model and per-topology quality, capacity, latency and throughput before recommending defaults.
3. Backfill shipped profiles and candidates. Generate a feature-by-config report and a deduplicated list of unresolved work. Add config review and bump checks for newly unclassified options, lost capabilities, stale receipts and retired providers. Carry the same IDs through RUM64–67 and NCK21. Update the guide with one complete unfamiliar-model example.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/radiance/, tools/tests/lab/, tools/tests/core/test_feature_registry.py, engines/radiance/configs/, docs/reference/engines/radiance/, docs/guides/RADIANCE_EXTENSIONS.md and the existing release checks.

## Validation

Run offline coverage checks and fixture negatives first. Use a whole GPU lease for device probes and paired finalist runs. Verify a provider swap preserves the feature but invalidates incompatible evidence. Compare the reports before and after one model gap is closed.

## Effort & Risk



## Standards



## Acceptance Criteria

Every NCK13–21 opportunity has a shared owner or documented architecture constraint. An additional model reuses the same tests and sees open gaps without repeating discovery. All shipped and candidate configs have a report. An omitted feature, silent fallback or stale qualification is visible in review. Optional experiments remain opt-in.

## Notes

2026-12-22 [Radiance roster review](../../../evidence/2026-12-22-radiance-feature-review/README.md). Roster baseline covers 20 shipped plus seven candidates across two pack roots. Refresh the existing feature-report on preset, pack or pin change. Resolve every missing header by exact path, retain unknowns, check live policy and actual fallback with existing diagnostics, then link paired receipts by profile and build. Prioritize the existing ENG18 queue. Share its outcomes with RUM66 and the model owners. No second catalog or benchmark runner.

## Change Log

- 2026-12-21T22:07:05.030884+00:00 (created-by): Created by codex

## Reviews

- RV9859
- 2026-12-21T23:00:29.814155+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:56:33.707942+00:00 (state-transition): State: pending → superseded
