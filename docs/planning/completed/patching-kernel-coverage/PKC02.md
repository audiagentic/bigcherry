---
id: PKC02
order: 0
plan: patching-kernel-coverage
state: superseded
created-at: '2026-09-09T10:51:46.953591+00:00'
breadth: ''
skill: advanced
created-by: capability-rebaseline-v3
work: L
priority: P1
---

# Reusable graph/DAG recipe lifecycle and composition control plane

## Description

Provide reusable graph/DAG recipe identity, dependency, conflict, evidence, and promotion semantics for graph and schedule recipes. Backend optimization, primitive/provider identity, benchmarking, and candidate selection remain owner-specific.

## Steps

1. Define stable composition identity and graph structure.
2. Bind node-level source, stream/schedule, and evidence provenance.
3. Model patch/recipe dependencies and mutual exclusions, including 1205+1207.
4. Make replay deterministic and reject unsafe compositions fail-closed.
5. Preserve isolated controls and combined-experiment evidence without selecting backend candidates here.

## Detailed Solution & Technical Design

Capability owner: patching

Split assessment: One independent boundary; Build/Run support is a dependency.

Overlap assessment: No duplicate boundary found; related items are prerequisites or adjacent evidence.

## Code Samples & Guidance



## Files

graph/DAG recipe identity schema; node provenance/source/stream records; dependency/conflict resolver including 1205+1207; replay validator; isolated/combined experiment manifests; promotion/disposition reports; EC16/EC19 integration tests.

## Validation

Stable identity across serialization/replay; node source, stream/schedule and evidence provenance; dependency and mutual-exclusion conflicts including 1205+1207; deterministic replay; unsafe composition rejection; isolated controls and combined evidence; backend/provider selection excluded.

## Effort & Risk



## Standards

Capability rebaseline v3 REVIEW_PROTOCOL.md; preserve historical provenance.

## Acceptance Criteria

Recipe identity, dependency/conflict, replay, provenance, node evidence and fail-closed promotion semantics are specified and tested; backend optimization/provider selection remains explicitly out of scope.

## Notes

Supersedes: KC02
Migration: capability-rebaseline-v3-2026-09
Successor key: patching-kernel-coverage-kc02

Supersedes: KC02
Inherited constraints: RV109, RV110, RV122 — stable recipe identity/replay/provenance/node evidence and fail-closed conflict contract.
Migration: capability-rebaseline-v3-2026-09

Supersedes: KC02
Inherited constraints: RV109, RV110, RV122 — stable recipe identity/replay/provenance/node evidence and fail-closed conflict contract.
semantic-carryforward: concrete files and validation restored 2026-09-10.

## Change Log

- 2026-09-09T10:51:46.953591+00:00 (created-by): Created by capability-rebaseline-v3
- 2026-09-09T11:08:13.536157+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:standards, section:acceptance_criteria, section:notes

## Ledger-events


- chg_20260909_115759_created-and-populated-the-192_2958
- 2026-09-09T11:58:01.039267+00:00 (updated-by): Updated: section:ledger-events
- chg_20260910_001436_completed-the-planning-rebasel_5794
- 2026-09-10T00:14:42.671135+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-10T00:52:34.568374+00:00 (updated-by): Updated: section:description, section:steps, section:acceptance_criteria, section:notes
- chg_20260910_005948_legacy-planning-folders-now-co_1240
- 2026-09-10T00:59:49.006474+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-10T02:39:31.420207+00:00 (updated-by): Updated: section:files, section:validation, section:acceptance_criteria, section:notes
- chg_20260910_023948_hip-collective-and-kernel-cove_9788
- 2026-09-10T02:39:48.405015+00:00 (updated-by): Updated: section:ledger-events
- 2026-12-15T15:11:12.867997+00:00 (state-transition): State: pending → superseded

## Closure 2026-12-16

Superseded by owner direction: there has been no llama.cpp work since 2026-12-05, and the programme is the speed of one
Radiance engine (owner correction 2026-12-15). This item belongs to the llama.cpp, tuning-campaign or provider lane,
whose role the Radiance kernel harness, the replay ladder and Gate E now fill. It was closed without being carried out:
nothing here was measured or shipped by this closure, and no result is claimed. Reopen it as a new item if llama.cpp work
resumes.

