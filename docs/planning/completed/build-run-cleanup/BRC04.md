---
id: BRC04
order: 0
plan: build-run-cleanup
state: superseded
created-at: '2026-12-01T23:06:58.263909+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P2
work: M
---

# Plan llama.cpp engine-owned configuration migration

## Description

Audit only; no move or deletion without separate explicit owner approval. Per path verify owner, references, active leases/processes, unique data, preservation and restore; uncertainty means HOLD. config/README.md and 20 November layout review name four engine-specific migration exceptions.

## Steps

Map consumers of recipes.toml, models.toml, experiment-contracts.toml and experiment-contract-legacy.toml under config/. Verify engine-declared locators; design separate atomic recipe and contract/model migration to engines/llamacpp/. Preserve frozen waivers, build/release identities and historical references; no silent fallback. Retain releases/ until separate versioned identity/recovery contract.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

config/{recipes,models,experiment-contracts,experiment-contract-legacy}.toml; engines/llamacpp/engine.toml; docs/reviews/repository-layout-2026-11-20/README.md; tools, CI and tests

## Validation

Complete reference inventory, offline exact recipe composition, waiver, receipt, CI/release recovery and operator parity tests; identify any later ABI gate.

## Effort & Risk



## Standards



## Acceptance Criteria

Reviewed migration plan and consumer map; no path changed without approval and parity gates.

## Notes

## Change Log

- 2026-12-01T23:06:58.263909+00:00 (created-by): Created by agent
- 2026-12-15T15:13:06.653959+00:00 (state-transition): State: pending → superseded

## Closure 2026-12-16

Superseded by owner direction: there has been no llama.cpp work since 2026-12-05, and the programme is the speed of one
Radiance engine (owner correction 2026-12-15). This item belongs to the llama.cpp, tuning-campaign or provider lane,
whose role the Radiance kernel harness, the replay ladder and Gate E now fill. It was closed without being carried out:
nothing here was measured or shipped by this closure, and no result is claimed. Reopen it as a new item if llama.cpp work
resumes.

