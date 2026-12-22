---
id: RSC40
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-12-21T22:06:56.339034+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Produce a feature gap report for every new or existing Radiance config

## Description

Use RSC39 and existing init and explain ownership to start a config from the same feature checklist even when there is no shipped YAML for its model. Cross-model discovery must be possible offline.

## Steps

1. Accept container metadata, available build and providers, ordered card roles, target context, concurrency and workload. Reuse native inspection and admission when a candidate exists. For an unfamiliar container report missing traits and unknowns without choosing a different model or requiring a successful start.
2. Evaluate every capability using architecture, shapes, encodings, context and per-rank provider facts. Separate inapplicable, blocked, unknown, eligible but off, requested, effective and qualified outcomes. Show blockers, dependencies, conflicts, available controls, source and smallest useful next test. Compare two configs or builds by feature ID.
3. Present a concise gap summary and complete JSON report. Group work into configuration changes, missing assets, adapter or kernel work, validation and intentional exclusions. Link reusable plan IDs and deduplicate gaps across models. Suggest single-variable candidate variants through existing native YAML and variant semantics. Keep explain read-only and defaults unchanged.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/serving/{config_init.cpp,main.cpp,config_loader.cpp,config_init_test.cpp}, engines/radiance/configs/README.md, docs/guides/RADIANCE_EXTENSIONS.md and existing serving tests.

## Validation

Run offline fixtures for Qwen 27B, Qwen4 MoE, Flash-Next, Glimmer, Nano A/B and an unseen model with no preset. Change one trait at a time, including absent draft weights, missing rank provider, scale alignment, helper-only role and a pin change. Verify deterministic results and no state writes from inspection.

## Effort & Risk



## Standards



## Acceptance Criteria

Every feature is accounted for, including disabled options and unknowns. Show why a dense model skips expert routing, why an MoE model can still lack helper support, and why equal draft depths need different checks. A new model of known geometry needs no name-based engine edits.

## Notes

## Change Log

- 2026-12-21T22:06:56.339034+00:00 (created-by): Created by codex
- 2026-12-22T05:56:33.578926+00:00 (state-transition): State: pending → superseded
