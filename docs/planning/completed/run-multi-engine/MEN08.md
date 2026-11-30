---
id: MEN08
order: 4
plan: run-multi-engine
state: superseded
created-at: '2026-10-08T20:47:01.932040+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Engine pillars: one root per engine so engines are evaluated, patched and released in parallel

## Description

Today the patch system has one namespace: patches/<id>/ (152 packages), one overlay (src/), one vendor tree, one composition per source, one pin transition marker, one CI audit over everything, and one config/recipes.toml that every patch PR touches. Two engines can only be worked on at the same time, by different slices or agents, if none of those are shared.

## Steps

1. Namespace by engine: patches/<engine>/<id>/, src/<engine>/ overlay, vendor/<engine>/, tools/tests/patch/<engine>/. The 152 existing packages move to patches/llamacpp/ in one mechanical change with every reference updated; no aliases or fallback lookups for the old paths.
2. Patch identity is (engine, id): registry, catalog, lint, composition, rebase check, dispositions and evidence are keyed by it; requires and conflicts never cross engines.
3. Split configuration so engines do not contend for one file: config/engines/<engine>.toml holds that engine's pin, sources, patch sets and experiments; config/recipes.toml keeps only what is shared (platforms, hosts, trees).
4. CI per engine with path filters: a PR that touches only patches/radiance/ runs the radiance lint, composition and compile check, not the llama.cpp audit, and the reverse.
5. Pin bumps per engine with independent transition markers and rebase reports (with MEN04).
6. Lab: work/builds/<engine>/, tree-activity leases and the queue's build rows carry the engine; the GPU locks stay shared because the cards are.
7. Release: one release-please component per engine, so a batch of promotions on one engine releases without the other.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

patches/, src/, config/recipes.toml, tools/bigcherry/patch/registry.py, tools/bigcherry/patch/rebase.py, tools/bigcherry/patch/offline_check.py, tools/bigcherry/patch/patchset.py, .github/workflows/patch-offline-validation.yml, release-please config

## Validation

Before/after production source-tree hash for llama.cpp is identical; the full offline suite passes; two slices, one per engine, each change a patch and merge without touching a common file.

## Effort & Risk

L. Mechanical but wide: every patch path, about 200 test files and the CI workflow change at once. Risk is in missed path references, so the equivalence proof is the unchanged llama.cpp production tree hash plus the full offline suite. Do it as one change with no behaviour change mixed in, at a moment when few patch PRs are open.

## Standards



## Acceptance Criteria

A radiance patch PR and a llama.cpp patch PR can be authored, checked by CI and merged in parallel with no shared file between them and no cross-engine CI cost.

## Notes

Packaging change only: no patch's mechanism or output changes, so no validation is invalidated (owner rule). Do after MEN01 and MEN02 confirm radiance is staying; do before MEN07.

2026-10-09 owner direction: this becomes the platform's structure, not a side arrangement for one extra engine. Layout change against the first draft of this item: files are rooted by engine, not by kind, because release-please assigns commits to a release line by path (MEN09) and because CI, pins and slices then all key on the same prefix:
  engines/<engine>/engine.toml      upstream, pin, vendor location, server binary, health / shutdown routes
  engines/<engine>/patches/<id>/    patch packages
  engines/<engine>/overlay/         files we add to the upstream tree (today's src/)
  engines/<engine>/recipes.toml     that engine's sources, patch sets, experiments, build lanes
  engines/<engine>/releases/        release records, pin transition marker, changelog, version file
  engines/<engine>/lab/             engine-specific lab topics
  engines/<engine>/tests/           mechanics tests
  platform (everything else)        patch engine, queue, adapters, CI, planning; config/recipes.toml keeps hosts, platforms, trees
Each engine pillar has the same three lanes: evaluate (run the upstream engine as it is, measured our way: MEN02, MEN05), patch (carry changes through lint, composition, build, A/B and promotion: MEN07) and release (MEN09). An engine can sit in the evaluate lane with no patches at all, which is how a new engine enters the platform.
Migration order: (1) llama.cpp moves to engines/llamacpp/ in one mechanical change, proved by an unchanged production source-tree hash and the full offline suite; (2) release lines split (MEN09) in the same change or directly after; (3) radiance's lab scripts and engine.toml move into engines/radiance/. Do step 1 when few patch PRs are open: every open patch PR conflicts with it.



BACKLOG TRIAGE 2026-11-04 (SUPERSEDED; revalidated against main 6eb31a708, verdict CONFIRM): engines/llamacpp and engines/radiance are separate pillar roots with their own recipes, patches and components. Evidence: engines/llamacpp and engines/radiance are separate pillar roots with their own recipes, patches and components. Still referenced by: QFP45, MEN07, MEN09. Original content kept below for history.



REOPENED 2026-11-04: an independent revalidation (against main 6eb31a708) rejected the closure recorded above, which had been based on a lighter check. It stays open. Why: engines/llamacpp/engine.toml:8-19 and engines/radiance/engine.toml:9-19 deliver isolated roots and release-please-config.json has separate engine packages. But .github/workflows/patch-offline-validation.yml:99-122 runs Radiance package mechanics and :186-225 prepares llama.cpp and runs its offline checks in the same job, contrary to MEN08.md:63-80's no cross-engine CI cost acceptance.

2026-11-30 RV4806: superseded by MEN14; pillar roots and releases exist, residual recipe ownership, CI isolation, parallel changes, unchanged tree/hash and offline proof transferred. Current offline patch job still mixes engines; no full isolation pass claimed.

## Change Log

- 2026-10-08T20:47:01.932040+00:00 (created-by): Created by agent

## Ledger-events

- chg_20261008_212949_added-a-like-for-like-single-c_9270
- 2026-10-08T21:30:09.553704+00:00 (updated-by): Updated: section:ledger-events
- 2026-10-09T00:16:16.670776+00:00 (updated-by): Updated: section:title, priority='P0', section:notes
- 2026-11-04T03:46:23.846553+00:00 (updated-by): Updated: section:notes
- 2026-11-04T03:46:27.902889+00:00 (state-transition): State: pending → superseded
- 2026-11-04T04:44:21.538362+00:00 (updated-by): Updated: section:notes
- 2026-11-04T04:44:29.151142+00:00 (state-transition): State: superseded → pending

## Reviews

- RV4806
- 2026-11-30T01:36:37.730928+00:00 (updated-by): Updated: section:notes
- 2026-11-30T01:39:45.656247+00:00 (state-transition): State: pending → superseded
