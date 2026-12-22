---
id: NCK12
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-21T13:39:02.459173+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P1
---

# Deployment profiles, extension guide and release handoff

## Description

Package the winning NCK11 placement as an identifiable, reversible deployment. Maintain a cross-model guide to Radiance extensions for future agents.

## Steps

Inventory current Qwen, FlashNext and Glimmer controls. Prepare isolated comparison profiles and deployment instructions. Validate admission, ownership, quality, saturation, matched load and restart. Promote only measured finalists. Retain TP1 rollback.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/configs, docs/guides, docs/evidence, tools/tests

## Validation

Check bc-serve explain, actual loaded rank and helper topology, model digest, quality, long requests, concurrency, stable restart and rollback under the GPU lease.

## Effort & Risk



## Standards



## Acceptance Criteria

Documented, tested profiles with reproducible activation, explicit qualification results, rollback and a discoverable extension guide. Report gaps to the throughput targets.

## Notes

Added pair and three candidate profiles and deployment guide. Native owner parsed both. GPU lease held by another service. No activation or promotion.

Qualified four slots at 262144 on production build 71e234485104cbefa3a231de3f503658, MTP3, default hybrid lookup and BF16. The native owner ran its canary, the 96-token control matched the previous drafted build, and retrieval with complete records passed at 34304 and 250000 cold tokens. The original 250K input hit 512 tokens with both lookup settings. Hybrid on returned all three facts at 711 with 4096 allowed. The guide documents rollback and performance gaps. Publication follows the shared 2.12 merge. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T13:39:02.459173+00:00 (created-by): Created by agent
- 2026-12-21T13:39:56.643525+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T13:57:34.423422+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:37:05.993181+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:37:14.525743+00:00 (state-transition): State: in_progress → completed
