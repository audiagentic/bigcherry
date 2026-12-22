---
id: RUM66
order: 0
plan: patching-radiance-upstream
state: in_progress
created-at: '2026-12-21T21:43:01.510738+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Qualify the 2.12.0 bundle against installed 2.11.0 and investigate regressions

## Description

Execute phase 4 of the [2.12 plan](RUM64-coverage.md) on RUM65 artifacts. Use RUM61 as the regression checklist and preserve the pre-bump quality contract.

## Steps

1. Confirm runtime identity and measured admission on every deployed profile. Compare candidate and installed artifacts on matched plans under the whole GPU lease.
2. Run the quality, capacity, load and stability matrix. Separate changes in acceptance, step time and cache size. Reproduce unexplained losses interleaved and profile the dispatched path.
3. Feed fixes back through RUM65 and rerun affected cells. Keep experimental Nano results separate from deployment eligibility. Close each proposed retirement with the named evidence.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/configs/, tools/lab/radiance/, docs/reference/engines/radiance/baselines/, docs/evidence/

## Validation

Follow phase 4 including negative cases, repeated launches, fixed references, old-arm spread and independent kernel checks. Report every missing, refused or failed arm.

## Effort & Risk



## Standards



## Acceptance Criteria

Traceable paired evidence for each deployed topology and each removed behavior, with no unapproved regression, unexplained correctness change, fault or admission failure. A blocked experiment stays unqualified.

## Notes

## Change Log

- 2026-12-21T21:43:01.510738+00:00 (created-by): Created by codex
- 2026-12-22T04:17:19.413024+00:00 (state-transition): State: pending → in_progress
