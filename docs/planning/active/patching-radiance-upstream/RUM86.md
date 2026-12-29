---
id: RUM86
order: 12
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T15:37:12.099697+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
priority: P2
work: S
---

# Check that a parked model frees its exchange memory on every card

## Description

Moved from [RUM79](../../completed/patching-radiance-upstream/RUM79.md), where it was a check after the merge. It has not been run.

Radiance 2.14.0 can free exchange memory while a model is parked inside a running engine. It asks only the first exchange library that offers this, so a layout with XTX and R9700 cards keeps part of the memory. rad0150 asks every library. It is in the source as the experiment `exchange-park`, not in the release. This matters only when two models share one running engine; a model switch between processes is not affected.

## Steps

1. [ ] Build with the `exchange-park` experiment, beside a build without it.
2. [ ] Run two models in one engine, one of them the three-card 27B. Switch away from the 27B and back, on both builds.
3. [ ] Promote rad0150, or retire it with the reason.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`engines/radiance/patches/rad0150_rum79_exchange_park/`, `engines/radiance/recipes.toml`.

## Validation

Read the memory of each card before the switch, while the 27B is parked and after it resumes. With rad0150 all three cards free their exchange memory. The 27B gives the same greedy answers before and after. The build without the patch shows what is gained.

## Effort & Risk

S. One card window of about 15 minutes and one experiment build. A failed restore must leave the libraries parked; host tests cover that already.

## Standards



## Acceptance Criteria

- Memory freed on each card is recorded for both builds
- Answers match after the 27B resumes
- rad0150 is promoted or retired

## Notes



## Change Log

- 2026-12-29T15:37:12.099697+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T15:37:47.464417+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:effort_risk, section:acceptance_criteria
