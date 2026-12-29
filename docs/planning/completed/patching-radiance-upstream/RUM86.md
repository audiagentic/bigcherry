---
id: RUM86
order: 12
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-29T15:37:12.099697+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
priority: P2
work: S
---

# Check that a parked model frees its exchange memory on every card

## Description

Moved from [RUM79](../../completed/patching-radiance-upstream/RUM79.md), where it was a check after the merge. Run on 30 December; see Notes.

Radiance 2.14.0 can free exchange memory while a model is parked inside a running engine. It asks only the first exchange library that offers this, so a layout with XTX and R9700 cards keeps part of the memory. rad0150 asks every library. At the time it was in the source only as the experiment `exchange-park`; it is now in `serving-core`. This matters only when two models share one running engine; a model switch between processes is not affected.

## Steps

1. [x] Build with the `exchange-park` experiment, beside a build without it (release 2140.0.0).
2. [x] Run two models in one engine, one of them the three-card 27B, on both builds. Park and resume were shown. A switch away and back with the second model running was **not** shown: it never loaded ([RUM87](../../active/patching-radiance-upstream/RUM87.md)).
3. [x] Promote rad0150 (ruling by bigcherry-3).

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

Results, 30 December 2026: [evidence](../../../evidence/2026-12-30-rum86-exchange-park/README.md). Parked 27B: release 2140.0.0 frees 24.35 MiB of exchange memory and keeps the R9700's 12.18 MiB; with rad0150 all three cards free theirs (36.53 MiB). Greedy answers identical after the resume on both. The switch with a running second model was not measured; rad0150 is promoted for that path on a reading of the source. Card time about 33 minutes.

## Change Log

- 2026-12-29T15:37:12.099697+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T15:37:47.464417+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-29T16:20:12.986619+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-29T16:20:13.097993+00:00 (state-transition): State: pending → completed
