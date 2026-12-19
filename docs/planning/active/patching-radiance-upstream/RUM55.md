---
id: RUM55
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T10:15:51.359357+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# Move our kernels out of patches on upstream kernel library files into our own library

## Description

17 managed patches edit files under the upstream libr4d or libgeneric kernel libraries, although the owner direction is native libraries unpatched and our kernels in our own library, listed first, including upstream code and never copying it. Every bump has to re-anchor these edits. Triage against v2.10.1 found them on: rad0012, rad0017, rad0021, rad0023, rad0032, rad0033, rad0042, rad0044, rad0046, rad0049, rad0051, rad0052, rad0053, rad0054, rad0107, rad0108, rad0110.

## Steps

1. For each patch, record what it changes, which shipped configs reach it, and whether it can move to an owned library or extension point, stays a patch (with the reason), or can be archived. No code changes in this step.
2. Move in clusters, smallest first. Prove each with the unit harness: same output hashes and resource records.
3. Archive the replaced patches unchanged.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

For each moved row: unit harness output hashes and replay of changed rows match the patched build; kernel selection shows our library winning the row; the patch no longer appears in any recipe. Gate E on the release that carries it.

## Effort & Risk



## Standards



## Acceptance Criteria

Every listed patch has a recorded disposition; the movable ones are moved and archived with no regression; the number of patches anchored in kernel library files at the next triage is reported before and after.

## Notes

2026-12-19: created from the owner-approved bump-complexity review. Does not hold the bump (RUM53). The list is from triage anchors; how many can move has not been checked.

## Change Log

- 2026-12-19T10:15:51.359357+00:00 (created-by): Created by agent
- 2026-12-19T10:16:03.667728+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
