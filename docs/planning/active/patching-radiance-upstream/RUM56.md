---
id: RUM56
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T10:59:15.365345+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# Keep each patch self-contained: its settings, exceptions and tests declared in its own folder

## Description

Archiving a patch should be moving its folder and removing its recipe line. Today it also means hand edits elsewhere. A first count on 2026-12-19 (patch ids mentioned outside the patch folders, comments included, so an upper bound): of 67 patches, 62 are referenced outside their folder and the recipes; 55 by tests, 25 by components, 20 by guard and inventory lists, 14 by other tools or config. 11 patches add flags that the serving contract also lists (rad0036, 0044, 0050, 0053, 0054, 0077, 0081, 0082, 0083, 0090, 0099). Separately, patches stack on each other and owned kernel libraries compile patched upstream source (the library part is RUM55).

## Steps

1. Classify each outside reference: a real code dependency, a list entry that could be declared by the patch, a test using a live patch as its example, or only a comment. Report counts per class.
2. Let a patch package declare its serving options, guard and naming exceptions and unit sharing; generate or merge the central lists from the packages and delete the hand-kept entries.
3. Change tests that use a live patch as an example to fixtures; keep a package's own tests in its folder.
4. Record the dependency chains between patches and which can be broken.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Archive one patch with serving flags in a throwaway branch: only its folder and recipe line change, and patch-lint, patch tests, release and core tests and composition pass. Composed source and the serving contract are identical before and after each migration step.

## Effort & Risk



## Standards



## Acceptance Criteria

Archiving a patch with no dependents needs no hand edit outside its folder and the recipes; the classified counts are reported before and after.

## Notes

2026-12-19 owner-approved. Does not hold the bump (RUM53). Start with step 1; it decides how large steps 2 and 3 are.

## Change Log

- 2026-12-19T10:59:15.365345+00:00 (created-by): Created by agent
- 2026-12-19T10:59:28.929873+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
