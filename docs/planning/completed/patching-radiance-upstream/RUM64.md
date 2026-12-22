---
id: RUM64
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-21T21:42:44.634373+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Assess Radiance 2.12.0 coverage and freeze the 2.11.0 control

## Description

Audit the full BigCherry patch and component surface at the Codeberg v2.12.0 tag before changing the pin. Own the inventory and retirement decisions in the [2.12 plan](../../active/patching-radiance-upstream/RUM64-coverage.md).

## Steps

1. Follow phase 1 of the plan. Refresh the selection on the execution branch and record every addition since the snapshot, including work that landed from Nano or Glimmer.
2. Resolve shallow ancestry and compare all five owned origins from their actual last-integrated commits. Audit every registered package, component, build hook and deployed configuration against release source and consumers.
3. Record equivalent, partial, BC-only or unresolved behavior with source and test references. Assign the smallest surviving change to RUM65. Freeze installed artifacts and controls for RUM66.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/{engine.toml,recipes.toml,patches/,components/,configs/}, docs/reference/engines/radiance/, docs/evidence/

## Validation

Repeat current and target pin-triage, compare file sets and origin blobs, verify component and patch inventory against live manifests, check old release installation and capture identities.

## Effort & Risk



## Standards



## Acceptance Criteria

Clean current-pin control, resolved ancestry and an explicit disposition or blocking investigation for every live unit. Preserve the installed control and its rollback inputs. No retirement based solely on a changed file or an upstream PR.

## Notes

The preflight, source identity, installed comparison, origin decisions and package dispositions are recorded in [RUM64 evidence](../../../evidence/RUM64/README.md) and the [patch audit](../../../evidence/RUM64/patch-audit.md). The refreshed 2.12 composition retains 70 packages including the two measured AQL edits in rad0114. Five archived packages have explicit successors. RUM66 owns the remaining deployment comparisons and any open retirement checks.

## Change Log

- 2026-12-21T21:42:44.634373+00:00 (created-by): Created by codex
- 2026-12-21T22:08:55.975123+00:00 (state-transition): State: pending → in_progress
- 2026-12-22T08:29:40.553565+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:29:46.155222+00:00 (state-transition): State: in_progress → completed
