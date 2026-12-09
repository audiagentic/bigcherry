---
id: KAB08
order: 0
plan: run-kernel-ab
state: pending
created-at: '2026-12-09T09:10:07.535685+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Unit harness builds gfx1100 units through libr3d and libr3d-bc, not the removed libr3 component

## Description

tools/lab/radiance/unit_harness.py still builds gfx1100 plugins and the selftest through the libr3 component (build_plugin, selftest_binary, stage_plan, the libr3.so plugin name, r3_groups inventory, R3_ONLY unit lists, libr3 Ninja dependency logs). That component left the tree; the harness now fails with an instruction to check out an old tag. gfx1100 rows now live in libr3d (upstream, unpatched) and libr3d-bc (ours, listed first). The harness is the standing proof path for kernel and lib changes, so its gfx1100 side must build and replay against those two libraries.

## Steps

1. List what the harness takes from libr3: unit inventory and groups, exclusion list, per-unit dependency scoping from a Ninja log, R3_ONLY unit builds, selftest copy. 2. Map each to libr3d-bc (component.toml units, registry.cpp rows, rewrites, CMake unit list) and to upstream libr3d. 3. Rebuild the gfx1100 path to build named libr3d-bc units (and libr3d for the reference side) and replay changed rows against the reference. 4. Drop the --libr3 option and the restore-tag instruction; migrate unit_families.toml and tests together, no legacy reader. 5. Prove it on one libr3d-bc row change end to end (resource record, output hash, replay).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

tools/tests/lab/test_unit_harness.py updated and passing; one libr3d-bc row replayed on a gfx1100 card under a short lease with identical output hash to the reference.

## Effort & Risk



## Standards



## Acceptance Criteria

unit_harness.py plan/build/replay work for gfx1100 against libr3d-bc and libr3d with no reference to the libr3 component, restore tags or r3_groups; its tests pass; one real changed row is proved through it.

## Notes

Found 2026-12-09 while removing libr3 leftovers (PR 2535). Related RCS29, KAB01, KAB06, docs/design/radiance-libr3-row-disposition.md.

## Change Log

- 2026-12-09T09:10:07.535685+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T09:10:19.164028+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
