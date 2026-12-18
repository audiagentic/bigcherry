---
id: KAB08
order: 0
plan: run-kernel-ab
state: completed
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

Design (bigcherry-2, 2026-12-10; shape agreed with bigcherry-1: kbench-based, no libr3 unit model).

What the harness is today. unit_harness.py serves two architectures. gfx1201 builds a small libr4d plugin from named libr4d units (R4D_UNITS block edit plus stubs) and runs the rewritten r4d_selftest against the shipped library; it is untouched by this item. gfx1100 did the same through the libr3 component (R3_ONLY unit list, r3_selftest, r3_groups inventory); libr3 is gone, and libr3d-bc has neither a per-unit build nor a selftest binary: it is one plugin (kernels/libr3d-bc.so) assembled from about 30 wrapper units by components/libr3d-bc/CMakeLists.txt against an installed radiance prefix.

New gfx1100 shape.
1. build: configure and build the libr3d-bc component once from the patched tree (RADIANCE_SRC = composed tree, CMAKE_PREFIX_PATH = the harness prefix), producing libr3d-bc.so. PLUGIN['gfx1100'] becomes libr3d-bc.so. The reference is the same file in a release copy (radiance_home/kernels). No unit subset: the whole plugin is the unit; ccache makes a rebuild minutes.
2. resources (card-free, unchanged code): kernel_records/diff_records/kernel_code/code_changed on the two plugin ELFs, scoped by the family's kernels regex. Whole-plugin comparison means unrelated kernels are listed as unchanged, not rebuilt.
3. output identity and replay (card): build a side radiance_home = a copy of the release with the candidate libr3d-bc.so in place and libr3d-bc first; run rad-kbench through kbench_ab.py (run/compare, sides v2 'rad-kbench-library') for the rows the family names (op names), reference side = unmodified release. Identity = per-case rel_l2 and verdict equal between arms (a row change meant to be bit-identical shows equal rel_l2 at 0 against the recorded answer); timing = kbench_ab's own ABBA and paired verdict. The harness's own cold-replay estimator is used only for gfx1201.

What stays: gfx1201 path, resource and hash-comparison helpers, replay estimator (gfx1201), overlay and vocab-parts stages that run on gfx1201, unit_families.toml entries for gfx1201 (the units/support_units lists are libr4d units).
What is deleted outright, with its tests: the libr3 build_plugin/selftest_binary branches, the --libr3 option and the restore-tag message, r3_groups inventory and manifest verification (read_group_manifest, canonical_groups, excluded_units, verify_group_manifest), libr3 Ninja dependency-log scoping (ninja_unit_deps, compiler_selection, depends_on), R3_ONLY handling, r3_selftest target and its selftest-copy rewrite; the plan stage keeps only what gfx1201 and the family/row resolution use. No reader for the old shape.

Risks. (a) libr3d-bc compiles shim-wrapped libr4d units, so a libr4d change shows up only if a wrapper includes it; the plan stage must say which libr3d-bc wrappers include a touched file (the CMake wrapper list is the map). (b) kbench replays recorded fixtures: a row with no recorded case is not exercised; the report must list rows with zero cases as unproven, not passed. (c) kbench correctness is tolerance-based; bit identity is claimed only where both arms' rel_l2 are equal.

Proof for the item: one real libr3d-bc row change through build, resources and a short gfx1100 lease with kbench_ab, against the release copy.

## Code Samples & Guidance



## Files



## Validation

Merged #2580 replaces gfx1100 unit_harness with bc_plugin_ab.py and rad-kbench; docs/evidence/2026-12-10-kab08-bc-plugin-ab/README.md reports real XTX replay of changed and unchanged rows, identical correctness verdict/rel_l2. Fixture geometry only, not an output hash or all-model proof.

## Effort & Risk



## Standards



## Acceptance Criteria

gfx1100 plugin A/B builds composed libr3d-bc, replays changed and control rows, records resource and correctness receipts; no stale libr3 harness path.

## Notes

Found 2026-12-09 while removing libr3 leftovers (PR 2535). Related RCS29, KAB01, KAB06, docs/design/radiance-libr3-row-disposition.md.

2026-12-18: closure on merged replacement and documented proof, not a new hardware run.

## Change Log

- 2026-12-09T09:10:07.535685+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T09:10:19.164028+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T14:36:39.146066+00:00 (updated-by): Updated: section:detailed_solution

## Reviews

- RV9840
- 2026-12-18T08:56:26.207865+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria, section:notes
- 2026-12-18T08:56:46.419270+00:00 (state-transition): State: pending → completed
