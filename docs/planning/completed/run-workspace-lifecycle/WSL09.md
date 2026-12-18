---
id: WSL09
order: 0
plan: run-workspace-lifecycle
state: superseded
created-at: '2026-11-16T06:37:50.072802+00:00'
breadth: ''
skill: intermediate
created-by: claude
work: M
priority: P2
---

# Build cache GC: candidates and clean --builds --apply (follow-up to WSL04)

## Description

`bigcherry clean --builds` (WSL04) is a read-only inventory that protects every build and offers no apply. the work root builds directory grew to 438G (128 recipe directories, 568 build directories) with no way to prune it through the tool; on 2026-11-16 about 284G of builds older than 7 days with no live process were removed by hand.

Make build GC a first-class, safe operation: define candidacy, add `--apply`, retire the "no GC authorization" blanket.

## Steps

1. Candidate rule for a build directory: metadata sidecar present and older than N days (default 7, from the Policy like runs), no live process (exe, cwd, maps) or run manifest referencing it, not the newest K builds per recipe, not the build a current pin/main or a held run depends on; a build with no metadata older than N days is also a candidate (failed partial).
2. `clean --builds` reports candidates and protected with the reason for each; `--apply` deletes candidates only, dry-run by default, taking the same lock as builds.
3. Source cache (`sources/`) keeps its read-only inventory until separately designed.
4. Add a record of what was removed (path, size, age) under the work root.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Tests with a synthetic work root: aged unreferenced build is a candidate; a build with a live-process reference, a newest-K build or a held build is protected; --apply removes only candidates; dry run changes nothing. Run once on the real work root and compare to the manual 2026-11-16 deletion list in the 2026-11-16 deletion list kept in the task scratch folder.

## Effort & Risk

Small-medium. Risk is deleting a build still needed; mitigated by the process and manifest reference checks and the dry-run default.

## Standards



## Acceptance Criteria

**Transferred WSL04 acceptance (independent gate):** WSL09 inherits WSL04's remaining cache lifecycle: keep exact build/source plan IDs referenced by releases, pinned recipes, live lane/lease, harvested run manifests, configured newer-K-per-recipe protection and all mounted/running process references; identify age, physical bytes and source/build relationships before proposing eviction. Existing build_gc.py --builds read-only candidates and --apply quarantine/journal owner remains authoritative (do not build another GC); maintain dry-run default, fail-closed untrusted metadata, per-recipe lock and process scans, idempotent records and reproducible rebuild from a retained plan/lane. Run a real work-root non-destructive inventory and one authorized --apply only after the remaining unmanaged histogram-period-default run and non-content-addressed recipe dirs are classified; use the 2026-11-16 manual deletion list as a comparison, never bypass a protection rule just to free space. Source-cache deletion remains read-only until independently proven source/build dependency/active checkout/reference safety, then may use the same policy; ccache and tune-cache size caps plus LRU eviction are a separate conditional phase and must not be claimed delivered by build-GC. Preserve extra component-source checkout identity and build compile retry logs; no blanket test-tmp deletion without ownership. No auto cleanup of a live or unknown build.

## Notes

Progress (2026-11-17): implemented and merged in #1017 (tools/bigcherry/core/build_gc.py, docs/reference/build/BUILD_CACHE_GC.md): candidacy, finite policy, references from processes, run manifests, build-plan locks and installed release receipts, fail-closed inspection, quarantine-rename deletion, journal under cleanup-records. Six independent reviews; every finding has a regression test. Remaining for completion: the read-only run on the real work root protects all 145 builds because a runner lease or unclassified entry exists under the runner root and 57 builds have untrusted metadata (rad42-bar-push slices); until those are classified or retired no --apply can run on the real root. Do not weaken the guards: classify the entries (or retire the unmanaged run manifests), then run --apply once and compare with the manual 2026-11-16 deletion list.

Progress (2026-11-17): implemented and merged in #1017, #1020, #1021 (tools/bigcherry/core/build_gc.py, docs/reference/build/BUILD_CACHE_GC.md): candidacy, finite policy, references from processes, run manifests, build-plan locks and installed release receipts, fail-closed inspection, quarantine-rename deletion, journal under cleanup-records; process scan scoped to the work root owner. Six independent reviews; every finding has a regression test. Direction change (owner): old runs are not adopted wholesale. A run is either migrated to docs/evidence as small result files and deleted, or deleted; nothing stays unmanaged. The legacy-run adoption (#1026) stays as the mechanism for any run that must remain. Work root cleanup done 2026-11-17 (#1027, #1030, #1034): 5,752 entries removed, runs/ from 337 to 23 entries, evidence on main. Real-root read-only result after the cleanup: 80 builds, all protected, every one by a single unadopted flat run (runs/histogram-period-default) plus age and newest-K rules; 66 unclassified roots are non-content-addressed recipe directories (rad42-bar-push 60, rsc11-s13-switch 3, hl02-attributes 1). Remaining for completion: migrate and delete histogram-period-default, classify or retire the 64 non-content-addressed recipe directories, rerun the read-only listing and show the candidates, then run --apply once and compare with the manual 2026-11-16 deletion list. Do not weaken the guards.

CONSOLIDATION 2026-11-22 NATIVE-OWNERS: receiving WSL04 These are uncompleted acceptance requirements, not new release/quality passes. Historical source plans remain available as superseded records. Keep legacy and blocked/no-route behavior fail closed; do not add parallel native control planes or tools.

2026-12-18 portfolio review: #1017 and #1529 ship GC; #1529 deliberately replaces legacy manifest and newest-K default protections. Displaced, not passed.

## Status 2026-11-19 (what the GC must now know)

- A content-addressed build dir is shared by every checkout with the same sources, so a component's CMake cache pins the first checkout's source path; a different checkout now gets its own tree `components/<name>@<hash of the source path>` beside the original (#1172). These extra trees, and the original that another run may be building in, must be candidates only together with their build dir; the GC must never reconfigure or wipe a tree a run references.
- Each build dir may hold `bigcherry-compile-retries.jsonl` (a compiler crash and its retry; #1175) and the work root `build-compile-retries.jsonl` is an append-only host log: keep both out of cleanup; they count the flake rate.
- Lane builds made only to prove a branch on hardware (for example `builds/36aef347.../3ce9e00e...` and `.../6cdd2755...` on 2026-11-19) are ordinary candidates once the branch is merged.
- `test-tmp` recurrence: `<work-root>/test-tmp/pin-bump-tests-*` directories are left behind by a pytest session that was hard-killed (two from 2026-11-17 were found on 2026-11-19). #1173 made the tests that need an executable scratch dir clean it, but the orphans need a sweep keyed by the conftest's session ownership; do not blanket-delete.

## Change Log

- 2026-11-16T06:37:50.072802+00:00 (created-by): Created by claude
- 2026-11-16T19:22:30.159084+00:00 (updated-by): Updated: section:notes
- 2026-11-17T03:19:15.618493+00:00 (updated-by): Updated: section:notes
- 2026-11-19T07:38:25.388659+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4512
- 2026-11-22T10:35:45.468955+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-18T08:45:02.647967+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:45:08.011940+00:00 (state-transition): State: pending → superseded
