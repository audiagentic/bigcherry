---
id: WSL12
order: 0
plan: run-workspace-lifecycle
state: completed
created-at: '2026-12-30T09:08:39.334532+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Preserve run state, measurement identity and campaign evidence

## Description

Repair shared control-plane behavior in small changes using BU11 coverage. The 30 December deprecation replaces the earlier pause in the notes. Check present callers first. Apply each step only to Radiance or shared platform paths. Record exclusively deprecated callers as out of scope. Keep the deprecated WSL03 cleanup proposal closed.

## Steps

1. [x] T-3 and T-4. Validate nested mappings and lifecycle transitions before publication. Restrict generic updates to metadata. Protect malformed runs during inventory. Do not add deletion behavior.
2. [x] T-2 and T-5. Use the same missing-value semantics for query, baseline and comparison. Preserve root duplicate-key detection and per-provider diagnostics in recorder parsing.
3. [x] P-3, P-4 and P-8. P-4 fixed; P-3 and P-8 out of scope (deprecated callers only, see notes).
4. [x] P-5 and P-6. Out of scope (deprecated callers only).
5. [x] P-7. Out of scope (deprecated callers only).
6. [x] Give Git inspection three outcomes across local and remote callers. A failed status command means unknown, even with a known revision. Refuse actions that require clean input and protect uninspectable worktrees. Preserve explicit unchecked modes and report unknown in evidence.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`tools/bigcherry/core/{run_manifest,retention,recorder,results,run_records}.py`, `tools/bigcherry/patch/{evidence,pinned_source,validation,producer_support}.py`, `patch/campaign/`, `tools/tests/{core,patch}/`.

`core/workspace.py`, `source/audit.py`, `cli/{remote_run,slice_lab_worktrees}.py`.

## Validation

Use isolated run folders. Test legal and rejected state updates, old generation, malformed objects, absent quality metrics and raw duplicate keys. Synchronize two evidence writers and verify both records. Test relative roots, trace serialization, writer failure, a bounded fake process and streamed logs.

Fake a successful revision lookup followed by failed status with empty output. Compare clean, dirty, unknown, skipped and non-repository cases in source records and remote classification.

3 January 2027, card-free: focused regressions for manifest patches and inventory, absent metric groups, recorder root keys, vendor roots and failed Git status (including the lab inspection script against a worktree with an unreadable index) pass.

## Effort & Risk



## Standards



## Acceptance Criteria

Every confirmed change has a focused regression. Invalid updates leave the original record readable. Inventory keeps going. Concurrent publication retains both results. Document any existing outer guarantees that make a proposed change unnecessary.

No failed inspection produces a clean claim or authorises a clean-only operation.

## Notes

NemoChonk 6203e30c6. Coordinate the source helper with RUM83 and keep any engine-only caller migration under the llama.cpp pause. No cleanup against real work roots.

NemoChonk 6203e30c6. Coordinate the source helper with RUM83. Exclude all llama.cpp work, including caller migrations and engine-specific replay validation. No cleanup against real work roots.

Dispositions, 3 January 2027 (AEDT):
- T-2, T-3, T-4, T-5 confirmed on main and fixed.
- P-4 confirmed and fixed (shared patch mechanics).
- Git status: fixed in core/workspace, source/audit, doctor, pin status, replay projection, remote run and lab prune. build_commit already had three outcomes; bump, promote, release, identity and slice commands stop on a failed status.
- P-3, P-5, P-6, P-7, P-8 not changed: the evidence writer, artifact writers, subprocess runners, compact_log and the trace-marker check serve only the llama.cpp patch validation campaign (engine fixed to llamacpp; every producer is under engines/llamacpp; engines/radiance has none). llama.cpp work is excluded by owner direction. The review text remains the record if that campaign is ever used for Radiance.

## Change Log

- 2026-12-30T09:08:39.334532+00:00 (created-by): Created by agent

## Reviews

- RV9907
- 2026-12-30T11:46:47.618909+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:acceptance_criteria
- 2026-12-30T11:51:33.866731+00:00 (updated-by): Updated: section:description, section:notes
- 2026-12-30T11:52:09.897822+00:00 (updated-by): Updated: section:description, section:files, section:validation
- 2027-01-02T13:02:01.126076+00:00 (updated-by): Updated: section:steps, section:notes
- 2027-01-02T13:02:01.200018+00:00 (updated-by): Updated: section:validation
- 2027-01-02T13:02:01.276447+00:00 (state-transition): State: pending → completed
