---
id: WSL12
order: 0
plan: run-workspace-lifecycle
state: pending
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

1. [ ] T-3 and T-4. Validate nested mappings and lifecycle transitions before publication. Restrict generic updates to metadata. Protect malformed runs during inventory. Do not add deletion behavior.
2. [ ] T-2 and T-5. Use the same missing-value semantics for query, baseline and comparison. Preserve root duplicate-key detection and per-provider diagnostics in recorder parsing.
3. [ ] P-3, P-4 and P-8. Serialize read, merge and publication per evidence file. Normalize source overrides consistently. Keep both bound trace artifacts in serialized results.
4. [ ] P-5 and P-6. Verify the supported writer and supervisor contracts first. Enforce run-local artifact destinations before writing and bounded execution with structured failure where missing.
5. [ ] P-7. Stream logs through compaction. Preserve the head and every marker in order, including a final unterminated line. Measure peak memory against input size.
6. [ ] Give Git inspection three outcomes across local and remote callers. A failed status command means unknown, even with a known revision. Refuse actions that require clean input and protect uninspectable worktrees. Preserve explicit unchecked modes and report unknown in evidence.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`tools/bigcherry/core/{run_manifest,retention,recorder,results,run_records}.py`, `tools/bigcherry/patch/{evidence,pinned_source,validation,producer_support}.py`, `patch/campaign/`, `tools/tests/{core,patch}/`.

`core/workspace.py`, `source/audit.py`, `cli/{remote_run,slice_lab_worktrees}.py`.

## Validation

Use isolated run folders. Test legal and rejected state updates, old generation, malformed objects, absent quality metrics and raw duplicate keys. Synchronize two evidence writers and verify both records. Test relative roots, trace serialization, writer failure, a bounded fake process and streamed logs.

Fake a successful revision lookup followed by failed status with empty output. Compare clean, dirty, unknown, skipped and non-repository cases in source records and remote classification.

## Effort & Risk



## Standards



## Acceptance Criteria

Every confirmed change has a focused regression. Invalid updates leave the original record readable. Inventory keeps going. Concurrent publication retains both results. Document any existing outer guarantees that make a proposed change unnecessary.

No failed inspection produces a clean claim or authorises a clean-only operation.

## Notes

NemoChonk 6203e30c6. Coordinate the source helper with RUM83 and keep any engine-only caller migration under the llama.cpp pause. No cleanup against real work roots.

NemoChonk 6203e30c6. Coordinate the source helper with RUM83. Exclude all llama.cpp work, including caller migrations and engine-specific replay validation. No cleanup against real work roots.

## Change Log

- 2026-12-30T09:08:39.334532+00:00 (created-by): Created by agent

## Reviews

- RV9907
- 2026-12-30T11:46:47.618909+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:acceptance_criteria
- 2026-12-30T11:51:33.866731+00:00 (updated-by): Updated: section:description, section:notes
- 2026-12-30T11:52:09.897822+00:00 (updated-by): Updated: section:description, section:files, section:validation
