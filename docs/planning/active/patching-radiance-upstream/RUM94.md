---
id: RUM94
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-30T11:45:40.893137+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P0
---

# Protect builds when cleanup cannot verify their use

## Description

NemoChonk at d38e6a3ff found that an inventory could offer a build after an incomplete scan. No deletion was demonstrated. Address this first because RUM90 runs automatically. Keep its separate 6 January size check and existing age and space limits.

## Steps

1. [ ] Carry process and installed-release receipt errors through inventory for both native and work-root installs. Distinguish a missing optional install root, exited processes and foreign processes from unreadable in-scope records.
2. [ ] Report incomplete scans with reasons. Protect every build whose use cannot be ruled out, including when a recent task link cannot be inspected. If the affected set is unknown, suppress all trimming and removal for this pass. Keep read-only inventory available.
3. [ ] Apply the same decision to automatic and manual cleanup. Repeat the process check immediately before each mutation. An inconclusive check skips cleanup and reports why without preventing the requested build.
4. [ ] Document the decision table and recovery in BUILD_CACHE_GC.md. Keep run manifests distinct from installed-release receipts.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`tools/bigcherry/core/build_gc.py`, `core/retention.py`, `tools/tests/core/test_build_gc*.py`, `docs/reference/build/BUILD_CACHE_GC.md`.

## Validation

Use temporary roots and fake process tables only. Inject each scan error separately, then inject an error after inventory. Assert no trim, deletion or metadata change for affected builds. Cover a newly opened file, a valid protected receipt, a disappearing PID, an unreadable foreign PID and an eligible unused build. Exercise both cleanup entry points.

## Effort & Risk



## Standards



## Acceptance Criteria

An incomplete safety scan cannot authorise a destructive action. A subsequent complete scan restores normal eligibility. Existing exemptions and RUM90 limits still pass. This item authorises no real workspace cleanup.

## Notes

## Change Log

- 2026-12-30T11:45:40.893137+00:00 (created-by): Created by agent
