---
id: RUM67
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-21T21:43:09.541636+00:00'
breadth: ''
skill: advanced
created-by: codex
work: M
priority: P1
---

# Publish Radiance 2.12.0 after qualification and verify the installed archive

## Description

After RUM65 and RUM66, execute phase 5 of the [2.12 plan](RUM64-coverage.md). This item tracks the future release and recovery procedure.

## Steps

1. Recheck the final branch against the matrix, record evidence and Ledger events, verify the release record and merge through checked PR review.
2. Run the release workflow from merged main after release authorization. Verify archive identities and use the new installer. Run Gate E under the lease and publish the measured row.
3. Verify rollback readiness, synchronize the checkout and reconcile follow-ups. Preserve all reproducibility inputs.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

releases/, docs/releases/events/, docs/evidence/2026-11-24-gate-e-runs/, docs/reference/engines/radiance/, tools/lab/radiance/gate-e.sh

## Validation

Verify release dry run, merge SHA, package version, archive digest, clean install, installed verification and Gate E results against the qualified candidate. On failure restore and verify the saved release.

## Effort & Risk



## Standards



## Acceptance Criteria

Verified installed release and Gate E evidence, or documented rollback with this item still open. No claim of success based on a queued workflow or build-only result.

## Notes

## Change Log

- 2026-12-21T21:43:09.541636+00:00 (created-by): Created by codex
