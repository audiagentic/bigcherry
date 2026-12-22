---
id: RUM67
order: 0
plan: patching-radiance-upstream
state: completed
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

Release verification complete. PR #3414 merged at 4187716ed. The bc-radiance-2120.0.0 tag resolves to 6da85c56c, release bundle workflow 51033035997. Archive bigcherryrad-2434a0aaf265870aa1e589268229ba2b.tar.gz matched SHA-256 040af24f12f0584fb9a02e605cd6d5364deab745928379a565a953b003458f72. The isolated install and verification receipts both reported verified, with no previous release in that root. The installed 2120.0.0 row in docs/evidence/2026-11-24-gate-e-runs/README.md records PASS across Flash-Next, 27B, Qwen4 and both Glimmer layouts (#3438).

Rollback readiness was checked against the preserved verified 2110.13.0 control. All 391 saved checksums including the plan snapshot matched. No rollback was performed. This closes publication and installed verification only. RUM66 retains incomplete qualification cells.

## Change Log

- 2026-12-21T21:43:09.541636+00:00 (created-by): Created by codex
- 2026-12-22T14:15:57.037119+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:15:57.144572+00:00 (state-transition): State: pending → completed
