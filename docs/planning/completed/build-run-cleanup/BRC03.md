---
id: BRC03
order: 0
plan: build-run-cleanup
state: deprecated
created-at: '2026-12-01T23:06:50.314765+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P1
---

# Git tracked-file and history hygiene audit

## Description

Read-only Git audit, no removal or history rewrite approved. Snapshot 8ce6583e2: build3.pid tracked (6 bytes, #1167, no exact tracked refs); candidate for ordinary removal commit and narrow ignore rule, not history rewrite. Local filesystem cleanup is BRC06.

## Steps

Inventory current tracked runtime files, caches, scratch, logs, generated binaries and machine-specific configuration. Inspect reachable historical blobs across refs, including deleted paths; classify large objects, actual packed-size impact, accidental commits and sensitive content. Use existing redacted secret scan tooling; never log secret values. Verify references, ownership, provenance, reproducibility, retention and restore. Refer tracked evidence to WSL10 and maintained tooling to BRC05. Recommend normal removal commits first; history rewrite only for confirmed secrets, legal need or material demonstrated size benefit under separate plan and explicit approval. For exposed credentials recommend revocation/rotation independently.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Git tracked tree and reachable history; build3.pid; .gitignore; existing Git hygiene/secret scanning and CI policy.

## Validation

Read-only Git inventory with ref coverage and limitations, redacted scanner results, exact blob identities and measured storage impact; test proposed hygiene checks offline. No git filter-repo, force-push, reflog expiry, GC, deletion or filesystem cleanup.

## Effort & Risk



## Standards



## Acceptance Criteria

Evidence-backed per-path/blob disposition (retain, normal removal, investigate history rewrite, HOLD); no data loss. Separate approval for normal removal, and independent rewrite plan covering branches/tags/worktrees/PRs/releases, backups, coordination and recovery before any rewrite.

## Notes

Owner-directed split: all local filesystem, vendor, caches, worktrees and archived checkout scope transferred to BRC06; BRC04/05/WSL10 unchanged.

2026-12-19 plan pass: deprecated, not completed. Pack is about 109 MiB, no history-rewrite case. Residual: remove the tracked build3.pid in an ordinary commit.

## Change Log

- 2026-12-01T23:06:50.314765+00:00 (created-by): Created by agent

## Reviews

- RV9844
- 2026-12-01T23:13:30.660790+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-12-01T23:13:39.326487+00:00 (updated-by): Updated: section:files, section:validation, section:acceptance_criteria, section:notes
- 2026-12-19T00:52:37.279732+00:00 (updated-by): Updated: section:notes
- 2026-12-19T00:53:18.675329+00:00 (state-transition): State: pending → deprecated
