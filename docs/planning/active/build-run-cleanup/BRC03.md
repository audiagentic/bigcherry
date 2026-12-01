---
id: BRC03
order: 0
plan: build-run-cleanup
state: pending
created-at: '2026-12-01T23:06:50.314765+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P1
---

# Repository local clutter and legacy worktree disposition audit

## Description

Audit only; no move or deletion without separate explicit owner approval. Per path verify owner, references, active leases/processes, unique data, preservation and restore; uncertainty means HOLD. Snapshot 8ce6583e2: tracked build3.pid (6 bytes, #1167, no exact tracked refs); empty .benchmarks, tools/.benchmarks, .rocprofv3; 25G vendor; 55 registered worktrees across four roots. planning-refactor 690M separate checkout, run-archive 130M. Dirty kernel-determinism and test/rsc30-fullsize HOLD.

## Steps

Reinventory work/, tools/work/, caches, vendor/{rocm,llama.cpp,llama.cpp-stock,radiance}, sibling checkouts, all worktrees. Check ignored/untracked contents, PR/squash merges, archive and owner proof. Clean ancestor candidates power-detached-apply, q4-tp3-head, rsc21-tier-proof; detached strata requires owner. Protect SDK, installed kernel links and active builds. Reuse BRC02/WSL01/03/07; no new GC. Propose narrow PID ignore and hygiene lint.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

build3.pid; .gitignore; vendor/; work/; tools/work/; worktrees/; ../main.worktrees/; ../planning-refactor/; ../run-archive/; docs/archive/worktree-index-2026-11/README.md

## Validation

Read-only identity, references, Git/PR and lease checks; verify archives and scratch restore. No GPU or git clean.

## Effort & Risk



## Standards



## Acceptance Criteria

Approved per-path retain/relocate/retire/HOLD manifest with rollback; no candidate removed or moved; separate execution approval.

## Notes

## Change Log

- 2026-12-01T23:06:50.314765+00:00 (created-by): Created by agent
