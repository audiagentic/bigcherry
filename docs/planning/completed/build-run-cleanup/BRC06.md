---
id: BRC06
order: 0
plan: build-run-cleanup
state: superseded
created-at: '2026-12-01T23:13:11.461541+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Local filesystem and legacy worktree disposition audit

## Description

Audit only; no removal or relocation without separate approval. Verify per-path owner, references, leases/processes, unique data, preservation and restore; uncertainty means HOLD. Original snapshot 8ce6583e2: 25G vendor, 55 registered worktrees across four roots, planning-refactor 690M separate checkout, run-archive 130M. Dirty kernel-determinism and test/rsc30-fullsize HOLD.

## Steps

Reinventory work/, tools/work/, pytest/bytecode caches, empty .benchmarks/, tools/.benchmarks/, .rocprofv3/, vendor/{rocm,llama.cpp,llama.cpp-stock,radiance}, sibling checkouts and worktrees. Check ignored/untracked contents, PR/squash merges, archive and owner proof. Clean ancestor candidates power-detached-apply, q4-tp3-head, rsc21-tier-proof; detached strata requires owner. Protect SDK, installed kernel links, active builds and evidence. Reuse BRC02/WSL01/03/07; no new GC.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

vendor/; work/; tools/work/; worktrees/; ../main.worktrees/; ../planning-refactor/; ../run-archive/; docs/archive/worktree-index-2026-11/README.md

## Validation

Read-only identity/reference/Git/PR/lease checks; verify archives and scratch restore. No GPU, git clean or forced removal.

## Effort & Risk



## Standards



## Acceptance Criteria

Owner-approved per-path retain/relocate/retire/HOLD register with rollback; no candidate removed or moved; separate execution approval.

## Notes

Local scope transferred from BRC03; tracked files and historical Git blobs remain BRC03.

2026-12-19 plan pass: the vendor llama.cpp trees are re-clonable (llama.cpp work paused, docs/planning/LLAMACPP_PAUSE.md), so cleanup of them is allowed. Platform pass proposes merging this audit into BRC07 (worktree cap and disk decisions); the branch salvage evidence is in docs/evidence/2026-12-19-worktree-cleanup and 2026-12-19-branch-cleanup. Decision pending.

## Change Log

- 2026-12-01T23:13:11.461541+00:00 (created-by): Created by agent
- 2026-12-19T00:50:27.178396+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:40:29.988634+00:00 (state-transition): State: pending → superseded
