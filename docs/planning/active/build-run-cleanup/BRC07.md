---
id: BRC07
order: 0
plan: build-run-cleanup
state: pending
created-at: '2026-12-19T00:23:49.319430+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-1
work: M
priority: P1
---

# Worktree cap of five and resumable preserved work

## Description

Owner rule (2026-12-19): at most five active worktrees at any time, and the tree is back to main only before a Radiance bump. 285 worktrees had accumulated; on 2026-12-19 222 merged or in-main ones were finished and about 45 stale ones were bundled as evidence and removed. This item keeps the rule and the resume paths for the preserved work.

## Steps

- [x] Finish merged and in-main worktrees with managed quarantine refs; copy real ignored files first.
- [x] Preserve unique work of stale branches as patch bundles in docs/evidence/2026-12-19-worktree-cleanup (#3184, #3185); index lists branch, tip, PR state and a note.
- [x] Close the dead gateway sessions of two worktrees through the gateway Python close call; finish them. Remove the Codex worktree.
- [ ] Finish the last RUM26 worktrees as their PRs merge (rum26-c1 carrying C2, w4-zero-fused for #3145, rum26-native-lifecycle if not superseded).
- [ ] Triage the bundles: for each branch decide resume, supersede or drop, and record it in the README table. Resume candidates: Qwen4 INT8 multi-GPU programme (chatgpt/qwen4-*), RCS29 stacks, host-kv-auto-memfree, serving-kv-i6r, pin-probe, DeepSeek canary diagnostic (RUM22), prefill scheduler baseline, RSC30 experiments, native-helper-iq2, w4-small-row-migration, eng14 recall screens, llama.cpp pin-bump notes (llama.cpp work is dropped by owner).
- [ ] Before the Radiance bump (RUM53): confirm only main remains and no unmerged worktree holds evidence.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

git worktree list shows main plus at most five worktrees; docs/evidence/2026-12-19-worktree-cleanup/README.md lists every removed branch with a bundle.

## Effort & Risk



## Standards



## Acceptance Criteria

Worktree count stays at or below five; every removed branch's unique work is on main or recorded as dropped; the tree is main-only at bump start.

## Notes

Resume a bundle: `tar -xJf bundles/<branch with / as __>.tar.xz`, then `git apply commits.patch` on a fresh worktree of main; `dirty.patch` holds uncommitted edits; `untracked.tar` holds untracked files. Quarantine refs under refs/quarantine/ in the local repository also keep every removed tip. Disk did not shrink: quarantine refs and archives hold the space; freeing it is the open disk-cleanup decision. Rules learned: finish needs `abandon TIP12` for in-main or squash-merged branches without a PR record, and `discard-ignored N` after copying real ignored files; dirty trees need a normal commit first, with forbidden-term hits fixed in the file (placeholders, never a hook bypass).

2026-12-19: llama.cpp work is paused, not dropped (docs/planning/LLAMACPP_PAUSE.md); the llama.cpp pin-bump notes stay in the bundle dot__llamacpp-pin-bump.tar.xz. Branch cleanup is also done: 143 branches removed, 42 bundles in docs/evidence/2026-12-19-branch-cleanup. Open: vendor/ holds about 25 GiB (llama.cpp 2.4 GiB, rocm 10.1.0rc2 22 GiB used only by the deprecated XDP11 stack) and builds/ holds about 374 GiB; disk cleanup is an open owner decision.

2026-12-19 transfer from BRC06: keep an owner-approved per-path retain, relocate, retire or hold register with rollback for vendor, cache and build trees; nothing is removed or moved without separate execution approval.

## Change Log

- 2026-12-19T00:23:49.319430+00:00 (created-by): Created by bigcherry-1
- 2026-12-19T00:24:02.771954+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-19T00:50:32.372768+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:39:33.142704+00:00 (updated-by): Updated: section:notes
