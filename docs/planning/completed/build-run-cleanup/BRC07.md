---
id: BRC07
order: 0
plan: build-run-cleanup
state: completed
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

Merged from WSL11 (2026-12-22 (AEDT)): disk retention.

1. Measure what is large and why (builds per plan id, scratch by task, gate temp dirs). 2. Set a retention rule: keep the last build per active branch and each release's build; keep stamp captures and kbench fixtures that back an open plan item (copy the small evidence into docs/evidence instead). 3. Add a free-space floor to long jobs and the lease wrapper so a capture refuses to start below it. 4. Clean only with the existing clean command and the owner's approval; nothing is deleted by this item on its own.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

git worktree list shows main plus at most five worktrees; docs/evidence/2026-12-19-worktree-cleanup/README.md lists every removed branch with a bundle. 2026-12-22 (AEDT): dry run of `bigcherry clean --builds` with the retention rule applied by hand; nothing deleted.

## Effort & Risk



## Standards



## Acceptance Criteria

Worktree count stays at or below five; every removed branch's unique work is on main or recorded as dropped; the retention rule is written where the cleanup command is documented. The main-only-at-bump-start clause stays as the rule in WORKFLOW.md. The free-space floor and 85 percent clauses were dropped by decision on 2026-12-22.

## Notes

Resume a bundle: `tar -xJf bundles/<branch with / as __>.tar.xz`, then `git apply commits.patch` on a fresh worktree of main; `dirty.patch` holds uncommitted edits; `untracked.tar` holds untracked files. Quarantine refs under refs/quarantine/ in the local repository also keep every removed tip. Disk did not shrink: quarantine refs and archives hold the space; freeing it is the open disk-cleanup decision. Rules learned: finish needs `abandon TIP12` for in-main or squash-merged branches without a PR record, and `discard-ignored N` after copying real ignored files; dirty trees need a normal commit first, with forbidden-term hits fixed in the file (placeholders, never a hook bypass).

2026-12-19: llama.cpp work is paused, not dropped (docs/planning/LLAMACPP_PAUSE.md); the llama.cpp pin-bump notes stay in the bundle dot__llamacpp-pin-bump.tar.xz. Branch cleanup is also done: 143 branches removed, 42 bundles in docs/evidence/2026-12-19-branch-cleanup. Open: vendor/ holds about 25 GiB (llama.cpp 2.4 GiB, rocm 10.1.0rc2 22 GiB used only by the deprecated XDP11 stack) and builds/ holds about 374 GiB; disk cleanup is an open owner decision.

2026-12-19 transfer from BRC06: keep an owner-approved per-path retain, relocate, retire or hold register with rollback for vendor, cache and build trees; nothing is removed or moved without separate execution approval.

2026-12-22 (AEDT): WSL11 merged into this item. Its evidence for the need: On 2026-12-21 <dev-root> was 96 percent full (141 GB free; later 83 percent after the lead deleted files) while <work-root>/builds held 537 GB and bigcherry scratch 93 GB. Stamp captures and 2.9.0 Qwen4 comparison files were deleted to make room, which is why the 2.9.0 against 2.11 MoE-down evidence cannot be re-read. Builds, per-experiment captures and gate temp directories (45 old Gate E temp dirs, 63 GB, were an open question to the owner) grow without a floor.

2026-12-22 (AEDT) checked; left open.
- Worktrees: primary plus five (at the cap).
- Disk: the volume holding both roots is 94 % full (179 GB free), above the 85 % clause merged from WSL11.
- Bundles: the evidence README has a note per removed branch, but the resume/supersede/drop triage step is not done.
- The five-worktree cap is not yet in docs/reference/agents/WORKFLOW.md. Proposed sentence for the Worktrees section, pending the owner's word because it changes the agent instructions: "Keep at most five active worktrees; finish merged ones before starting another, and leave only main before a Radiance bump."

2026-12-22 (AEDT, later) disk is now 67 percent used (992 GB free), so the 85 percent clause is met today; worktrees are at the cap (primary plus five). Still missing: the resume/supersede/drop verdict for each preserved bundle, a free-space floor and retention rule (merged from WSL11), and the owner's word on the five-worktree sentence for WORKFLOW.md.

2026-12-22 (AEDT) bundle triage done: docs/evidence/2026-12-19-worktree-cleanup/TRIAGE.md (15 resume, 61 superseded, 9 drop), from the index notes and owning item states; nothing deleted. Still open: the retention rule and free-space floor merged from WSL11, and the owner's answer on the five-worktree sentence for WORKFLOW.md (with the lead).

2026-12-22 (AEDT): owner asked for the five-worktree limit in the rules; the sentence is added to the Worktrees section of docs/reference/agents/WORKFLOW.md. That part is done. Still open: the retention rule and free-space floor (proposal with the lead).

Completion 2026-12-22 (AEDT). The retention rule is accepted by the lead and written in docs/reference/build/BUILD_CACHE_GC.md: keep what the cleaner protects itself, plus builds named by the programme or an open item, builds named in committed evidence whose comparison is still open, the newest build of each active worktree branch, and the captures and fixtures an open item relies on. The free-space floor and the 85 percent clause are dropped and nothing replaces them: the owner does not want new checks that refuse a job. The five-worktree sentence is in docs/reference/agents/WORKFLOW.md and the bundle triage is in TRIAGE.md. No RUM26 worktree remains. Not met: the tree was not main-only during the 2.12 bump. Nothing was deleted by this item.

## Change Log

- 2026-12-19T00:23:49.319430+00:00 (created-by): Created by bigcherry-1
- 2026-12-19T00:24:02.771954+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-19T00:50:32.372768+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:39:33.142704+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:31:22.507968+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-22T00:07:01.082563+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:24.136221+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:50:08.809874+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:26:54.184502+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:35:11.535626+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria, section:notes
- 2026-12-22T08:35:11.622910+00:00 (state-transition): State: pending → completed
