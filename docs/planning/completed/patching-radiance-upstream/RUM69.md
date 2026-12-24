---
id: RUM69
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-23T03:41:03.866148+00:00'
breadth: ''
skill: ''
created-by: claude
priority: P1
work: M
---

# Bump Radiance 2.12.0 to 2.12.1: per-change assessment and short path

## Description

Upstream tagged v2.12.1: one squashed commit, 91 files (+2284/-610), no release notes. The assessment below is from reading the diff and `pin-triage`; nothing was built or run. Goal: move the pin quickly, with cards used once.

| Change | What it does | Effect on us | Work | Card check |
|---|---|---|---|---|
| Per-card step gate (`core/engine.cpp`) | FIFO ticket lock; every GPU step is exclusive per card, one-card engines no longer share. A pause now covers every active card | No change expected with one engine in a process. Helps model swap and co-resident models | none | covered by the served pairs |
| Pauses around load, KV set-up, table copy, host repin, page-in | Stops map/unmap colliding with running kernels | Start and restore only | check our patches around these calls still apply | start time in Gate E |
| Throughput metrics (`core/sched`) | tokens/s gauges now counted when the GPU finishes, not at submit (about 180 lines) | **Breaks one patch**: `rad0002` anchor `bc-remote-host-logical-completion` in `Engine::step_loop`. Gauge values may read differently in rad0084/rad0086 users | re-anchor by hand, reviewed | helper decode (Flash-Next) |
| Flattened launch grids (`r4d_gemm_bf16_nt_m64`, `r4d_moe`, `r4d_moe_iqr`) | Avoids a gfx12 fault where `blockIdx.y` can read wrong after wave preemption | A real fix for the R9700. `libr3d-bc` rewrites `r4d_moe.hip` and `rad0115` patches it: must still apply. No owned kernel of ours reads `blockIdx.y` in `libr4d-bc` | compose check | R9700 and XTX rows of these three units |
| Router counter slots (libr3d, libr4d, libhalo) | Slot reused only when its whole block is free | Correctness fix, free | none | covered by MoE runs |
| Restore pin keeps the host floor (`core/fleet`) | A parked model loads fresh if host room is short | Touches model swap (RSC38) and our RAM cache sizing | read the host-budget interaction | none |
| Page files and file reads (`paging`, `dispatch`, `rad_util`, `table_share`, `tunecache`) | No symlinks, ownership checks, size caps | A large or linked file we read could now be refused (n-gram table on disk, tune cache, symlinked model) | start each shipped layout | Flash-Next R9700 with table on disk |
| Server hardening (`lora_path`, JSON depth, dry-run without side effects) | Input validation | `bc-serve` dry runs no longer read `@FILE` options | run the serving unit tests | none |
| Host compile hardening (`CMakeLists.txt`) | stack protector, `-ftrivial-auto-var-init=zero`, `_FORTIFY_SOURCE=3` on host code | Possible small host overhead at short step times; the one plausible speed cost | none | decode ms/step in the served pairs |
| Tools, scripts, docker, tests, selftest | Outside serving | none | none | none |

`pin-triage` also reports drift in `libr4d-bc/native/r4d_gemm_i8a8.hip.rw` block 1. That unit did not change upstream and the tool says the block does not apply at the current pin either (it anchors on text a managed step produces). Expected false report; confirm at the compose gate, do not rewrite it.

## Steps

1. Port (codex-rum64-212, no cards): `pin-bump v2.12.1` in the bump worktree; re-anchor `rad0002`; `patch-rebase-check` per source and `--all`; `--resume` to PASS.
2. In parallel: bigcherry-3 reviews the `rad0002` re-anchor against the new completion timing; bigcherry-2 lists changed kernel symbols old against new and prepares their unit replay; the card-free suite runs.
3. One card window, old and new in the same session, the order in Validation.
4. Merge, `pin-release`, install, Gate E, record.

## Detailed Solution & Technical Design

Short path:

- Kernel removals and library moves that are already in review merge first; no new ones until the bump PR is merged, so the port is rebased once.
- No new features in the bump: adopting anything from 2.12.1 is a later item.
- Kernel checks cover only symbols whose code changed (build both, compare, replay those), not whole libraries.
- Served pairs cover only what changed: Flash-Next four cards (hand-off, router, moe), Flash-Next R9700 (flattened grids, table on disk), 27B (m64 GEMM, host overhead). Qwen4, Glimmer and NemoChonk are covered by Gate E after release.

`rad0002`: the hook must still run when the step is logically complete for the helper, which is at submit time; only the gauges moved to GPU completion.

```
re-anchor(bc-remote-host-logical-completion):
    find where the new step_loop calls step_finished() / records pending gauges
    keep our helper completion at the same logical point as before
    do not move it behind the new GPU event
disprove: flashnext-4gpu starts, answers, and helper decode ms/step is level
```

### Schedule with the work in flight (owner, 2026-12-23)

Current work is the test of the changed areas wherever it exercises them; bump-only runs are what is left.

1. Merge first, on 2.12.0 with their own checks: #3561, #3554 (or close it), #3555, #3559. No further kernel removals or library moves until the bump PR merges.
2. Port (no cards). Work that needs no cards carries on beside it.
3. Once the bump build exists, rebase open work on it and run its card checks there:

| Work on the bump build | Changed area it covers | Old-build arm still needed |
|---|---|---|
| RSC45 PR 2 starts on Flash-Next R9700 | page-file and file checks, table on disk, flattened grids | no |
| Max single-session context depth checks (27B, Qwen4, Flash-Next, Glimmer) | long-context stress, load and KV set-up pauses, grids | no |
| RUM66 Flash-Next int8 against 16/8 | hand-off, router, MoE kernels, decode | one int8 arm on 2.12.0 |
| RSC46 Qwen4 and XTX row checks | GEMM and MoE units | no |
| NCK22 NemoChonk four-card baseline | R9700 attention, helper | no |

4. Left as bump-only: unit replay of changed symbols; 27B KLD and decode 1 and 6 streams old against new; one Flash-Next four-card old/new pair (helper timing).

A failure in a work run is split by running the same case on 2.12.0 before it is charged to either.

## Code Samples & Guidance

Skill `bump-radiance`; `docs/reference/build/PIN_BUMP.md`. No hand edits to vendor sources.

## Files

`engines/radiance/recipes.toml`, component `built-against`, `releases/v2.12.1.json`, `engines/radiance/patches/rad0002_moe_remote_handoff`.

## Validation

Smallest disproving test first; stop on the first failure.

1. `pin-bump` PASS and the card-free suite.
2. `libr3d-bc` own rows check (`accept --only libr3d-bc-own-rows`) and unit replay of changed symbols.
3. Flash-Next four cards: start, answer, decode ms/step and cold prefill, interleaved old/new, two launches each (three if inside the spread).
4. 27B: KLD against the committed reference; decode 1 and 6 streams; prefill 44k.
5. Flash-Next R9700: start with the table on disk and one answer.
6. Long-context stress of the production 27B, 10 minutes.

## Effort & Risk

One upstream commit; one known patch repair. Main risks: the hand-off re-anchor changes helper timing; a file the new checks refuse; host hardening costing decode speed. Stop rule: a regression outside the old build's spread is investigated before the pin moves; the old release stays installed.

## Standards

No shims; superseded patches archived unchanged; no `!` in titles.

## Acceptance Criteria

- [ ] pin-bump PASS on the branch, release record in the PR.
- [ ] No regression in the runs above, or the cause found and fixed.
- [ ] Released, installed, verified, Gate E row recorded.

## Notes

The 2.12.0 release stays installed until 2.12.1 passes Gate E.

Port findings, 2026-12-23. Two managed patches required changes. rad0002 completes the host handoff once after draft completion, before step_synced selects immediate or deferred GPU throughput accounting. rad0083 preserves the new step_finished signature and publishes after both branches reclaim events, before tier_tick. The INT8 unit is the same Git blob on both tags. rad0112 supplies the text used by its native rewrite. Check managed edits on a scratch copy before diagnosing native drift. No INT8 rewrite changed. The serving chain applied to a private v2.12.1 archive, both ported patches applied idempotently, and 25 triage and drift tests passed. This does not establish build or hardware acceptance.

The 2.12.0 release stays installed until 2.12.1 passes Gate E.

Port findings, 2026-12-23. Two serving patches required changes. rad0002 completes the host handoff once after draft completion, before step_synced selects immediate or deferred GPU throughput accounting. rad0083 preserves the new step_finished signature and publishes after both branches reclaim events, before tier_tick. The INT8 unit is the same Git blob on both tags. rad0112 supplies the text used by its native rewrite. Check managed edits on a scratch copy before diagnosing native drift. No INT8 rewrite changed. The serving chain applied to a private v2.12.1 archive, both ported patches applied idempotently, and 25 triage and drift tests passed. This does not establish build or hardware acceptance. The tier-offload experiment also required a rad0086 update to the step_finished definition. Its anchor and replacement now retain both parameters. The complete rad0084–rad0086 sequence applied twice on top of the serving patches. Use elapsed wall time for prefill comparisons because the new throughput gauge credits GPU completion.

2026-12-24 (AEDT) closed by bigcherry-3 from the records. Merged in #3601. Checks against 2.12.0 are in docs/evidence/2026-12-23-rum69-radiance-2121: `pin-bump` PASS, 27B KLD identical, 27B and Flash-Next decode and cold prefill level, 120 of 120 answers in the ten-minute run. Released as bc-radiance 2121.0.0; Gate E on the installed release passed (docs/evidence/2026-11-24-gate-e-runs). The R9700 Flash-Next start (validation step 5) is covered by the later starts on 2120.10.0 to 2121.1.1, not by a run of this item. The changed `moe_iqr` kernels have a served proof only, no unit replay. Open 2.12 speed questions are in RUM60 and RUM66.

## Change Log

- 2026-12-23T03:41:03.866148+00:00 (created-by): Created by claude
- 2026-12-23T03:47:21.068445+00:00 (updated-by): Updated: section:notes
- 2026-12-23T03:47:56.740765+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:11:05.945900+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:11:48.667780+00:00 (state-transition): State: pending → completed
