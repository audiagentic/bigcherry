---
id: RUM60
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-20T19:12:31.763304+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-1
priority: P1
work: M
---

# Performance-gated bumps: baseline before porting, sliced comparison, and an upstream fix watch

## Description

The 2.9.0 to 2.11.0 port was done whole and measured at the end, so speed losses had to be traced backwards. Upstream publishes one snapshot commit per release (2.10.0, 2.10.1, 2.11.0), with no intermediate commits or working branches in the mirror, so the slices have to be our own. Scope: how every later bump is measured and accepted, and how upstream fixes for losses we have found are tracked. 2.10.x is not repaired or re-measured; 2.11 stays the target.

## Steps

1. Baseline before porting, on the current release: speed with 1 and 8 requests on the served models, and a per-launch kernel profile of each (start, end, barrier bit, all cards).
2. Kernel slice, card-light and port-free: replay the served kernel rows, old against new, with rad-kbench; flag every slower row.
3. Static scan of the upstream diff for the patterns that cost speed in 2.11: forced waves-per-EU counts, changed load hints, new unchained launches and launch occupancy bounds, changed routing thresholds.
4. Engine slice: new kernels on the old engine or the reverse where the two still load together; otherwise swap single files.
5. Compare the new profile against the baseline profile (kernel time and barrier count per kernel) before any speed tuning.
6. One upstream release at a time; none skipped. A release is ported only when it matches the previous one or each gap is recorded with its owner.
7. Upstream watch, at each check-in while a bump is open: releases, and issues and pull requests matching our findings, with their fix state. Do not re-solve a loss that upstream has accepted a fix for unless it blocks a ship.
8. Build the baseline capture and profile comparison into the bump tool (follows RUM59), and prove it flags the known 2.9.0 to 2.11.0 losses.

Merged from RUM62 (2026-12-22 (AEDT)): patch surface policy. RUM62's description and steps, verbatim:

Most 2.11.0 losses came from our patches and rewrites meeting upstream tuning of launch and chaining rules for a different card (RDNA4), not from our own kernels. This item sets which of our changes stay and which are sent upstream or dropped, so each bump carries less that can clash. Keep: features with no upstream equivalent (remote MoE, KV tiering, pipelined prefill, helpers), our own kernels for new types (the duplicate audit counted 63 of 108 registered rows), and the gfx11 int8 rewrite rules. Move or retire: performance-tuning patches that edit upstream launch, chaining, wave-count or threshold rules (rad0112 to rad0116 and the like).

1. List every patch and rewrite block that edits an upstream launch, chaining, waves-per-EU, load-hint or routing-threshold rule; mark each as feature, our-own-kernel, or upstream-tuning. 2. For each upstream-tuning item, write the upstream issue or pull request text with the stamp and code-object evidence and give it to the owner; upstream already accepted issue 1481 and PR 1486 (chain occupancy) for the next release, so drop the superseded parts at that release. Do not open anything at upstream without the owner's approval. 3. Where the GPU-specific part cannot go upstream (gfx1100 or gfx1201 only), keep it as a rewrite rule in libr3d-bc or libr4d-bc, not a patch on upstream source. 4. Delete the 24 duplicate kernel rows and decide the 8 unsure ones after re-measuring at 2.11.0 (RUM55). 5. After each release, drop a patch when upstream ships its fix, and record which patches were dropped.

(Its step 4, the duplicate kernel rows, is also owned by RUM55.)

Merged from RUM52 (2026-12-22 (AEDT)): cheaper ports.

- Per cluster (KV cache and tier; expert route record and replay; MoE remote handoff; TP ownership and pipelined prefill), count anchors per file and patch from pin-triage; rank by anchors changed in the last three upstream releases.
- Merge each cluster's patches into one patch per area with fewer, larger anchors (same resulting source bytes, proved by composed-tree equality).
- Mark upstream-general pieces and prepare upstream PR text in our own words; nothing goes upstream without telling the owner first.
- pin-triage prints, for each failing anchor, the closest upstream text and a proposed find/replace, re-checked against the new source.
- Review plans and git hooks for overlap and dead entries.
- Keep stage and build identity exact; no duplicate builds; keep the CI pin and release-record checks.

### Reducing the cost of a bump (2026-12-24, owner: keep reducing it on each bump)

**Where the work went**, from git history:

| Bump | Patches repaired | Files changed | Main cost |
|---|---:|---:|---|
| 2.5.0 | 35 | not counted | patches |
| 2.6.0 | 17 | not counted | patches |
| 2.7.0 | 10 | not counted | patches |
| 2.8.0 | 12 | not counted | patches |
| 2.9.0 | 5 | 37 | patches |
| 2.11.0 | 12 | 127 | patches, speed losses found late |
| 2.12.0 | 13 | 171 | speed losses; `pin-bump` recorded 17 times |
| 2.12.1 | 3 | 32 | `pin-bump` recorded 14 times over 7 hours |
| 2.13.0 (triage) | 3, and 1 include | - | not run |

Patches repaired counts existing `patch.py` files changed in the bump PR, which includes repairs not caused by upstream.

- **Patches are no longer the largest cost.** In 2.12.1 the patch port was the branch's first commit. The PR merged 9.6 hours later. The fixes in between were to our own tools and tests: the check of eagerly bound plugins, a missing scratch folder, a test without event stand-ins, and a stored kernel record that an earlier PR (#3432) had made stale.
- **The same patches come back.** Of the eight bumps, rad0002, rad0081 and rad0082 were repaired in six, rad0017 and rad0048 in five, rad0083 and rad0086 in four.
- **Long anchors break.** The five KV cache patches (rad0080 to 0083, 0132) hold 186 of 851 upstream anchors but half of all anchor text; rad0082 alone holds a third. The one that breaks in 2.13.0 only tidies upstream code.

**Reductions, ranked by the effort expected to be saved:**

| # | Change | Saves | Size | Proposed owner |
|---|---|---|---|---|
| 1 | `pin-bump` keys the lane build and its checks on the content that is built (pin, patches, components, build tools), not on the controller commit. A record commit, a docs change or an unrelated merge of main then reuses the finished phases. Merge main once, before the run | Most repeats of `pin-bump` | M | codex-rum64-212 |
| 2 | Compare kernels and speed before tuning (steps 1 to 5 above), and keep the launch-rule patches (rad0112, 0114, 0115) on the retire list | The long tail of 2.11 and 2.12.0 | M | bigcherry-4 |
| 3 | `pin-triage --compose`: apply every source to a copy of the target, compile the touched units syntax-only, compare plugin ABI, and list new rows that shadow ours. `pin-bump` also writes `abi-version`, as it already writes `built-against` | Stops found one at a time; eight hand edits | M | codex-nck13 |
| 4 | KV cache patches: our code moves into the component, short hooks stay in upstream's files. Design and steps: [RUM74](RUM74.md) | The three patches repaired most often in the scheduler area | L | bigcherry-2, design by bigcherry-3 |
| 5 | Patch rules in `patch-lint`: anchor on the shortest unique text; add fields at the end of a struct by its closing line; no edit that only tidies upstream code. Report anchors over 400 bytes, then shorten them when a patch is next touched | rad0048 on every added field, part of rad0082 | S | codex-nck13 |
| 6 | Stored kernel records are checked in the PR that changes a kernel, not in the next bump | One stop and one card session | S | bigcherry-2 |
| 7 | rad0002: our five files move into the component, four edits in `ctx` go. Most edits are already one line. Steps: [RUM75](../../active/patching-radiance-upstream/RUM75.md) | Little per bump; ends patching our own files | S | codex-rum64-212, after RUM73 |
| 8 | Drop what upstream now has: expert window in rad0126 | Small, in RUM73 | S | codex-rum64-212 |
| 9 | A scheduled job runs `pin-triage --compose` when upstream tags a release and attaches the report to an issue | A half day of waiting per bump | S, after 3 | codex-nck13 |

Owned-kernel origins are already tracked (`origins.toml`, three units, all unchanged in 2.13.0). The fork publish follows the release and adds no bump step (RUM70).

Needs the owner's approval: offering our general fixes (rad0073, rad0079) to upstream. Each accepted one is a patch we stop carrying.

Order: 3 and 5 help 2.13.0 if they are ready in time, but the bump does not wait for them. 1 comes before the next bump. 4 and 7 are separate work.

## Detailed Solution & Technical Design

Upstream state read on 2026-12-21 (tracker of the upstream repository):

| Upstream item | Matches | State | Our action |
|---|---|---|---|
| issue 1481 and PR 1486: chain occupancy bound makes chained launches wait behind barriers (Qwen4, 12 percent) | rad0113, the chain rule in rad0112, the unchained output heads | accepted, merged by hand, ships in the next release | keep our patches until then; drop the superseded parts at that release |
| issue 1491: long-prompt prefill slower because prefill passes no longer credit expert heat | possible Flash-Next prefill effect | fix accepted (skip limited to SSD-tiered models), next release | measure long prefill on Flash-Next; take the release |
| issue 1489: Flash-Next slower since 2.4.1 | our Flash-Next history | open | watch |
| PR 1531: the chaining off switch still resolves chained kernel forms | affects chaining A/B runs | open | do not use that switch as a control until fixed |
| gfx1201 forced wave counts and non-temporal activation loads (rad0112) | 27B R9700 loss | no matching upstream report found in the 50 most recently updated items | keep our patch; reporting it upstream needs the owner's approval |

Open losses with no upstream report found: Qwen4 MoE down projection (lowered down-projection row thresholds), Qwen4 long prefill, GDN ordering behind the unchained paired K-parallel int8 kernel.

## Code Samples & Guidance



## Files

Bump tooling (pin-bump orchestrator and its reference in docs/reference/build), tools/lab/radiance harnesses, rad-kbench replay inputs, evidence records under docs/evidence.

## Validation

Run the gate on the 2.9.0 and 2.11.0 pair: it must flag the R9700 int8 wave and load change, the barrier growth on chained launches and the lower down-projection thresholds, without a full serving comparison for the kernel findings.

Merged from RUM62: patch-lint and the unit-ownership test pass; after a release each retired patch is gone and the profile comparison of RUM60 shows no regression against the previous release.

## Effort & Risk

Medium. Replay inputs need one capture per served model on the current release. A kernel replay does not see engine scheduling, so the profile comparison stays necessary.

## Standards



## Acceptance Criteria

A later bump records a baseline before its first port change; every slower kernel row or added barrier is listed before tuning starts; the upstream watch table is current at ship time; no release is skipped.

Merged from RUM62: Every upstream-tuning patch has an owner, an upstream report (or an owner decision not to report) and a retire condition; the count of patches that edit upstream launch or chaining rules falls at each bump.

Merged from RUM52: two real bumps compared for phase and cache timings, with resume and rollback; a pin without a release record cannot merge.

Each bump records patches repaired, `pin-bump` runs, stops with their causes, and hours from start to merge. Targets for the bump after 2.13.0: no more than two full `pin-bump` runs, no stop that `pin-triage --compose` could have shown, and no hand edit of a version or ABI number.

## Notes

2026-12-21 (bigcherry-2): concrete checks for steps 3 and 5, found on the 2.9.0 to 2.11.0 port. (a) In the per-launch profile, count dispatches with the barrier bit set per kernel pair: a chained kernel that was unordered on the old release and is ordered on the new one is the loss (GDN update behind gemm_i8_kpar2: 0 of 240 to 270 of 270). (b) In the static scan, grep for a new kernel that has no chained instantiation, and for hard-coded wave or block caps in launch sites (384 waves, 128 blocks): both turn a launch plain and order the next one. (c) Read the gfx1100 and gfx1201 code objects (VGPR count, spill count, requested waves) for every kernel whose waves-per-EU attribute changed. The open losses are tracked in RUM61, the patch policy in RUM62, the bump-branch gate in RUM63.

2026-12-22 (AEDT): RUM62 merged into this item. Upstream reports still need the owner's approval.

2026-12-25: the bounded IQR row (`moe_gemm_iqr_bounded_bc`, from KSR12) is owned by KSR11, which keeps the experimental inventory. Its `rows.toml` entry names RUM60 since #3791; this item is only the port audit, so repoint it when that file next changes.

Merged from RUM61 (2026-12-22 (AEDT)): the 2.11 decode losses still open on 2.12, as the bump owner reports them (RUM61 keeps the measurements):
1. GDN ordering behind the unchained paired K-parallel int8 kernel: needs stamps.
2. Head eligibility changed in 2.12: the ordered bit is unproven.
3. MoE tile experiment retained: needs a matched A/B.
4. Wide SB256 spills: need a gfx1201 test.
5. Group128, relu2 and non-temporal loads: unmeasured.
6. Qwen4 prefill: three LDS wait omissions confirmed in both builds, fixed on the bump branch, timing pending.
7. Upstream MTP group count matches rad0117: acceptance needs live runs.
Each needs a card A/B on Qwen4 and the 27B (1 and 8 requests) or a recorded no-effect, as in RUM61's validation.

2026-12-24 — Reductions 3 and 5. The optional `pin-triage TAG --compose` pass uses one fresh target copy per patched source, with the existing gfx1100 and gfx1201 syntax gates. It reports ABI differences and possible new row shadows from source literals. Conditional or generated names still require the built-plugin check. The declaration phase reads the target commit's ABI before checkout. Patch lint flagged 51 long anchors and five possible closing-line replacements on the initial tree. Review each at its next functional edit. The 126 bump and triage tests and 66 patch and repair tests passed, with some shared tests.

2026-12-24 (AEDT), bigcherry-3: where our changes to upstream files stand in bc-radiance 2121.3.0, counted from the generated fork (v2.12.1 against our 50 patches, without `bigcherry/`). Outside tests, existing files gain 5,058 lines and lose 666; the patches also add whole files.

| Patch | Lines added, tests included | What could leave the patch |
|---|---:|---|
| rad0056 | 2,854 | 1,926 lines are three new kernel headers under `libr4d/`, also used by libr3d-bc (`bc_b16_prefill_impl.h`, `bc_b16_decode_impl.h`, `bc_kv_rows.h`). They are candidates for our own libraries (KSR05, cluster C6) |
| rad0082 | 1,947 | the largest edit of an upstream file: `core/mem/prefix.cpp` gains 901 lines and loses 190 in this patch alone. Reduction 4 must start from this file, not only from `kvtier.cpp` |
| rad0002 | 1,040 | reduction 7 |
| rad0016, rad0017 | 1,464 | mostly new `core/plugin/bc_*` files; the edits themselves are small |

Carry forward the 2.13.0 bump audit from RUM73. bigcherry-2 should reconstruct the #3731 port timeline, repairs, pin-bump runs and stop causes from saved logs and mark missing data unknown. Include the 2.12.1 R9700 INT8 graph selection for Qwen4 and Flash-Next, separating a row match from proof of dispatch.

2026-12-27, closed. Reductions 1, 2 (steps 1 to 3 and the speed scan), 3, 5 and 8 are done. 4 is RUM74, 7 is RUM75. The working rules are now in `docs/reference/build/PIN_BUMP.md`. The launch-rule patches (rad0112, 0114, 0115, 0116) are in the patch list of KSR05. 9 (automatic triage of a new upstream release) is now step 8 of [RUM74](RUM74.md). Dropped: 6 (check of stored kernel records in the pull request) and the audit of the 2.13.0 upgrade. The acceptance speaks of a later upgrade, so it was not proven here.

Still true: nothing goes to upstream without the owner's approval, rad0073 and rad0079 included.

## Change Log

- 2026-12-20T19:12:31.763304+00:00 (created-by): Created by bigcherry-1
- 2026-12-20T19:12:51.101803+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-20T21:03:54.899041+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:31:05.409080+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-22T02:20:47.140257+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-22T05:42:54.700849+00:00 (updated-by): Updated: section:notes
- 2026-12-24T03:35:24.447631+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-24T04:04:38.803679+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:11:57.129136+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:23:22.927748+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:28:56.204969+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:29:41.433832+00:00 (updated-by): Updated: section:notes
- 2026-12-27T12:20:52.100356+00:00 (state-transition): State: pending → completed
- 2026-12-27T15:50:10.748261+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-27T15:51:17.491254+00:00 (updated-by): Updated: section:notes
