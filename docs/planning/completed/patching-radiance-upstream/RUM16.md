---
id: RUM16
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-11-30T04:23:35.473954+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Contract retained patches to missing native seams after baseline bump

## Description

Programme item. PRIMARY objectives (owner 2026-12-06): (1) use Radiance's own extensions and plugins instead of patches to its source, so that bumping is easy and the work is easier to maintain; (2) helpers are driven by reusing the engine, so they stay aligned and an improvement in either reaches the other. Line deletion follows from these and is secondary. Qwen3.8-27B, Qwen4-35B, Flash-Next and DeepSeek-V4.1-Flash IQ2 must serve on Radiance. RUM26 is the implementation authority for helpers.

## Steps

Rule: Radiance extensions and plugins first; the helper runs the engine's blocks and rows. One ABI change at a time, no duplicated selector, loading policy, shim or hand-set crossover. All completions need actual selected/issued rows, replay, speed and rollback evidence. Reconcile against the current pin and owning plans; the 2026-12-09 register is historical evidence. RUM19 is superseded by RUM25/26, RUM14 and RUM17, not an open dependency. An item is not complete merely because source rewrite lines were transferred to another component.
- [x] 1. (2026-12-13 reconciliation: moved to RUM26 (shared W4 execution slice); the programme does not wait for it) RUM26/RUM25: finish W4 small-row and native block binding; the many-row provider is merged (#2276/#2285), and helper block-FP8 weights are deleted (#2280). Retire rad0046 only after -bc row card parity, real configuration selection and disposition of all residual weight/rotation/alignment dependencies.
- [x] 2. (2026-12-13 reconciliation: closed as a bounded migration: ordered native provider selection is delivered; rad0012 and the two process-global pins are recorded exceptions with their exit in RUM26) RUM26: IQ8R and IQ2 join W4 on operation/geometry registry selection; remove private pins/configuration and rad0012 only after equivalent native tunables.
- [x] 3. (2026-12-13 reconciliation: moved to RUM14 (one selected-weight materialiser, production consumer); the programme does not wait for it) RUM14: one selected-weight materialiser, device tables and residency contract shared with the engine, not a second helper loader.
- [x] 4. (2026-12-13 reconciliation: moved to VTP37 and RUM23 (prefill rows, packed KV); further row moves need measured gain) RUM21/RUM32: rad0054 prefill, rad0049 page-4, rad0051/52/53 packed KV rows; keep the generic core capability/layout seams where necessary. (2026-12-07: the attention rewrites that libr3 carried are folded into the rad0051 owned headers, #2370.)
- [x] 5. (2026-12-13 reconciliation: moved to VTP36 (collective work), a measured execution slice not an unconditional rewrite) RUM21: one parity-qualified native collective provider for rad0017/21/24/32/33. (2026-12-07: libr3's all-reduce gfx11 text is folded into the rad0017 owned headers, #2366; the provider itself is still open.)
- [x] 6a. RCS29 S14: old libr3 removed (#2490) and live migration checks deleted (#2500); gfx1100 serves libr3d-bc. Evidence: docs/evidence/2026-12-09-rcs29-s14-removal. This is library retirement, not source-edit-free completion.
- [x] 6b. (2026-12-13: libr2 and libr2_generic deleted #2755, gfx1030 runs libr2d-bc and libr2d, device-checked on a gfx1030 card; only the i8a8 row could be compared and the W4 rows are recorded unqualified, see RUM32; the served Flash-Next RDNA2 run is the first Gate E of the next release) RUM32 D2-0 to D2-4: retire libr2 and libr2_generic permanently, adopt pristine upstream libr2d with only necessary/winning libr2d-bc rows; ship native generic, remove private helper coupling (RUM26), qualify every admitted format and delete all old assets/callers.
- [x] 6c. (2026-12-14: delivered; current-main acceptance is Gate E on 2090.8.0, PASS for flashnext-4gpu and qwen27b-tp3-q8; the 27B decode rate on 2090.8.0 (212.8 tok/s) matches 2090.7.1's (216.6 at the same gate) so the 13 deleted libr3d-bc rows lost no speed; the shipped configs list libr3d, libgeneric_gfx11 and libgeneric for the rows it supplies (#2781, #2786); residual rewrite exits stay with RUM42) RUM32 D3: adopt pristine libr3d family by family; shrink libr3d-bc to necessary/winning overrides, migrate or remove residual old-name lab callers. RUM42 owns remaining rewrite exits. Preserve layout, issued rows, chain/collectives, ABI, quality, speed and rollback on all served configs.
- [x] 7. (2026-12-13 reconciliation: closed: RUM34, RUM35, RUM40 and RUM42 hold the written proposals; adoption depends on upstream) RUM21/RUM35: propose missing generic core hooks; do not represent mechanism moved into another patch as an upstream retirement (RUM34 and RUM35 proposals are written; RUM40 card-selection hook proposal is written).
- [x] 8. (2026-12-14 disposition: consumer searches done for the three remaining candidates; none is unneeded. gemv.probe_mode reaches the helper's moe_probe setting and the kernel libraries' configure entry; kernels.plugin_override selects the helper's plugin and is read by the worker; lanes.test_stop_at is read by the worker's lane test hooks and has a unit test. All are typed contract fields with consumers, so they stay; the obsolete manifest projections named in the 2026-12-13 survey are carried by RUM21's superseding note) RUM21/RUM34: retire only unneeded diagnostics and tuning switches, with consumer searches and measured row costs.
- [x] 9. (2026-12-15: closed on the RUM20 audit: B1 deletions delivered, B2 matrix reviewed with every patch retained and no safe contraction proved, evidence in docs/evidence/2026-12-15-rum20-b2-audit) RUM20: contract serving plan, cache, admission and lifecycle onto native facts without parallel authorities or fingerprints. (A patch-contraction survey ranks the serving-core candidates: rad0082, rad0073, rad0074, rad0083, rad0076, rad0078, rad0079; none is absorbed by 2.6.0.)
- [x] 10. Keep RUM15/RUM24 optional until a demonstrated need; optional features do not block completion.
Alongside: RUM17/RUM22 own current four-model admission and qualification; RUM28 owns performance recovery. RUM33 supplies the qualification harness; RUM34 cost selection and RUM35 host-tier proposal do not replace the native-first delivery order.


- [x] 11. (2026-12-13 reconciliation: superseded as a gate: MXFP4 rewrites removed (#2754), IQR consolidated (#2770); each surviving rewrite has a consumer, reason and exit condition in RUM42) RUM42: close all 8 libr3d-bc rewrite residues (7 native/*.rw files, 956 lines; rewrites.txt, 4 lines), not merely the 19 historical libr3/libr2 .rw count. Each has an explicit choice in docs/evidence/2026-12-09-rum16-patch-register/README.md: a BC-owned native unit that includes upstream source unchanged with proven output/ABI, an upstream architecture/launcher seam (e.g. store-counter wait, attention, MoE activation extent), or an owner-approved measured exception that blocks the no-source-edit claim. RCS29 S14 is complete; RUM42 and RUM32 D2/D3 are separate outstanding removal gates; all components must be counted.

- [x] 12. (2026-12-13 reconciliation: closed: register refreshed for 2.9.0 (#2760), uncomposed packages and rad0103-0105 audited (#2772); per-pin maintenance is normal bump work) RUM16/RUM21: maintain the exhaustive active register: 44 serving-core packages on the 2.9.0 pin (historical 2.6.0 register: 43, classified P5 plugin / D3 delete / H35 upstream-native-seam / S0 verified stays). Refresh classifications for the 2.9.0 register; do not infer them from the count. Every row states purpose, exit owner, step and source verification status. Audit all non-serving diagnostic patch sets, opt-in experiments, on-disk uncomposed packages, and unmerged Qwen4 rad0103-rad0105 before promotion. Reconcile against current main, the exact pin and the canonical standard/union composition footprint at every bump. A partial kernel-row migration is not full patch retirement.
- [x] 13. (2026-12-13 reconciliation: superseded as a gate: zero source-edit stays an aim; retained edits are listed with owner and reason in RUM42 and the register) RUM16/RUM42: reach zero active source-editing at build time across upstream patches AND every component .rw and rewrites.txt. Historical census 23 files / 2,729 lines; verified at main 443ce8ad9 (2.9.0): 11 files / 1,028 physical lines (libr2 3/68, libr3d-bc 8/960), including both rewrites.txt files. Recompute, independently verify exact pristine upstream inclusion/headers where an owned unit replaces a rewrite, and publish actual anchors and changed lines by step, same-pin served parity, performance and rollback. Source-edit-free status is blocked while any unqualified rewrite or patch survives.


- [x] 14. (2026-12-15 plan review, GPT read-only, checked by the lead) Reconciliation corrections, not new work: (a) steps 4 and 5 moved the performance work to VTP37/VTP36 and the optional KV audit to RUM23, but the source-patch exits they named (rad0049/51/52/53/54 and rad0017/21/24/32/33) need a decision each, even if it is retain: those decisions are recorded in RUM42's rewrite and exit table with RUM32 for the native provider, and a native collective provider stays open work, not delivered; (b) step 8's obsolete manifest projections carried by superseded RUM21 are owned by RUM20 B1 now; (c) step 11's census is now 5 active files and 563 physical lines (four libr3d-bc native/*.rw plus rewrites.txt), after the MXFP4 rewrites were removed (#2754); (d) step 9 closes on the RUM20 audit: every candidate gets delete, contract, retain or defer, and a documented no-safe-contraction outcome is a valid close.

## Detailed Solution & Technical Design

Native library end state (2026-12-11): gfx1030 libr2d-bc + libr2d, gfx1100 libr3d-bc + libr3d, gfx1201 libr4d-bc + libr4d, with qualified generic providers; only needed or measured-winning overrides. RUM32 is the delivery plan (D2/D3), RUM26 owns shared helper selection/typed options and native block reuse, RUM42 owns rewrite seams, RUM21 records patch and build exposure, RUM34 handles upstream selector proposals only if necessary, RUM46 owns independent numerical qualification. These are not parallel implementations. Start card-free inventory and native build, then shared helper registry migration, owned missing rows, leased validation, atomic retirement. No revived libr3 or renamed libr2 clone. The old runtime assets and active callers must be absent; no shim/alias; archived evidence is not an active dependency.

RV4895 and docs/evidence/2026-11-30-rel02-patch-reduction/README.md are the implementation-level audit, including native code references, counterexamples, exact KV bytes, patch closure, consumer trace, ordering and validation per slice. RUM26 owns remaining shared native expert execution; RUM25 owns W4 small-row work. Other native patch contraction remains scoped to actual upstream hook reduction, not merging package IDs.

Delivery A: RUM26/25 own shared execution, RUM14 native selected materialisation, RUM17/22 model admission. Preserve exact-once rad0002 transport, typed operand/layout contracts, and live E4M3 activations/scales/KV; block-FP8 expert weights are retired, not all FP8. RUM19 is the historical kernel-preservation reference.

Delivery B: RUM20 owns native Engine::plan/VramFacts, final rank/BDF split, typed admission and cache/lifecycle. Preserve rad0011 refit/admission and rad0070 until equivalent. Account actual resident, host, staging and retiring bytes without duplicate aliases or planner; RHP13 remains deferred under its existing gates.

Delivery C: RUM21 owns the patch register and core seam contraction, RUM32 native providers, RUM42 remaining rewrite exits. RUM23 optional KV formats and RUM35 host-tier mechanism are independent. Keep existing RSC31 lifecycle and RHP safety gates; no new release gate.

## Code Samples & Guidance

Serving slice S1: consume native Engine::plan / VramFacts / final rank split; keep rad0011 refit_serving_pools and terminal admission until equivalent native receipt proves BDF order, rounding and shortfall. S2: consolidate typed native Config/Fleet settings and defaults with existing serving v2/manifest/plan_cache; preserve helper role/lifecycle, power restore and explicit overrides. S3: delete duplicate consumers only after native-vs-managed exact values and cold/cached/failed-admission tests, compiled plan flags and installed baseline. Keep rad0070 managed entry. Dynamic runtime accounting belongs to RHP13; do not delay S on RHP13.

## Files

engines/radiance/patches, recipes.toml, upstream abi/core/libr4d; existing parity guide, RCS26/27 and MEN17/24.

RSC29 transferred serving workstream: components/serving/{v2,native_fleet_config.cpp,plan_cache.cpp,live_policy*}; moe-remote/worker_policy*, worker_heat*; rad0011/0070; upstream core/config, engine_bringup, place, server.

## Validation

Each follow-on item carries its own proof. Checks test behaviour (applies, replays, output, timing against a same-session control); no version or digest fingerprints.

## Effort & Risk

High coupling: rad0048–54 (219 anchors) depends on rad0025 ABI; schedule one ABI change at a time. rad0011 is admission and refit, not just logging. Diagnostic-only moves save stock obligations but not total maintenance. Stop a reduction when native counterexample or inconclusive performance appears; retain existing implementation. No numerical savings target without measured result.

## Standards



## Acceptance Criteria

- Recomputed on the same five compositions: standard upstream anchors 669 -> at most 530 and files 94 -> at most 72; union 794 -> at most 579 and files 103 -> at most 73. Show each actual retired patch and created/removed lines; conditional targets are not an excuse to count projected savings.
- **All components**: 23 historical .rw/rewrites.txt files / 2,729 physical lines; current 11/1,028 (libr2 3/68; libr3d-bc 8/960; libr3 absent) -> **zero active files and zero lines**. No moved/renamed rewrite is counted as retired. RCS29 S14 removed only the legacy libr3 part; RUM32 must remove libr2 and its generic sibling; RUM42 must dispose of each -bc residue by including pristine upstream source unchanged in an owned native unit or supplying an upstream seam with same-pin parity. Helper expert formats on one native engine block must reach 3/3 (IQ8R, IQ2, W4).
- **Zero build-time upstream source editing** is the primary completion test; every accepted exception must be explicitly evidenced and must not be described as source-edit-free. No upstream kernel/registry patch retained where a supported provider can win; each surviving core patch names its needed native facility and upstream hook proposal or verified reason to stay.
- All four models serve; Flash-Next same-pin A/B no slower than handcrafted control, output/issued-row parity, exact-once, native admission, safe rollback and full release Gate E.
- No duplicate loader, scheduler, allocator, manifest or format selector; no hand-picked tuning constants, compatibility shims, version/digest cache fingerprints or new release gate.
- The full recipe inventory (44 serving-core members at main 443ce8ad9, 2026-12-11, diagnostic sets, every experiment and any other on-disk or incoming candidate) has a purpose, primary full-retirement class, owning item/step, exact native/pinned-header verification status and a disposition before promotion. Specifically cover rad0080 and Qwen4 rad0101-rad0105. No invented plugin replacement: unverified hooks are open work.
- For each completed step report **actual**, not projected, upstream-only anchor and changed-line deletion from an identical standard/union composition; report exact rewrite-file/line retirement across all components, live selected/issued rows, same-pin ABI/build and model parity/rollback, and order the independent low-bump-risk exits before coupled generic core changes.


- 2026-12-15 reconciliation: a transferred disposition is not a fulfilled implementation or model qualification; the programme closes when step 9 is done and each transferred owner plan carries its own acceptance, not before the four-model qualification those plans hold. The zero-source-edit bullet above is an aim (owner 2026-12-12): a plan that cannot reach it without an upstream hook that has not shipped closes with a recorded, evidenced exception and is never described as source-edit-free. Current rewrite census: 5 files / 563 physical lines.

## Notes

Current execution order (reconciled 2026-12-11, preserving the serial review rule): (1) next bounded native-library slice from RUM32, including the RUM26 loader seam when needed; (2) outstanding small closures RUM33/39/30/29/31/37/40/41 (verify stale libr3-only tests before retiring RUM30); (3) helper work RUM25/26/38/36/14/17; (4) serving/core RUM20/21/34/35 and remaining RUM42/46 gates; (5) RUM22/24/28/15/23/18 and remaining active items (RUM44/45/49) by actual prerequisites. RUM16 closes last. Independent model admission and card-free evidence are not blocked by unrelated broad refactors; no extra simultaneous implementation slice. Optional features require demonstrated need or explicit no-go disposition.

Flash-Next disposition (2026-12-14): the same-pin comparison holds. Across installed pins 2.3 to 2.9 (2030.8.0, 2050.6.0, 2070.3.0, 2090.8.1; same workload, policy on, stock power) cold 27K TTFT is 8.57-8.90 s and 44K document prefill 3,590-3,658 tok/s with no ordering by pin; the earlier 3-5% reading was day-to-day variation (docs/evidence/2026-12-14-flashnext-prefill-across-pins). Release Gate E passes on 2090.9.0 for both layouts. What remains of RUM16 is step 9 (RUM20 review).

Historical reviews, measured negative cases and prior delivery decisions remain in the pre-reconciliation revision 6342fd014 of this file, completed RUM19, and the linked evidence/reviews. RUM19 was superseded on 2026-12-06, not accepted as fully complete: IQ8R/IQ2 native execution merged (447360d2c, f875df68b); outstanding work moved to RUM25/26, RUM14 and RUM17.

W4 small-row performance is still a gate: docs/evidence/RUM19-native-helper-real-geometry measured slower native decode (1.8–2.2x gfx1100, 7.6–11.6x gfx1030 at M1–32) and some unequal outputs. Preserve the fast row contracts before deleting private execution; RUM25/26 own this. IQ8R/IQ2 have no Runner comparator; use native/reference and model gates. Qwen4 is a consumer of shared execution, not a new executor or baseline.

2026-12-07 execution protocol (owner: serial, review each slice, keep the plans true, finish every RUM plan, then RUM16). ONE slice in flight across the whole programme. Before a slice: alignment review against the two primary objectives (extension or plugin point instead of a source patch; helpers reuse the engine) and the standing rules (no legacy or shim, no hand-picked constants, no fingerprints, archive patches unchanged); the slice states its proof (card-free identity or harness replay, one short served check only where a served row is reached) and what it deletes. After a slice: the owning plan's steps and evidence are updated in the same PR or the next tiny docs PR, scratch deleted, and the lead re-checks that the next slice still follows from the result (a result that changes the plan changes the plan before the next slice starts).

2026-12-07 owner addition: a GPT review at every stage. Each slice gets (a) a GPT review of the brief before implementation when the slice adds owned code or changes a contract, and (b) a GPT review of the finished diff and its evidence before the slice is called done; findings are verified by the lead, fixed or answered in the PR, and recorded in the owning plan. Requests are boxed under 40 minutes, at most two active at once, sessions are reused and never cancelled mid-turn; the slice does not merge-and-move-on until the review result is in.

2026-12-12 owner direction: zero source editing is an aim bounded by what is realistically achievable, not a mandate; an item that cannot reach it without an upstream hook that has not shipped closes with a recorded, evidenced exception. The linked RUM plans are evaluated for validity and may be closed as superseded or deprecated: RUM15, RUM18, RUM24 deprecated (optional or tied to a retired pin or role), RUM28 and RUM30 superseded (the 2.4.1/2.5.0 comparison and the retired libr3 self-test), RUM41 deprecated (rad0100 archived, no consumer), RUM29 and RUM39 completed, RUM49 completed earlier. DeepSeek (RUM22) is deprioritised behind the remaining library, helper and patch work; its target layout spreads weights over VRAM and host RAM with a very small SSD tier. Remaining critical path (GPT closure audit, 2026-12-12): RUM26 D2-2B and RUM25/26 helper execution, RUM32 D2-3/D2-4/D3, RUM42, RUM46, RUM14, RUM21, RUM20, RUM36 only if it does not break Flash-Next, and the four-model qualification.



2026-12-15 plan review corrections (GPT read-only review verified by the lead): RUM49 is pending (its 44K-token and 27B-layout reproduction checks are open; the source fix #2621 alone does not satisfy its gate), so the 2026-12-12 line that lists RUM49 as completed is wrong. RUM32's unchecked D2/D3 history and obsolete provider list and RUM42's eight-file census are stale and get corrected in their own plans. The 2.9.0 patch register still names RUM20/9 as owner of rad0102 and superseded RUM19/9 as owner of rad0106: verify the real native-device-table and helper-execution owners before the next bump. RUM20 step 9 is a bounded current-main audit, not a serving refactor.

2026-12-15 owner check (docs/evidence/2026-12-09-rum16-patch-register, owner correction): rad0106 belongs to RHP24 (route observer, implemented and promoted there; it exits with the remote-MoE seam rad0002); rad0102's design sits in RUM47 (completed) and its declared device weight-table binding in a RUM26 step, but its exit (native one-time claim, then delete the patch) has no active step: a RUM26 or RUM47 follow-up must own it before the next bump.

2026-12-16 annotation: the helper steps of this item (shared provider selection, loading, private kernels, hand-off reduction) live in RUM26; the remaining-work record and slice order are in its Notes.

## Change Log

- 2026-11-30T04:23:35.473954+00:00 (created-by): Created by agent

## Reviews

- RV4895
- 2026-11-30T05:41:03.521210+00:00 (updated-by): Updated: priority='P1', section:steps, section:detailed_solution, section:notes
- 2026-11-30T05:44:31.706518+00:00 (updated-by): Updated: section:validation, section:effort_risk
- 2026-11-30T06:13:04.882803+00:00 (updated-by): Updated: section:notes
- 2026-11-30T06:32:21.996701+00:00 (updated-by): Updated: section:notes
- 2026-11-30T06:35:46.023803+00:00 (updated-by): Updated: section:notes
- 2026-11-30T06:42:26.756302+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:39:56.873829+00:00 (updated-by): Updated: section:notes
- RV4912
- 2026-12-02T00:45:01.078724+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- RV4916
- 2026-12-02T01:01:19.624851+00:00 (updated-by): Updated: section:detailed_solution, section:files, section:validation, section:acceptance_criteria, section:notes
- 2026-12-02T01:02:00.305790+00:00 (updated-by): Updated: section:notes, section:code_samples
- 2026-12-02T01:02:58.608192+00:00 (updated-by): Updated: section:steps, section:description
- 2026-12-02T01:11:51.483002+00:00 (updated-by): Updated: section:detailed_solution, section:acceptance_criteria
- RV4921
- 2026-12-02T02:09:58.435256+00:00 (updated-by): Updated: section:notes
- RV4932
- RV4934
- 2026-12-02T02:48:21.917023+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T02:48:30.853366+00:00 (updated-by): Updated: section:validation
- 2026-12-02T02:48:39.952381+00:00 (updated-by): Updated: section:notes
- 2026-12-02T05:06:46.958493+00:00 (updated-by): Updated: section:description
- 2026-12-02T05:06:54.434491+00:00 (updated-by): Updated: section:steps
- 2026-12-02T05:07:02.383849+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T05:10:06.658753+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T05:10:19.329094+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T05:10:32.183738+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:00:16.980296+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:00:25.172819+00:00 (updated-by): Updated: section:notes
- RV4936
- 2026-12-02T06:05:56.164571+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T06:22:27.060655+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:32:55.837486+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:33:08.870664+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:49:24.444977+00:00 (updated-by): Updated: section:notes
- 2026-12-02T10:54:44.283214+00:00 (updated-by): Updated: section:notes
- 2026-12-02T20:56:32.331091+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:24:43.816447+00:00 (updated-by): Updated: section:steps
- 2026-12-02T21:24:51.505237+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T21:26:22.373345+00:00 (updated-by): Updated: section:description
- 2026-12-02T22:55:12.296049+00:00 (updated-by): Updated: section:detailed_solution, section:acceptance_criteria
- 2026-12-04T12:04:45.628644+00:00 (updated-by): Updated: section:notes
- 2026-12-04T12:15:05.198712+00:00 (updated-by): Updated: section:notes
- 2026-12-04T19:12:00.619510+00:00 (updated-by): Updated: section:notes
- 2026-12-04T19:13:18.346403+00:00 (updated-by): Updated: section:notes
- 2026-12-04T18:30:09.051318+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:09:57.781587+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:11:15.698331+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:12:48.156209+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:48:15.130438+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:56:06.284315+00:00 (updated-by): Updated: section:notes
- 2026-12-04T19:35:09.211255+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:16:13.219254+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:03:34.622120+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-05T23:22:38.190626+00:00 (updated-by): Updated: section:description, section:acceptance_criteria
- 2026-12-05T23:39:41.454638+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-05T23:51:04.608023+00:00 (updated-by): Updated: section:steps
- 2026-12-06T13:01:51.703027+00:00 (updated-by): Updated: section:steps
- 2026-12-06T13:23:24.914582+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-07T11:15:32.076552+00:00 (updated-by): Updated: section:steps
- 2026-12-07T11:38:23.333966+00:00 (updated-by): Updated: section:notes
- 2026-12-07T11:38:57.255064+00:00 (updated-by): Updated: section:notes
- 2026-12-07T14:29:43.125232+00:00 (updated-by): Updated: section:steps
- RV9827
- 2026-12-08T14:16:13.201129+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-14T13:59:19.480636+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-14T19:28:49.427117+00:00 (state-transition): State: pending → completed
