---
id: RUM16
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-11-30T04:23:35.473954+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Contract retained patches to missing native seams after baseline bump

## Description

REL02 preflight RV4854 records native overlap; finish larger reductions after first qualified 2.4.x. Distinct from provider and serving migration; no new scheduler/allocator or format feature.

## Steps

1. Freeze exact qualified REL02 candidate and reconcile latest main; resolve stock, diagnostic, all catalog and experiments, regenerate footprint. Carry first candidate slice (rad0022 include, rad0023 diagnostic-only, empty groups) only after its required compile/runtime gates. 2. After baseline: screen rad0055 diagnostic separation with explicit capability refusal, rad0016 native RowFilter/fixed-point reuse and rad0022 narrow tuning carrier; retain if counterexample. 3. Contract KV layout0/retained descriptor seams rad0048–54; coordinate rad0025 ABI dependency; preserve supported formats, exact bytes and capability. 4. Contract rad0020/25/26/27/30 around native prefill; keep TP3, mixed and INT8 delta; rad0036 governor separately. 5. rad0011 only in RSC29 measured-plan slice; preserve rad0070 and RSC26/28 boundaries. 6. For each slice use existing parity gates, archive source/evidence and measure true upstream footprint.

## Detailed Solution & Technical Design

RV4895 and docs/evidence/2026-11-30-rel02-patch-reduction/README.md are the implementation-level audit, including native code references, counterexamples, exact KV bytes, patch closure, consumer trace, ordering and validation per slice. Owned kernels are not a target in this plan; actual upstream hook reduction matters, not merging package IDs.

RV4912 consolidation register: freeze 2.4.1 fe12b49a610b6b7f57f747a84369441a258fabe3 upstream ABI46/composed47, exact stock/diagnostic/experiment closure/hashes. REL02 CANONICAL-BUILD.md records 891ab4799176f7b47f7391f6dc9405ae (slice d63324372ee4746a3f51c8795350292f); verify current package hashes before retirement. Prioritize RHP01 native credited route observation, RUM14 selected-weight materialiser, RHP13 MoveUnit/Mover/HeatEngine/provider seam, RSC29 native VramFacts and plan receipt, post-RSC30 optional transfer admission. Retain rad0002 common MoeQ/FP8 handoff, rad0012 typed helper config and rad0046 row restoration until equivalent native contracts. Keep rad0010/0043/0044/0045 coverage, protected identity and ordered replay until verified; audit rad0039 selection. Existing KV 0048-54, pipeline 0020/25/26/27/30/36, rank 0016, tuning 0022, trace 0055 and plan 0011 audit remains. Record each native symbol, unsupported delta, actual anchor/LOC deletion, consumers, counterexample, build/ABI/parity gates. Upstream generic seam and isolate BC provider; no second registry, scheduler, allocator or config parser.

## Code Samples & Guidance



## Files

engines/radiance/patches, recipes.toml, upstream abi/core/libr4d; existing parity guide, RCS26/27 and MEN17/24.

## Validation

Use docs/evidence/2026-11-30-rel02-patch-reduction/README.md per-slice proofs and existing parity guide. Same-pin native-vs-retained comparison, full composed-source diff, all recipe/experiment closures, rebase/guard/lint and idempotence, rewrite/syntax/compile, actual ABI/row/chain and native owner contract tests, independent correctness/quality and affected performance; no skip passes. Count stock AND union upstream anchors/files and patch-created bytes, not package count alone. Installed Gate E and rollback to matched qualified bundle.

Per slice verify source identity and patch closure, exact-source reapply, stock and diagnostic builds, consumer migration, capability refusal and disabled path parity, actual anchor/LOC delta; never infer safe retirement from similar symbols or merged package IDs.

## Effort & Risk

High coupling: rad0048–54 (219 anchors) depends on rad0025 ABI; schedule one ABI change at a time. rad0011 is admission and refit, not just logging. Diagnostic-only moves save stock obligations but not total maintenance. Stop a reduction when native counterexample or inconclusive performance appears; retain existing implementation. No numerical savings target without measured result.

## Standards



## Acceptance Criteria

Each reduction has native successor/remaining delta and exact evidence, archive intact, no changed default or capability without approval, lower actual maintained footprint. Only source-proven small reductions join initial bump.

## Notes

Owner direction 2026-11-30: prioritize engine patch obligations over independently owned kernel duplication. No additional whole-package retirement proved. REL02 baseline remains first; source-only findings do not qualify the branch.

2026-11-30 first bounded slice on REL02 candidate: rad0022 redundant cstdlib include anchor removed (native engine_bringup.cpp already includes it); rad0023 validated diagnostic now selected only by radiance-diag, no dependent patches or libr3 rewrite references, tool and source preserved. rad0031 retained because rad0032 requires its timeline kernel signature. Removed three empty patch sets, exact resolved source order unchanged except intended rad0023 membership. Stock 36 to 35 patches, 8 fewer anchors; all-composed union 42 patches/659 anchors/84 files, 1 fewer anchor overall. Compared entire old/new production tree: only engine_bringup.cpp (one redundant include) and r4d_ar_oneshot_Nrank_exact.hip (byte-identical to native) differ; gate1 clean; 17 focused offline tests passed. Scope is candidate only; production loses one-shot trace capture, use radiance-diag; full syntax/build and runtime quality/performance still required. Preserve owned kernel implementations. Further seam contraction after baseline.

2026-11-30 diagnostic isolation slice: rad0055 removed from stock/routing/VTP44 sources, retained in radiance-diag. Stock 35->34 patches and 29 fewer stock anchors; union gains one CMake capability anchor, now 660. Native inspector advertises actual compiled capability, absent/false refuses trace before measuring/admission; managed engine also refuses. Four diagnostic files byte-identical to previous stock trace; stock retains required MoE/prefill hooks. All 50 catalog packages, five sources and three tier experiments rebase clean, two rewrite gates and 20 offline mechanics/recipe/coupling tests pass; patch-lint passed using project Python (legacy warnings). New C++ preflight and entry refusal tests authored but not compiled during other agent GPU stress. Canonical build and diagnostic runtime evidence still required. No kernel change.

2026-11-30 KV native sizing seam: rad0048 anchors the packed-format table at the following RadArchProbe declaration comment rather than copying the entire native rad_kv_row_elems implementation. Layout0 continues to call native sizing. Complete stock composed source tree is byte-identical to 41505d3f4; native rewrite gate passes. Three focused tests pass (including compiled ABI/row fixture and reapplication after upstream sizing-body modification). Union anchor bytes 84294->84031, inserted bytes 610142->609942; count unchanged. No ABI/layout/capability or kernel change.

2026-11-30 KV runtime contraction: rad0050 declaration and layer-byte hooks no longer match/copy surrounding native declaration/push or native row/dtype arithmetic. Generic owned packed_kv_model_supported/group_supported/block_bytes names from first definition remove nine rename-only edits from rad0053 (five on upstream targets, four on patch-created files). Intermediate B16-only prefix: all 83 files identical after normalizing only the three helper names, replay idempotent; full stock composed tree byte-identical to feb78e833. 15 targeted offline tests, all 50 catalog entries, five sources and three tier experiment rebase checks, patch-lint, native rewrite and footprint passed. Union 660->651 anchors, upstream-target anchors 625->620, patch-created target anchors 35->31; anchor bytes 84031->83559. No change to packed formats, admission, ABI or kernels. Full rad0050 CMake host fixture and runtime qualification remain outstanding; no heavy build/GPU while other agent measures.

RV4903: bounded bump contraction complete as implementation: 36->34 production patches, 46 stock anchors removed; actual canonical build and 520 syntax checks pass, no rewrite drift. Source-equivalent edits retain exact native and owned paths. Stock trace refusal tested, diagnostic activation evidence remains separate; use RCS27/MEN17 final affected proof. Stop further patch work for baseline. Broader native reuse stays this existing follow-on scope after release; don't close prematurely.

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
