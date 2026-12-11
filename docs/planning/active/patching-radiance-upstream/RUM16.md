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

Programme item. PRIMARY objectives (owner 2026-12-06): (1) use Radiance's own extensions and plugins instead of patches to its source, so that bumping is easy and the work is easier to maintain; (2) helpers are driven by reusing the engine, so they stay aligned and an improvement in either reaches the other. Line deletion follows from these and is secondary. Qwen3.8-27B, Qwen4-35B, Flash-Next and DeepSeek-V4.1-Flash IQ2 must serve on Radiance. RUM26 is the implementation authority for helpers.

## Steps

Rule: Radiance extensions and plugins first; the helper runs the engine's blocks and rows. One ABI change at a time, no duplicated selector, loading policy, shim or hand-set crossover. All completions need actual selected/issued rows, replay, speed and rollback evidence. Status as of 2026-12-09 is in docs/evidence/2026-12-09-rum16-patch-register/README.md; the 2026-12-07 reconciliation is historical. An item is not complete merely because source rewrite lines were transferred to another component.
- [ ] 1. RUM26/RUM25: finish W4 small-row and native block binding; the many-row provider is merged (#2276/#2285), and helper block-FP8 weights are deleted (#2280). Retire rad0046 only after -bc row card parity, real configuration selection and disposition of all residual weight/rotation/alignment dependencies.
- [ ] 2. RUM26: IQ8R and IQ2 join W4 on operation/geometry registry selection; remove private pins/configuration and rad0012 only after equivalent native tunables.
- [ ] 3. RUM14: one selected-weight materialiser, device tables and residency contract shared with the engine, not a second helper loader.
- [ ] 4. RUM21/RUM32: rad0054 prefill, rad0049 page-4, rad0051/52/53 packed KV rows; keep the generic core capability/layout seams where necessary. (2026-12-07: the attention rewrites that libr3 carried are folded into the rad0051 owned headers, #2370.)
- [ ] 5. RUM21: one parity-qualified native collective provider for rad0017/21/24/32/33. (2026-12-07: libr3's all-reduce gfx11 text is folded into the rad0017 owned headers, #2366; the provider itself is still open.)
- [x] 6a. RCS29 S14: old libr3 removed (#2490) and live migration checks deleted (#2500); gfx1100 serves libr3d-bc. Evidence: docs/evidence/2026-12-09-rcs29-s14-removal. This is library retirement, not source-edit-free completion.
- [ ] 6b. RUM32 D2-0 to D2-4: retire libr2 and libr2_generic permanently, adopt pristine upstream libr2d with only necessary/winning libr2d-bc rows; ship native generic, remove private helper coupling (RUM26), qualify every admitted format and delete all old assets/callers.
- [ ] 6c. RUM32 D3: adopt pristine libr3d family by family; shrink libr3d-bc to necessary/winning overrides, migrate or remove residual old-name lab callers. RUM42 owns remaining rewrite exits. Preserve layout, issued rows, chain/collectives, ABI, quality, speed and rollback on all served configs.
- [ ] 7. RUM21/RUM35: propose missing generic core hooks; do not represent mechanism moved into another patch as an upstream retirement (RUM34 and RUM35 proposals are written; RUM40 card-selection hook proposal is written).
- [ ] 8. RUM21/RUM34: retire only unneeded diagnostics and tuning switches, with consumer searches and measured row costs.
- [ ] 9. RUM20: contract serving plan, cache, admission and lifecycle onto native facts without parallel authorities or fingerprints. (A patch-contraction survey ranks the serving-core candidates: rad0082, rad0073, rad0074, rad0083, rad0076, rad0078, rad0079; none is absorbed by 2.6.0.)
- [x] 10. Keep RUM15/RUM24 optional until a demonstrated need; optional features do not block completion.
Alongside: RUM17/RUM22 serve all four models (three serve on 2050.6.0; DeepSeek is blocked); RUM28 owns performance recovery (same-session bisect: document prefill level, cold TTFT about 2% higher from 2050.2.0, unattributed). RUM33 supplies the qualification harness; RUM34 cost selection and RUM35 host-tier proposal do not replace the native-first delivery order.


- [ ] 11. RUM42: close all 8 libr3d-bc rewrite residues (7 native/*.rw files, 956 lines; rewrites.txt, 4 lines), not merely the 19 historical libr3/libr2 .rw count. Each has an explicit choice in docs/evidence/2026-12-09-rum16-patch-register/README.md: a BC-owned native unit that includes upstream source unchanged with proven output/ABI, an upstream architecture/launcher seam (e.g. store-counter wait, attention, MoE activation extent), or an owner-approved measured exception that blocks the no-source-edit claim. RCS29 S14 is complete; RUM42 and RUM32 D2/D3 are separate outstanding removal gates; all components must be counted.

- [ ] 12. RUM16/RUM21: maintain the exhaustive active register: 44 serving-core packages on the 2.9.0 pin (historical 2.6.0 register: 43, classified P5 plugin / D3 delete / H35 upstream-native-seam / S0 verified stays). Refresh classifications for the 2.9.0 register; do not infer them from the count. Every row states purpose, exit owner, step and source verification status. Audit all non-serving diagnostic patch sets, opt-in experiments, on-disk uncomposed packages, and unmerged Qwen4 rad0103-rad0105 before promotion. Reconcile against current main, the exact pin and the canonical standard/union composition footprint at every bump. A partial kernel-row migration is not full patch retirement.
- [ ] 13. RUM16/RUM42: reach zero active source-editing at build time across upstream patches AND every component .rw and rewrites.txt. Historical census 23 files / 2,729 lines; verified at main 443ce8ad9 (2.9.0): 11 files / 1,028 physical lines (libr2 3/68, libr3d-bc 8/960), including both rewrites.txt files. Recompute, independently verify exact pristine upstream inclusion/headers where an owned unit replaces a rewrite, and publish actual anchors and changed lines by step, same-pin served parity, performance and rollback. Source-edit-free status is blocked while any unqualified rewrite or patch survives.


## Detailed Solution & Technical Design

Native library end state (2026-12-11): gfx1030 libr2d-bc + libr2d, gfx1100 libr3d-bc + libr3d, gfx1201 libr4d-bc + libr4d, with qualified generic providers; only needed or measured-winning overrides. RUM32 is the delivery plan (D2/D3), RUM26 owns shared helper selection/typed options and native block reuse, RUM42 owns rewrite seams, RUM21 records patch and build exposure, RUM34 handles upstream selector proposals only if necessary, RUM46 owns independent numerical qualification. These are not parallel implementations. Start card-free inventory and native build, then shared helper registry migration, owned missing rows, leased validation, atomic retirement. No revived libr3 or renamed libr2 clone. The old runtime assets and active callers must be absent; no shim/alias; archived evidence is not an active dependency.

RV4895 and docs/evidence/2026-11-30-rel02-patch-reduction/README.md are the implementation-level audit, including native code references, counterexamples, exact KV bytes, patch closure, consumer trace, ordering and validation per slice. RUM19 owns migration of expert execution to shared native kernel providers and removal of helper-specific compute. Other native patch contraction remains scoped to actual upstream hook reduction, not merging package IDs.

RV4912 consolidation register: freeze 2.4.1 fe12b49a610b6b7f57f747a84369441a258fabe3 upstream ABI46/composed47, exact stock/diagnostic/experiment closure/hashes. REL02 CANONICAL-BUILD.md records 891ab4799176f7b47f7391f6dc9405ae (slice d63324372ee4746a3f51c8795350292f); verify current package hashes before retirement. Delivery A prioritizes RUM19 shared native execution and RUM14 selected-weight materialiser, with only the RHP01 route observations and native capacity receipts required for static handoff. Delivery B/C retain broader RHP01, RUM16-S, deferred RHP13 and optional post-RSC30 transfer admission. Retain rad0002 transport/exact-once handoff, rad0012 typed helper config and rad0046 row restoration only until RUM19 proves equivalent native contracts. Unwind E4M3-only helper activation adaptation and retire stale block-FP8 weight paths; port useful compute improvements into shared native providers. Keep rad0010/0043/0044/0045 coverage, protected identity and ordered replay until verified; audit rad0039 selection. Existing KV 0048-54, pipeline 0020/25/26/27/30/36, rank 0016, tuning 0022, trace 0055 and plan 0011 audit remains. Record each native symbol, unsupported delta, actual anchor/LOC deletion, consumers, counterexample, build/ABI/parity gates. Upstream generic seam and isolate BC provider; no second registry, scheduler, allocator or config parser.

RSC29 transferred serving workstream: RUM16 source review, evidence docs/evidence/2026-11-30-rel02-patch-reduction/README.md section E: native Engine::plan already computes real facts, but rad0011 is not just a report; it mutates the expert/KV split via refit_serving_pools, publishes rank receipt and verifies admission before weights. Keep typed measurement and check protocol, minimal hooks; use native values where equivalent, never substitute log parsing or a parallel budget. RSC24 owns current runtime-data changes; preserve them.

RV4910: native Engine::plan/VramFacts and final rank split own physical capacity. Extend existing ledger receipts to per-rank expert pools, helper reservations, retained backing, loan/staging/retiring bytes, Engram and KV headroom. Single-model fleet bypasses broker; no unused grant hook or new budget model.

RV4932: manifest_writer.cpp:170 charges host_pool_mib per rank; host_ledger checks MemAvailable/cgroups/pin cap/memlock, separate residence classes. Use actual native per-BDF plan. Distinct copies charged once each, aliases once, reclaimable file pages separate from pinned/pageable. Old+new committed/reserved/copying/retiring and scratch <= physical limit; final steady state leaves staging headroom. Native Mover owns KV/arena loans; keep rad0011 refit/admission until equivalent. Single-model bypasses Fleet broker. Shared-link copy admission by path/direction: demand, safe recall and correctness progress first, defer optional transfers without tier/epoch lock. RSC30 retains KV lifecycle, not merged state machine.

RUM19 Code Samples & Guidance contains the source-anchored E4M3/INT8 activation contract, F1C/F3 native operand and transport seam, F0/H3 shared fast-kernel recipe, and RCS27/RHP12 evidence matrix. Block-FP8 expert weights are distinct from live E4M3 activation, scale and cache contracts. No blanket FP8 retirement. RUM23 independently audits native KV quantisation; no Delivery A dependency.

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


## Notes

Owner direction 2026-11-30: prioritize engine patch obligations over independently owned kernel duplication. No additional whole-package retirement proved. REL02 baseline remains first; source-only findings do not qualify the branch.

2026-11-30 first bounded slice on REL02 candidate: rad0022 redundant cstdlib include anchor removed (native engine_bringup.cpp already includes it); rad0023 validated diagnostic now selected only by radiance-diag, no dependent patches or libr3 rewrite references, tool and source preserved. rad0031 retained because rad0032 requires its timeline kernel signature. Removed three empty patch sets, exact resolved source order unchanged except intended rad0023 membership. Stock 36 to 35 patches, 8 fewer anchors; all-composed union 42 patches/659 anchors/84 files, 1 fewer anchor overall. Compared entire old/new production tree: only engine_bringup.cpp (one redundant include) and r4d_ar_oneshot_Nrank_exact.hip (byte-identical to native) differ; gate1 clean; 17 focused offline tests passed. Scope is candidate only; production loses one-shot trace capture, use radiance-diag; full syntax/build and runtime quality/performance still required. Preserve owned kernel implementations. Further seam contraction after baseline.

2026-11-30 diagnostic isolation slice: rad0055 removed from stock/routing/VTP44 sources, retained in radiance-diag. Stock 35->34 patches and 29 fewer stock anchors; union gains one CMake capability anchor, now 660. Native inspector advertises actual compiled capability, absent/false refuses trace before measuring/admission; managed engine also refuses. Four diagnostic files byte-identical to previous stock trace; stock retains required MoE/prefill hooks. All 50 catalog packages, five sources and three tier experiments rebase clean, two rewrite gates and 20 offline mechanics/recipe/coupling tests pass; patch-lint passed using project Python (legacy warnings). New C++ preflight and entry refusal tests authored but not compiled during other agent GPU stress. Canonical build and diagnostic runtime evidence still required. No kernel change.

2026-11-30 KV native sizing seam: rad0048 anchors the packed-format table at the following RadArchProbe declaration comment rather than copying the entire native rad_kv_row_elems implementation. Layout0 continues to call native sizing. Complete stock composed source tree is byte-identical to 41505d3f4; native rewrite gate passes. Three focused tests pass (including compiled ABI/row fixture and reapplication after upstream sizing-body modification). Union anchor bytes 84294->84031, inserted bytes 610142->609942; count unchanged. No ABI/layout/capability or kernel change.

2026-11-30 KV runtime contraction: rad0050 declaration and layer-byte hooks no longer match/copy surrounding native declaration/push or native row/dtype arithmetic. Generic owned packed_kv_model_supported/group_supported/block_bytes names from first definition remove nine rename-only edits from rad0053 (five on upstream targets, four on patch-created files). Intermediate B16-only prefix: all 83 files identical after normalizing only the three helper names, replay idempotent; full stock composed tree byte-identical to feb78e833. 15 targeted offline tests, all 50 catalog entries, five sources and three tier experiment rebase checks, patch-lint, native rewrite and footprint passed. Union 660->651 anchors, upstream-target anchors 625->620, patch-created target anchors 35->31; anchor bytes 84031->83559. No change to packed formats, admission, ABI or kernels. Full rad0050 CMake host fixture and runtime qualification remain outstanding; no heavy build/GPU while other agent measures.

the REL02 carry review: bounded bump contraction complete as implementation: 36->34 production patches, 46 stock anchors removed; actual canonical build and 520 syntax checks pass, no rewrite drift. Source-equivalent edits retain exact native and owned paths. Stock trace refusal tested, diagnostic activation evidence remains separate; use RCS27/MEN17 final affected proof. Stop further patch work for baseline. Broader native reuse stays this existing follow-on scope after release; don't close prematurely.

RV4915/RV4916: RSC29 scope and all gates transferred here; static config/admission and rad0011 remain active post-baseline regardless of deferred RHP13. Archive holds prior candidate evidence and linked reviews; full compiled plan flags test/runtime qualification still outstanding. RSC23–27/RCS29 and REL02 gates independent.

MASTER ROADMAP (RV4916): 0 REL02 qualified baseline/identity (no new release gates); 1 RHP01 native observations, RUM14 native materialiser, RUM16-S serving facts in parallel; 2 RHP11/RHP12 close existing helper quality/latency failures; 3 RHP09 cost/derive/replay/shadow, then qualified helper-only; 4 RHP13 re-entry only on measured need, all ranks materialise and reserve; 5 forced then adaptive cross-owner epochs; 6 optional shared transfer admission after RSC30; 7 contract proven redundant code per family. RHP15/media, RSC27 first start, RSC30 KV and RCS29 provider migration independent. RUM16 owns native execution (KV/prefill/TP) and native serving (former RSC29) contraction, but not RHP implementation. Workstream PRs disjoint, one ABI change at a time; baseline and acceptance remain mandatory. Each slice has named owner, code/evidence, measured removal and rollback; update this roadmap rather than create umbrella work item.

RV4921: RUM17 owns model-specific RAD admission and missing expert-format/provider enablement. Stage 1 first admit Qwen3.6-35B IQ8R native; FP8 is historical evidence only; Flash-Next W4NL64 remains primary performance/old-gate model. DeepSeek IQ2_XXS capacity branch independent, not a dependency for RHP01/09/11/12 or REL02. All share MoeQ; verify actual installed slice 0f1438dc763c1b404af4b7a05baeddba, not old canonical candidate. Extend native RadLayout/kernel selection and existing remote provider only for missing capabilities. Track actual code removal under RUM16; no generic architecture-specific mover. RUM17 eligibility gates each new model before remote qualification.

RV4934 readiness roadmap: main 28559ae2a rad0090 experimental off; installed 2041.3.0 slice 0f1438dc remains measured baseline, recheck identities per slice. No repin. RUM17 per-model/role only. RHP01 observations, RUM14 card-free materialiser, RUM16-S native serving and RHP09 offline shadow proceed in disjoint slices. Existing RHP11/12 failure resolution under owner restrictions; RHP13 re-entry requires measured need, RHP09/11/12 and owner approval. MET10/11 llama.cpp GGUF concepts only, no cross-engine code. RCS27 row oracle; RAD46 tail gate separate. No new umbrella, release gate or forced fourth card.

Owner helper-first direction 2026-12-02: Delivery A is the sole MoE enablement critical path. Earlier wording to prioritize broad RUM16-S/RHP01 or provider adoption is superseded as a prerequisite. Keep original S1-3, patch contraction register, RCS29, policy and dynamic migration criteria as separately scheduled later work, not removed. Static serving must not depend on live migration qualification; disable live policy/actuation in first release, preserve existing safety gates for any enabled behavior. No blanket waiver or new umbrella.

GPU-free first (owner 2026-12-02): A0-F0 freeze inputs, F1 RUM19 native host declare/issue proof, F2 RUM14 selected loader, F3 RUM19 static transport/ownership integration, F4 RUM17 actual-model declarations and RCS27 reference/compile coverage, F5 RHP12 offline replay/metric harness and independent review. RUM17 metadata work can overlap F1; F2 consumes stable native handle contract; F3 consumes F1/F2. Each F gate publishes PASS/FAIL/BLOCKED receipts and exact outstanding hardware questions; no GPU lease, allocation or probe in F stages. GPU verification begins only after F5 reviewed. Deliver W4 then IQ8R then independently IQ2, no unrelated refactor. Preserve separate later B/C scopes. See docs/evidence/2026-12-02-helper-cardfree-first/README.md.

REL02 closed on 2026-12-02, follow-on index REL04. Helper-first F0-F5 governs this programme and supersedes older NEXT_EXECUTION_ROADMAP.md ordering for affected Radiance helper/placement items only. Third review RV4938 tightens native build target and offline-vs-device evidence; no new milestone or unrelated refactor. Baseline freeze must distinguish installed current release, older measured candidate and exact W4 checkpoint; if no exact compatible runtime evidence prepare measured comparison for leased phase after F5.

2026-12-02 (owner direction: plans may be reshaped while the objective is met). RUM16 now closes with Delivery A (the helper-first migration through RUM19, RUM14 F2 and RUM17 declarations/qualification). Delivery B moved to RUM20 and Delivery C to RUM21; their wording above is kept as the source and each has its own acceptance. RHP13 stays deferred. Order inside Delivery A is no longer strictly GPU-free-first: one early leased single-card spike (RUM19 step F2s) tests the riskiest claim, a detached process hosting a native expert context on a card, as soon as F1 is accepted and F2 reviewed, because host-only proofs cannot show it.

2026-12-03 Delivery A progress. Done and merged: F0 draft register; F1 slice 1 (rad0091); F2 host level (rad0092); F2s early device spike (device Ctx, native events, y==x, 20 clean cycles; gather tail overrun finding); F3 slice 1 (host contract tests); F4 world-1 declaration receipts for Qwen IQ8R, Flash-Next W4 and DeepSeek IQ2; F5 leased recipe; RUM22 S1 (gfx11 ggml rows enabled and passed on a card). Production now runs the local 27B on a 2x450,560-token config (static YaRN x4, recall verified to 400K with a corrected test) from release 2041.9.1; Gate E passed on 2041.9.0 and 2041.9.1. In progress: F3 slice 2 (route contract). Open before RUM16 can close: F3 remainder (empty and split chunks, worker exit and restart, exact merge, missing-route completeness requirement), F5 independent review, H3 W4 static cutover and H4 IQ8R under leases (production window scheduled by the lead), H5 deletion of the legacy executor, loader and format switch after parity, H6 matched-upgrade and shared-kernel proof. Process rules in force: every slice gets an independent GPT review before it is called done; plans and evidence are updated as slices land.

2026-12-04 owner direction: RSC35 Qwen4 is an additional consumer of Delivery A native execution, selected materialisation and admission, not a replacement baseline or a new condition for closing A. Reuse RUM19/F3 matched-core worker, F4 native declaration and RCS27 row/chain gates; no Qwen4 legacy Runner, new format registry or source-injected executor. Preserve existing H3/H4a/H5/H6 acceptance. RSC35 owns actual checkpoint BF16/I8, page4 GQA8, MTP and throughput/capacity qualification; reuse B/RSC29 native Engine::plan, typed rank receipt and owner for hot expert residency/remaining KV (offline estimates not admission). Broad provider adoption stays B/RCS29 and unrelated C/RUM21 independent. Temporary rad0097 bridge must contract to actual missing importer/attention seam via public plugin overlay only where exact ABI and hook parity permit; remove only after upstream replacement, real same-pin parity and rollback. Optional lower-bit KV under RUM23, not helper gate.

Ongoing cross-model migration rule (owner direction 2026-12-04): for every RSC35 or other model enablement enhancement, classify the delta before implementation as existing native API reuse, independent registered provider, minimal generic core seam, or temporary importer compatibility. Route the work to its existing owning plan (A RUM14/17/19; B RUM20/RCS29; C RUM21; RCS27 shared qualification; optional RUM23 KV); record the upstream successor and retained reason. Never extend the retired executor or duplicate owner. Each completed change feeds its source/ABI/role/row parity, actual removed stock/union anchors and bytes, rollback and outstanding cells back into the owner plan and evidence. RSC35 is a consumer, not a new A closure prerequisite. The merged #2187 scheduling component is a concrete C-pattern to reuse, not a public scheduler ABI. Keep A/B/C ordering and independent acceptance unchanged.

Native W4 request gate (docs/evidence/RUM19-native-helper-w4-gate): scratch Builder/Program/MoeQ/Ctx executor consumes hr_in rotated E4M3 operands and borrows Runner-loaded device weight views; all 66688 cells bit-identical at rows1/8/512. One active expert, D128/F256/top_k1; native declares 2 loaded experts, Runner container4/loaded2, all routes expert0. Native staged execution / full Runner request medians (us, 32 alternating pairs): 160.422/79.412, 237.721/83.435, 298.385/399.435. Decode fails no-slower gate even with native input/output copies excluded. Native grouped W4 row differs from Runner W4H2/fused small lane; native two-expert rows8 crosses generic selector into prefill. No layout/scale failure; no stage-specific causal attribution. Stop before replacement as brief directs: preserve candidate/reproducer in task scratch, retain no unused production executor; production code +0/-0 and every Runner consumer remains live. Worker+mailbox build passed in cached composition; 56/56 scoped host tests passed. Final masked core/lab receipt follows. No engine start/canary, no push. Remains pending.

Final validation for native W4 gate: masked core/lab 1220 passed,19 skipped,435 subtests (185.07s), including the coupling check after removing the unused product candidate. Fresh worker/mailbox build and 56/56 scoped host tests pass. Evidence: docs/evidence/RUM19-native-helper-w4-gate/receipt.json. Native request/Runner output parity is exact in this synthetic cell; decode timing gate fails. No production cutover or engine start.
2026-12-05 A3 bounded native-helper-adapter pass (RV9819): NOT READY; no production adapter/deletion (+0/-0 code). Scratch native Ctx/MoeQ callback binding preserves original native BF16 (202 assertions, 370176 output bytes) and IQ8R (1150 assertions, 185600 bytes) fixture outputs exactly against the historical F1 native core, NOT against Runner. Runner has no BF16 format and no host executor; its formats are W4NL64/block-FP8. Quantised native/legacy activation representations differ, so existing RUM19 cross-representation gates still apply. Two production enqueue sites (worker_lanes.h large/small), replay/compare enqueue, sync/drain/park, CPU compute_host and private layout/loading consumers remain unmigrated. No selector/shim/sidecar/GPU use. Masked core/lab 1220 passed, 19 skipped, 435 subtests; scoped native-graph component host tests 55/55 (factory-bind and GPU targets excluded). Evidence docs/evidence/2026-12-05-native-helper-adapter/ explicitly distinguishes the scratch callback probe from a request-bound adapter and lays out separate-control equality before a single production replacement. RUM16/RUM19 remain pending; full adapter, negative code delta, matched worker/HIP/provider proof and lead flashnext start/canary are still owed.

2026-12-05 pass30 native-helper-formats: NOT READY; production format dispatch was not implemented (code +0/-0), W4NL64/block-FP8 Runner unchanged per lead decision. Qwen4 config and actual RAD agree D2048/F512/E256/top-k8, container41 layers incl MTP; candidate deployment has no helper owner map, so all256 is a boundary declaration, not experts-per-helper geometry. Scratch149-line native IQ8R request adapter (136 lines retained from prior147) borrows scalar-fixture loaded views and stream; host6725 checks and gfx1030/gfx1201 each6726 pass rows1/8/512, zero scalar-gate failures and bit-equal native request outputs across1067008 BF16 cells/backend. Current libr2 built/issued signed-INT8 rows; cached libr4d on gfx1201. Existing F1C projection/gather rounding envelope conditions on native quantized activations; no checkpoint/model-quality or independent silu/Hadamard qualification. Request median32 incl operand/result copies+sync, no mailbox: gfx1030=216.005/426.511/5513.598us; gfx1201=195.950/240.429/2647.383us. Fresh masked worker/mailbox build passes, scoped host56/56, masked core/lab1220 passed19 skipped435 subtests. Both leases released. Actual helper Container rejects IQ8R format0 before loading; rad0002 currently materializes E4M3 and mailbox rejects INT8. Still required: extend existing materialization owner for IQ8R native views, preserve typed INT8 engine/mailbox input, bind dynamic layer/generation views without breaking prequeue/park/drain/completion, then one format dispatch and actual starts. No IQ2/sidecar/selector flag, no production candidate retained. Evidence docs/evidence/RUM19-native-helper-iq8r-formats; findings recorded with RUM19. Local commit only, no push.

Pass34 production IQ8R helper integration: promoted native Ctx/MoeQ executor (139 of prior149 candidate lines retained), uses helper-loaded native code/BF16-scale views via native ResidencyTable and generation bank; common enqueue dispatch preserves W4/FP8 Runner, IQ8R lanes issue after publication. Engine mailbox preserves native rotated signed INT8 pair, no second loader or E4M3 conversion. Both gfx1030/gfx1201 worker harnesses pass D2048/F512/E256/K8, two layers, rows1/8/512; identical cross-device hashes; scalar rel_l2 [0,0,0,0,0,0.00020911818] under existing0.005 join gate, max_abs2 in last case. Native completion and event timing exercised. Host56/56 and masked core/lab1220 passed19 skipped437 subtests. Actual four-GPU experiment-composed startup/canary pending; no serving or model-quality qualification yet. No IQ2 implementation.

Pass34 final READY(partial): production IQ8R integration built and validated. Additional real converted Qwen4 payload test on6900XT loads experts0/1 from actual layers0/40 through existing worker loader; rows1/8/512 all pass scalar join gate, max rel_l2=0.00075475889, max_abs=0.001953125. Full requested four-GPU experiment startup attempted with neutral unmeasured initial heat (not model cold-first data); owner accepts IQ8R and chooses9838 R9700/658 6900XT experts but R9700 lane preparation fails: unrelated installed-release Radiance process holds31.47GiB; lease service shows other session's GPUs0–2 reservation. Owner97, stop0, elapsed4.481659s, no engine running or text canary. All task-started children exited, other actor untouched. Next: uncontested four-GPU lease; repeat measured start and fix/run temperature0 canaries/clean stop; record genuine Qwen4 heat and qualify ownership/residency/MTP/model quality. Preserve pending acceptance; no serving qualification, no push. Evidence docs/evidence/RUM19-native-helper-iq8r-start.
Adapter C contraction gate: real Flash-Next helper dimensions and layer0 ownership measured on gfx1030 and both gfx1100 helpers. Native decode remains slower and strict equality fails; no Runner deletion or production lines changed (+0/-0). Existing native one-row W4==1 kernel has incompatible layout/scales for W4NL64, requiring native implementation work rather than a selector-only change. RUM19 evidence docs/evidence/RUM19-native-helper-real-geometry, findings RV9820. Worker/mailbox masked build and56 host tests pass; core/lab1220 passed19 skipped435 subtests. Local commit, no push; remain pending.

2026-12-05 owner direction and revised H3 order. Flash-Next W4 cutover is gated on migrating the legacy W4NL64 small-row decode kernels (lane_moe_gemv_w4h2 and its fused prologue/epilogue, plus any large-lane pieces for rows up to 32) into the engine's native kernel set as libr3/libr2 component rows or a managed patch, so the engine selector serves them to every caller; one kernel family, no second selector. Measured at real geometry (D2560/F640/top-k10): native request path is 1.8-2.2x slower on gfx1100 and 7.6-11.6x on gfx1030 at decode rows 1-32 and not bit-equal at several rows (RUM19 evidence docs/evidence/RUM19-native-helper-real-geometry). Order: (1) migrate small-row W4NL64 rows, loop until native is bit-equal (or within the stated numerical gate, with reason) and no slower than the Runner at rows 1-32 and 512 on gfx1030, gfx1100 and gfx1201; (2) replace the large-lane/prequeue/harness enqueues and delete Runner glue and its kernel copies (net code down; no flag, dual path or shim); (3) real flashnext start/canary before merge. The helper transport and ownership (mailbox, routing, expert ownership, worker process, completion events) stays; only the private executor is removed. Formats the Runner cannot serve (IQ8R for Qwen4, IQ2_XXS for DeepSeek) run on the native executor selected by the loaded weight format and need no Runner comparison.

2026-12-07 execution protocol (owner: serial, review each slice, keep the plans true, finish every RUM plan, then RUM16). ONE slice in flight across the whole programme. Before a slice: alignment review against the two primary objectives (extension or plugin point instead of a source patch; helpers reuse the engine) and the standing rules (no legacy or shim, no hand-picked constants, no fingerprints, archive patches unchanged); the slice states its proof (card-free identity or harness replay, one short served check only where a served row is reached) and what it deletes. After a slice: the owning plan's steps and evidence are updated in the same PR or the next tiny docs PR, scratch deleted, and the lead re-checks that the next slice still follows from the result (a result that changes the plan changes the plan before the next slice starts). Order: (1) RUM32/RUM21 libr3 retirement via RCS29 (in flight: S06 rows, S07 MoE int8 route, then attention, collectives, hc_read shapes, MXFP4, helper archs.yaml, cutover, atomic removal, Gate E); (2) small closures: RUM33, RUM39 step 6, RUM30 (libr3 self-test failures end with libr3), RUM29, RUM31, RUM37, RUM40, RUM41; (3) helpers on the engine: RUM25, RUM26, RUM38, RUM36, RUM14, RUM17; (4) serving: RUM20, RUM34, RUM35 (patch contraction survey order: rad0073, rad0078, rad0074 first); (5) remaining: RUM22, RUM24, RUM28, RUM15, RUM23, RUM18. RUM16 closes last, when its acceptance criteria are recomputed.

2026-12-07 owner addition: a GPT review at every stage. Each slice gets (a) a GPT review of the brief before implementation when the slice adds owned code or changes a contract, and (b) a GPT review of the finished diff and its evidence before the slice is called done; findings are verified by the lead, fixed or answered in the PR, and recorded in the owning plan. Requests are boxed under 40 minutes, at most two active at once, sessions are reused and never cancelled mid-turn; the slice does not merge-and-move-on until the review result is in.

2026-12-09 patch/rewrite audit: docs/evidence/2026-12-09-rum16-patch-register/README.md inventories all 43 serving-core patches (P5/D3/H35/S0) and other compositions on Radiance 2.6.0 pin 63965a4e; old 19->0 criterion was insufficient. Whole-component rewrite count now 23 files/2,729 physical lines: libr3 12/1,701, libr2 3/68, libr3d-bc 8/960. RCS29 S09-S13 merged, S14 pending; RUM42 -bc residue exit remains open. No patch/rewrite removed and no replacement was proven on this planning-only run. A linked review RV9827 tracks the finding.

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
