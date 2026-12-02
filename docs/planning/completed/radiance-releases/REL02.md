---
id: REL02
order: 0
plan: radiance-releases
state: completed
created-at: '2026-11-30T00:08:47.380009+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Radiance 2.3.0 to 2.4.x release: native reuse, patch reduction and qualification

## Description

Owner-controlled next release; preparation does not move the pin or start REL02 implementation. REL01 stays current until the owner chooses to bump. Freeze newest reviewed 2.4.x tag at that time; on 2026-11-30 remote v2.4.1 resolves to fe12b49a610b6b7f57f747a84369441a258fabe3. Qualified baseline upstream v2.3.0 3b13fd32663ef52252a7f0be255523480aa22ffe; BigCherry composed ABI45 and installed 2031.1.0 per REL01. Objective: preserve supported behaviour while reducing maintained patches, source rewrites and duplicate implementation; inspect native mechanisms already present in 2.3 as well as new 2.4 changes. RSC28 already carried by owner. Carry candidates, not approved: PWR17, VTP63, RHP16 excluding first-run calibration, RSC24 download/tuning help, any unfinished REL01 work. No new model/EXL3/optional experiments required.

## Steps

1. Freeze exact v2.4.1 and reconcile main. REL01 retains RSC24 A and RSC26 steps 2-3; close only on their evidence. #1974 explicitly carries B/C, RSC27, RSC26 step 4 and RSC28. 2. Refresh canonical lane for #1970 serving overrides, reuse unchanged engine source/syntax evidence, rerun affected linked tests, explain, CPU, payload and installer. 3. MEN17 binds actual owner receipts and effective inputs, independent reference and baseline before hardware. 4. Implement carried RSC24 B/C and RSC27 in existing owner; RSC26 step 4/RSC28 retain safety gates. Establish tier-off baseline; no experimental promotion without qualified proof and owner decision. Combine final hardware/installed checks with carried work where equivalent. Publish only qualified exact candidate. 5. RCS29/RSC29 and further RUM16 work follow after baseline.

## Detailed Solution & Technical Design

Preflight (2026-11-30): current-pin triage clean; v2.4.1 112 commits, 459 files, 61 patch targets, 42 exposed packages, four rewrite-anchor files, zero anchor failures, four clean bc-iqr origins. Seven component coupling failures (upstream ABI44→46); local fields require composed ABI47 if retained. Reuse candidate port commit 9a7c89198 (branches node/bump-radiance-240 and node/bump-radiance-240-pinbump) selectively: rad0018/20/25/29/70 reanchors; rad0042/45/48/49/50/51/53 ports and fixture updates d96a054dd. Prior 2.4.0 release record stage patched, no promotion, stale application_state failure note: no prior completed bump. v2.4.0→2.4.1 only CMakeLists, engine.cpp, mem_test.cpp, avx_wan.cpp and docs; preserve native per-rank kvstream reinitialization. Do not merge old branch or overwrite new serving/release work. Rebuild ABI fixtures with native and local row sizing, new fields/fingerprint, reject actual previous ABI45 plugin, verify seven components and all loaded DSOs. Preserve old record as evidence, never copy promotion. See native reuse audit below.

## Code Samples & Guidance



## Files

engines/radiance/recipes.toml, patches/*, components/*/component.toml, bc-iqr/origins.toml, libr3/native/*.rw, configs/*.yaml; upstream abi/, core/{engine,mem,sched,plugin,runtime,server}, libhalo, libr3d, libr4d, tools/pad_tp.py; tools/bigcherry/release/{pin_triage,pin_bump,release_line}.py; existing RCS26/27, MEN24/17 and docs/design/radiance-enhancement-parity.md, docs/evidence/2026-11-27-radiance-230-bump/FAST-GATES.md. Review RV4854.

## Validation

Reuse MEN24/MEN17, RCS26/27, existing pin-bump, unit_harness and fast gates; no new test framework. Exact current and candidate reports; selected recipe rebase for native/production/diag/routing/vtp44 plus all registry and relevant experiments (rad0076/77); patched rewrite and dependency closure including overlay exclusions; ABI size/offset/export/fingerprint; component CTests; native CPU smoke and all YAML explain/roster checks. Candidate-bound matched old/new quality and performance: dense IQ8R TP2/TP3, IQ6R and IQ4R weighted head paths, both Flash-Next container types, 4GPU RDNA2 helper and TP2 mixed, cache geometry, speculative use, concurrency and lifecycle. Combine paths per load; use existing 2.3 evidence only when exact compatible inputs and independent reference. KV tier safety requires byte equality, failure/cleanup, true transfer/counter metrics and benefit; GPU fault reproduction separately approved. No skipped required proof passes. Retire only with equivalent behavior or explicit owner-approved capability change; archive packages and evidence intact.

## Effort & Risk



## Standards



## Acceptance Criteria

Before bump: exact target, current footprint and a disposition for every active package/provider family (retain for baseline is valid; uncertain retirement moves to follow-on), owner-approved REL01 carry list. Initial release: one runnable canonical candidate, retained capabilities and correct ABI, complete required quality/performance and installed Gate E, release-line 2041.x for v2.4.1 with 2031 exception removed/tested. No dependency on completing RCS29, RSC29, RUM16 or residual RCS30. Early retirement only proven safe and cheaper than carrying; archive source/evidence. Follow-on plans have independent acceptance, rollback and before/after footprint; completion of REL02 baseline does not mark them done. Keep pending until authorized; record actual release and separate follow-on state.

## Notes

### Native reuse audit — A. Mixed TP and collectives
Retain rad0016/17/18/19/28/29/64 pending proof. v2.4.1 engine_bringup.cpp:166–215 and fleet.cpp:3241 still select one architecture, registry has no rank masks, native weighted head uses equal rows. libhalo gfx1100 does not replace mixed-arch selection, rendezvous, unequal dense ownership or rank-consistent drafts. Native band winner fixed-point (08589fcb) should survive rad0016's two band anchors; test losing-plugin boundaries and rank-specific winner/tune identity, no copy of band algorithm. Native r4d_ar_twoshot_Nrank_exact.hip weights at eight ranks; r4d_rows.cpp ts_min described for four-rank one-shot. rad0021/24/32/33 still needed for shipped TP3 axes unless matched native replacement proven. rad0023/31 timeline: retain diagnostic behavior but review opt-in production attachment versus diagnostic recipe; no demotion without owner approval. Native RADIANCE_TUNE already validates pins: rad0022 is a carrier, assess replacing with owned launch-time handoff only if native YAML schema, immutable tune identity, per-model semantics, environment conflict and all consumers remain equivalent; otherwise keep narrow shim.

### B. Scheduler and memory
rad0020/25/26/27/30 remain candidates to shrink around native prefill implementation, not automatically replaced by history_end or prefill-interleave. rad0036 is a budget/order/age admission policy, currently used by TP3 long YAML; native prefill-interleave is a different decode hold mechanism. Compare same settings and queue policy, test bounded waiting/latency and 4096 acceptance; retain if no equivalent. Adopt 27c870b5/4283e7b7 history-end snapshot and 678307c8 dead prefix sweep directly; no second checkpoint or sweep. Native 6e014a36 preempted_ms should replace equivalent derived telemetry, not end-to-end TTFT or HIP event traces (rad0055). rad0073: upstream scheduler.cpp:2681 still loops on any negative ensure_from; retain non-FULL status separation. rad0074: native capacity log anchor survives; keep exact rank carve/session report until native structured data provides same semantics. rad0011: upstream Engine::plan exists, no plan-memory CLI found; keep narrow measurement hook, audit duplicate sizing in serving against native kv_host_tokens (streaming only), vram_budget and actual carve; do not substitute estimates for admission. No new allocator.

### C. KV format and tiering
rad0048/49/50/51/52/53/54 and diagnostic rad0042: retain deployed bf16_i8, FP8 and geometries until numerical parity; native i4r/i6r are symmetric rotated K/V, not same bytes/arithmetic as BF16-I8, V4 or K6V4. At H256 native I4R=260B/I6R=388B; local BF16-I8=784B. qwen4exp_fp8 is sole native explicit i4r helper caller; don't infer dense support. Reuse draft port's native row size helpers and three-way owned header merge; audit every new native row + old local row, zero defaults, unsupported/streaming refusals and both architecture builds. Native tierexec configure still resolves without rank, keep rad0076 experimental; native libhalo exposes real u8 gather/scatter but per-rank eligibility is separate. Adopt upstream reborn/doomed and failure-reporting changes, dead sweep, park/restore per-rank map reset. Existing RSC26 fault/counter investigation remains; no assumption of fix. rad0077 is diagnostic only; compare any new session freshness fix from main and do not port obsolete instrumentation into production. RSC28 helper versus engine-rank ownership separately; gfx1030 helper does not imply KV rank.

### D. Providers, quant and vocab
libhalo gfx1100 now offers IQR GEMM/embed/logits, GDN group256, copy rows and more. Use RCS26/27 inventory and same-pin native-versus-owned family controls for real configured M bands, IQ4R/IQ6R/U6/U7/group256, weighted vocab, GDN state and all-reduce. No global replacement: compare libr3d and libhalo by actual row geometry/ISA and winner receipt, retain bc-iqr four clean origins; origin clean does not mean alternative provider equivalent. Use same-ABI reference, separate old-run receipts. rad0061 nonproduction exact scale product not implied by native GDN fold; rad0062 converter and rad0063 head tool outside serving recipe. Upstream tools/pad_tp.py adds MoE FFN and optional attention/GDN padding but explicitly leaves lm_head/embeddings untouched; not a vocabulary weighted head replacement. Prefer upstream padding for its supported geometry, no new converter sweep. Keep existing containers, no MXFP4/block-FP8 revival. rad0046 retained MoE row restore needs actual selected FP8 expert and scale alignment proof; no retirement from filename/type label. rad0008 optional HC tile sweep: native launch still has PF2; audit actual use/axes and promotion evidence, propose archive if no required behavior or native equivalent proven.

### E. Serving, helpers and diagnostics
rad0002/04 remote expert handoff and diagnostics, rad0012 helper settings, rad0070 owner entry are unique until source proves matching remote lifecycle, configuration, and mixed-card semantics; upstream expert-split is rank ownership, not independent helpers. Reuse native placement/swap-behind-stage (9a14832c) for RSC27/RHP16 rather than duplicate mover; preserve first-run record persistence and remote helper placement decisions. Use native model/config parser and defaults for RSC23/24/25, only BigCherry choices in x-bigcherry or machine YAML. rad0010 routing evidence, rad0043 protected expert counts, rad0044/45 route replay: compare native ext_router, stats and tests but do not equate ext_router input with captured/replayed per-token routing or complete protected counts. Keep diagnostic recipe isolation. rad0060 LTX, rad0062/63 and rad0061 are unselected, retain history and applicable registry check; no production promotion. Maintain actual native vs managed start/admin/stop/power boundaries (rad0070); no dev lease requirement in shipped owner. Audit all other registered packages including ones outside changed paths. No proven whole-package retirement at this preliminary stage.

### Execution guardrails
Use candidate 2.4.0 port only as source reference. Re-run target reports in a private vendor checkout: patch-rebase-check is current vendor revision, not an arbitrary target flag. Do not run against primary and label as 2.4.1. Existing 2.4.0 audit failure note and blank evidence/promotion mean not shipped. Rebase target fresh main; new rad0077 plus serving data/power/calibration changes and release_line/pin_bump drift since port base must not be overwritten. Freeze target SHA and baseline before repair. Prioritize eliminating custom behavior by source counterexample before running expensive comparisons; stage A: native reuse/dispositions and current footprint; B: ABI and exact patch composition; C: narrow row/owner gates; D: one full lane and qualified release. Compare footprint by registered and selected package counts, active source attachments, touched files and owned rewrite blocks, not by moving code to another package. Existing domain owners handle qualification; the three linked follow-on items below own distinct reduction work.

### Baseline-first roadmap (RV4863; supersedes earlier ordering where stricter)
Stage 0: RCS30 (bounded screen) and RV4854 triage; preserve REL01 requirements until owner explicitly approves carry, especially RSC23/24/25/26/27 and PWR15. RSC28 already carried. No new GPU workload or pin move in planning. Stage 1: REL02/MEN16/24/RCS26/27 deliver working build early; keep libr3/libr4d/bc-iqr and current helper layout, no wholesale native provider switch. ABI46 upstream/47 composed if local fields retained; validate public/private exports, plugin load order, per-rank code and row selection. Stage 2: MEN17 plus existing quality/lifecycle gates; freeze baseline, use only exact 2.3 evidence, record actual 2.4 performance. No large enhancement blocks release unless a required retained feature fails. Stage 3: [RCS30](../build-radiance-components/RCS30.md) remaining optional extension cleanup; [RCS29](../build-radiance-components/RCS29.md) native RDNA3 migration and IQR binding; [RUM16](../patching-radiance-upstream/RUM16.md) native serving/remote duplication (former RSC29) and patch contraction. These are independent follow-ons, not release prerequisites. RCS29 and RUM16-S can progress independently using qualified baseline; RUM16 consumes provider decisions where overlapping.

### Early reduction decision gate
Prefer source-proven removal or trivial native seam adoption only if fewer edits/compile targets than porting and no new runtime/provider/format change. RCS30 ngram-helper already shelved, but still registered and serving contract_check.cpp consumes its manifest; only archive with consumer and install inventory migration. bc-gfx12 no explicit YAML selection is not proof of inactivity; defer active-path equivalence testing. Preserve native 2.4 dead sweep/history_end/band/park changes in port, avoid parallel local logic. Keep all mixed-card, custom KV, helper and weighted-head contracts; no ABI redesign solely to remove a number. RCS29 native provider migration, RUM16-S serving policy changes and RUM16 large patch reductions after baseline. If early screen discovers difficult consumer or safety risk, stop, retain and record reason. Reuse old qualified release as rollback; after baseline compare each changed family against exact 2.4 build rather than mix bump regressions with optimization regressions.

2026-11-30 tooling ownership reconciliation: MEN24 now owns the former MEN15/16 canonical lane and real CPU smoke gates. The native-first 2.4 stage order, retained extensions, independent MEN17 acceptance and RCS29/30, RSC29, RUM16 later reductions are unchanged. Use the same mandatory phase receipts, not a new pre-bump gate.

2026-11-30: RSC23/25 superseded into RSC24 gates A/C; gate B remains init. REL01 retains all three required rows. No carry, waiver or new bump prerequisite. RSC27 and post-bump RSC29 unchanged; RHP09/RHP16 absorb RCS10 as recorded in #1941.

RUM16 source review review: prioritize actual upstream engine patch seams over duplicate independent kernel implementations. Bump branch faf56052f has first bounded reduction (35 stock patches, 659 union anchors; 17 targeted tests and full composed-source diff passed); syntax/build/runtime not qualified. Latest main 2c00f7c95 includes RSC26 rad0078/79 and #1932 calibration data changes, must reconcile before release. RUM16/RSC29 own detailed follow-on; no broader reduction blocks baseline. Evidence docs/evidence/2026-11-30-rel02-patch-reduction/README.md.

2026-11-30: RCS27 includes former RCS26 offline affected selection; former VTP63 is VTP60 serving stage, same carry status. MEN24/MEN17 exact candidate gate and working-build-first sequence unchanged. Use shared Radiance campaign roadmap and existing exact evidence receipts, no blanket GPU rerun or new prerequisite.

Isolated candidate chatgpt/rel02-240-kickstart (RV4902): main base 6a441e669; prior port cherry-picked, exact fe12b49a pin and marker; five recipe checks and 48/48 catalogue pass prior to fixture amendment; 30/30 targeted host tests with no skips, ABI47 fingerprint bbce6b36fc5ff0d. Native KV size fixtures updated, 2031 exception removed. No release promotion, GPU runs or full build. Retain REL01 gates. Next: composition syntax and canonical build, then CPU/serving smoke and hardware qualification.

RV4902: isolated 2.4.1 candidate fe12b49a; all 48 patch packages apply; 30/30 targeted host tests passed, ABI47 fingerprint bbce6b36fc5ff0d. Release major 2041. No release promotion, full build or GPU runs. Retain REL01 gates.

2026-11-30 continuation, candidate 6e25aadaf: run_phase_drift passed component coupling, native rewrites and owned origins against private fe12b49a checkout. Exact production tree materialized; gate1 passed; all four Radiance adapter audit checks passed, including 36 applied, 16 unselected, none partial; ABI47 and seven source components present. Syntax started while GPU lease free; RSC26 measurement acquired lease and jobs daemon lost tracking/output, so stopped only our verified syntax process; child exited. Syntax result unverified, do not count as PASS. No heavy lane build during measurement. RCS30 ngram-helper also touches CI matrix, runtime-asset fixtures and contract inputs; retain for baseline, defer to separate coordinated cleanup. Next run syntax with durable report, canonical lane and component tests when measurement permits; no shared vendor changes.

2026-11-30 card-free reconciliation of main ff7582651 into candidate 5efd8f6ea: current calibration YAML and qualification consolidation plus RSC26 rad0078/79 imported; experimental only. Three plan conflicts resolved using latest main design plus branch evidence. Review RV4902 preserves previous branch review (ID collided with MEN15 on main). Exact fe12b49a remains pinned. 50/50 catalog rebase clean; 5/5 source and 3/3 experiment compositions clean, structured reports in work/rel02-reconcile-rebase. Full stock composed tree identical to pre-merge candidate; rewrite and footprint gates pass, 34 card-free recipe/coupling/release-line/managed-entry tests pass. Source-only; no build/GPU or runtime safety claim. Full canonical build remains outstanding.

2026-11-30 card-free preflight: docs/evidence/2026-11-30-rel02-patch-reduction/HOST-PREFLIGHT.md. 164/164 tests, no skips; 21 profile static checks, host CMake configure and generated contract fingerprint pass; 12 focused C++ syntax checks pass (both capability variants included). Corrected stale retained-KV fixture hashes against original reviewed 2.4.1 port; no kernel edits. Actual MEN17 declaration preflight refuses both legacy entries; independent references and production-admitted capture remain blockers. Full linked tests, canonical build, GPU and installed gates outstanding.

2026-11-30 reconciled main 27458c1c5 (board watt sampling, platform 2.3.0, sealed power settle backend). RCS30 candidate retirement 20c27fd74 removes ngram-helper from active build/CI/contract with eight archived source files byte-identical to candidate, six remaining components. 169/169 targeted offline tests and compiled contract_check passed; no dedicated GPU qualification for inactive helper. Preserve actual installed inventory and old release rollback in existing Gate E; original historical raw runs/driver unavailable and documented, RCS30 closure conditional. Retain bc-gfx12; RCS29 owns future provider adoption. Earlier note retaining helper superseded by this candidate change.

2026-11-30 card-free follow-up: main 2e9f76bc9 reconciled. Quality preflight now passes actual native YAML/settings/env for every arm; 92/92 acceptance/capture tests pass. Reference inventory: Qwen27B sparse rum06 four digests exactly match prior IQ8R/IQ6R baseline; FlashNext full reference small file hashes match committed provenance, large logp hash deferred to avoid measurement interference. See HOST-PREFLIGHT.md. Required native admission/capture still blocks formal acceptance; no release claim.

2026-11-30 19:49 follow-up: reconciled main 888ca1e33 (nine commits including PWR18 power qualification receipt removal, safe restore retry, R9700 efficient -100mV, native lab arms, releases 2031.3.0/platform 2.4.0 and rad0077 diagnostic corrections). 140/140 targeted offline tests pass, zero skips. Latest rad0077 spare reuse anchor narrowed to unique chain counter reset, preserving native 2.4.1 ride.handle reset and all corrected diagnostic behavior; all 50 catalog packages, 34 stock and 36 tier-karg-shadow composition checks pass. Canonical stock linux-radiance lane request resolves; actual build not yet run. Main contract/serving changes require regenerated contract and linked tests, no reuse of old serving object proof.

Canonical stock lane built successfully from de7ef0c41; docs/evidence/2026-11-30-rel02-patch-reduction/CANONICAL-BUILD.md. Build plan 59d589aefa780c39b807a91aaaaae262, exact source/binary attested. 6 components, ABI47 across 73 DSOs, 94/94 linked component tests, 21/21 matched native explain, CPU smoke clean with no GPU logs, plan flags fixture passed. First failed build recovered on retry without code changes; missing source restored by exact tree ID. FlashNext full reference and corpus hashes match. Formal composition syntax, native engine-only linked tests, MEN17 acceptance integration, hardware and installed Gate E, owner carry remain.

Main ff130fceb reconciled incl #1964 helper YAML. Refreshed canonical plan 28aeaa6e8e845bbf1d1e0c3864be9cc9; same engine SHA, ABI 73/73, component tests 94/94, native CTests 6/6, YAML explain 21/21 and CPU smoke pass. Build-side 108-member payload digest bound to existing bump state; verified on actual candidate. See docs/evidence/2026-11-30-rel02-patch-reduction/CANONICAL-BUILD.md. Native execution receipt/quality/performance and installed gates remain.
2026-11-30 carried from REL01 by owner direction (complete the easy 2.3 work, push the rest): RSC24 gate B (bc-serve init: pick the shipped config the detected cards satisfy, write an editable copy, refuse with the reason; steps in RSC24), RSC24 gate C (configurable bc-serve timers), RSC27 (first-run calibration wired to a normal start), RSC26 step 4 (whether the host KV tier ships on by default, host-tier size derived from host memory). Also carried: RSC28 (RDNA2 RAM offload), and at the 2.4 pin bump delete release_line.ACCEPTED_OVERRUN_MAJORS (2031) with a test that fails while a listed major is not above the pin.

RV4903: #1974 supersedes unapproved-carry wording; retained 2.3 tier tests and carried requirements not waived. 520 syntax passes, 108-member archive and rollback passed for e8da9db38; #1970 requires serving refresh not re-port. Reconciled main 4bc41ec5a. See FINAL-PREMERGE-REVIEW.md in existing evidence directory.

RSC24 direct plan mutation was blocked by the remote command policy during this review; its earlier REL01-only wording is superseded by #1974 and the controlling REL01/REL02 steps. RSC24 individual acceptance criteria are retained. New rad0081 experiment docs/GUIDE anchor fails; RSC26 records the narrow reconciliation. No stock impact. RV4903 findings recorded in owner plans and FINAL-PREMERGE-REVIEW.md; implementation outstanding is not a review pass.

Main f68091143 reconciled (release metadata and prior Gate E evidence only). rad0081 GUIDE hunk ported to 2.4.1 configuration table; 52/52 catalogue, 34/34 stock, 39/39 tier-offload rebase pass. No code change to the experiment. Native quality captures now require clean durable owner completion, all child exits, matching output/row count and sidecar, save receipt digest. 94/94 focused regression tests. Full native admission and effective runtime input binding remain open. 2.3 GPU lease held by RSC26 owner; no heavy build or device run.

2026-12-01: the pin is v2.4.1 (fe12b49a, composed ABI47) and bc-radiance-2041.0.0 is released, installed natively and verified (2031.8.0 kept as previous); installed smoke: init listing and explain from the bundle's configs. Old-against-new regression against 2031.7.0 in docs/evidence/2026-11-30-rel02-2.4.1-regression: 27B KLD identical, 27B speed and 600 s long-context stress without regression, Flash-Next decode and TTFT equal or better, document prefill -0.55% accepted at merge and followed under VTP64. Bump tooling fixed on the way (pin-bump pins the commit; pin-release accepts the version's tag); lessons in the bump-radiance skill, tool gaps in REL03. Still open: Gate E of 2041.0.0, RSC26 step 4 (tier on by default, automatic sizing), RSC24 gate B real-GPU init-to-start check and gate C, RSC27, RSC28.

2026-12-02 roadmap reconciliation: RSC29 is superseded into RUM16-S; RHP16 into RHP09, with former carry candidate scope unchanged and not approved by this edit. No new release prerequisite, no change to remaining Gate E/RSC24/26/27/28.

2026-12-02 closed by owner decision. Initial release delivered: bc-radiance 2041.x for upstream 2.4.1 (2041.2.2 and 2041.3.0 installed natively, Gate E passed on both, docs/evidence/2026-11-24-gate-e-runs). Quality and performance against the 2.3 line: docs/evidence/2026-11-30-rel02-2.4.1-regression (27B KL identical to every digit, 97.852% top-1; decode-1stream -0.3%, decode-6stream -1.5% inside the old spread, prefill-doc-44k -0.1%, cold-27k-ttft -0.2%; run-record SHA-256s in summary.json). Footprint and dispositions: docs/evidence/2026-11-30-rel02-patch-reduction. Caveat: those performance runs used the efficient profile as it then was (R9700 -100 mV), which was later found to make served replies deviate silently; the shipped R9700 setting is now -75 mV (docs/evidence/2026-12-02-rsc30-reply-stability, PWR19), and speed was not re-measured at -75 mV (the same workloads would show any cost; PWR19 step 2). Follow-on plans stay separate with their own acceptance: RCS29, RSC29, RUM16, residual RCS30, RSC27, RSC28, RCS24.

## Change Log

- 2026-11-30T00:08:47.380009+00:00 (created-by): Created by agent
- 2026-11-30T00:08:59.974021+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria

## Reviews

- RV4854
- 2026-11-30T04:07:17.383483+00:00 (updated-by): Updated: section:title, work='L', section:description
- 2026-11-30T04:07:24.857301+00:00 (updated-by): Updated: section:steps
- 2026-11-30T04:07:32.482285+00:00 (updated-by): Updated: section:detailed_solution
- 2026-11-30T04:07:40.208227+00:00 (updated-by): Updated: section:validation
- 2026-11-30T04:07:47.780028+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:07:55.026500+00:00 (updated-by): Updated: section:files
- 2026-11-30T04:08:56.770214+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:09:04.383806+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:09:12.065661+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:09:19.852798+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:09:28.683105+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:09:36.295879+00:00 (updated-by): Updated: section:notes
- RV4863
- 2026-11-30T04:24:59.854688+00:00 (updated-by): Updated: section:steps
- 2026-11-30T04:25:07.418204+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:25:15.309744+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:25:23.029345+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:26:15.172689+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:43:31.442218+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:27:08.319156+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:41:26.959290+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:43:27.772391+00:00 (updated-by): Updated: section:notes
- 2026-11-30T06:05:18.521902+00:00 (updated-by): Updated: section:notes
- RV4902
- 2026-11-30T06:13:54.049184+00:00 (updated-by): Updated: section:notes, section:acceptance_criteria
- 2026-11-30T06:15:49.459661+00:00 (updated-by): Updated: section:notes
- 2026-11-30T07:11:30.956327+00:00 (updated-by): Updated: section:notes
- 2026-11-30T07:23:32.907588+00:00 (updated-by): Updated: section:notes
- 2026-11-30T07:32:33.277570+00:00 (updated-by): Updated: section:notes
- 2026-11-30T08:53:31.682133+00:00 (updated-by): Updated: section:notes
- 2026-11-30T09:32:54.657213+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:08:55.523477+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:21:48.626228+00:00 (updated-by): Updated: section:notes
- RV4903
- 2026-11-30T10:38:55.763983+00:00 (updated-by): Updated: priority='P1', section:steps, section:notes
- 2026-11-30T10:43:32.951852+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:57:01.097234+00:00 (updated-by): Updated: section:notes
- 2026-11-30T16:10:44.620716+00:00 (state-transition): State: pending → in_progress
- 2026-11-30T16:10:49.667115+00:00 (updated-by): Updated: section:notes
- 2026-12-02T01:09:44.760103+00:00 (updated-by): Updated: section:notes
- 2026-12-02T01:10:41.771860+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:24:46.021601+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:30:55.936640+00:00 (state-transition): State: in_progress → completed
