---
id: REL02
order: 0
plan: radiance-releases
state: pending
created-at: '2026-11-30T00:08:47.380009+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P2
---

# Radiance 2.3.0 to 2.4.x release: native reuse, patch reduction and qualification

## Description

Owner-controlled next release; preparation does not move the pin or start REL02 implementation. REL01 stays current until the owner chooses to bump. Freeze newest reviewed 2.4.x tag at that time; on 2026-11-30 remote v2.4.1 resolves to fe12b49a610b6b7f57f747a84369441a258fabe3. Qualified baseline upstream v2.3.0 3b13fd32663ef52252a7f0be255523480aa22ffe; BigCherry composed ABI45 and installed 2031.1.0 per REL01. Objective: preserve supported behaviour while reducing maintained patches, source rewrites and duplicate implementation; inspect native mechanisms already present in 2.3 as well as new 2.4 changes. RSC28 already carried by owner. Carry candidates, not approved: PWR17, VTP63, RHP16 excluding first-run calibration, RSC24 download/tuning help, any unfinished REL01 work. No new model/EXL3/optional experiments required.

## Steps

1. Before authorization: freeze candidate identity, self-triage, review existing 2.4.0 draft port and current main drift; inventory all registered packages including untouched/diagnostic, recipe membership, dependency/consumers, native alternatives and actual selected rows. Classify native-equivalent, shrink to missing seam, retain, defer unqualified, or owner decision. Record evidence and unresolved tests. 2. Owner authorizes bump; resolve REL01 lines and record disposition, then close REL01. 3. In isolated bump worktree, reuse verified parts of draft port, adapt to exact target, archive only proven replacements; reconcile ABI/layout, patch and component provenance. 4. Run all recipe rebase/composition checks and affected compile/fixture gates, then one canonical lane. 5. Validate every shipped YAML/model path offline, run candidate-bound minimal affected GPU cohorts with independent baselines and installed Gate E. 6. Correct release line, publish deliberately and record actual evidence; do not equate source applicability with release acceptance.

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

Pre-bump decision: exact target and native reuse disposition for every live/diagnostic package and owned provider family, with counterexamples or tests for each retirement/shrink, known blockers and approved REL01 carry list. Release: all affected native and local behavior preserved or explicitly retired, complete recipe/ABI/model/row coverage and one qualified canonical build with independent quality and performance plus Gate E. Record before/after package count, edit/anchor footprint, native rewrites, provider families and build time; no numeric patch-removal quota. Remove 2031 exception in release_line.ACCEPTED_OVERRUN_MAJORS for 2040.x and test stale exceptions; use existing release-as mechanism. REL02 remains pending until owner authorizes implementation; completion only after actual release proof.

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
Use candidate 2.4.0 port only as source reference. Re-run target reports in a private vendor checkout: patch-rebase-check is current vendor revision, not an arbitrary target flag. Do not run against primary and label as 2.4.1. Existing 2.4.0 audit failure note and blank evidence/promotion mean not shipped. Rebase target fresh main; new rad0077 plus serving data/power/calibration changes and release_line/pin_bump drift since port base must not be overwritten. Freeze target SHA and baseline before repair. Prioritize eliminating custom behavior by source counterexample before running expensive comparisons; stage A: native reuse/dispositions and current footprint; B: ABI and exact patch composition; C: narrow row/owner gates; D: one full lane and qualified release. Compare footprint by registered and selected package counts, active source attachments, touched files and owned rewrite blocks, not by moving code to another package. No new planning items; existing domain owners handle changes.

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
