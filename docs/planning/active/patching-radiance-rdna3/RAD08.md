---
id: RAD08
order: 0
plan: patching-radiance-rdna3
state: pending
created-at: '2026-10-14T22:16:29.378987+00:00'
breadth: ''
skill: basic
created-by: agent
priority: P1
work: M
---

# Radiance numerical quality: native evidence, role-aware metrics and reference sensitivity

## Description

Single owner for shared Radiance numerical quality methodology, including RAD39. Native KLD JSON ingestion and aggregate metric reporting already exist; complete the missing strict validation, row/role joins and sensitivity analysis. Reuse existing capture and native scoring, not a second scorer or results store. Applicable to actual dense and MoE paths, including KV, wire and placement; individual feature owners retain their own thresholds and acceptance. Diagnostic comparisons cannot replace independent release acceptance.

## Steps

1. Audit current native KLD JSON/rows and reference manifest against the exact pin; reuse engine_quality.py and quality_capture.py. Validate finite values, positive PPL, valid counts/top1, metric ordering and matching identity; missing or malformed required evidence is nonpass.
2. Join reference doc row0/score_from and tokenizer-aligned role spans to native rows (KL, candidate/reference NLL, top1). Aggregate all, per source and text+assistant over actual selected rows; no averaging percentiles, guessing roles from source names or prompt export.
3. On a frozen independent reference and corpus, repeat identical control; measure >=6 predeclared known-valid arithmetic-only perturbations, never a proposed lossy or unqualified path. Report existing fixed gate separately from control sensitivity; estimate paired uncertainty by document/block, report sample support and held-out checks.
4. Re-score attributable archived RAD23 arms and representative current helper/dense evidence only as needed; poison negative must fail.
5. Publish via RAD07 and existing capture/records; MEN17 owns release, MEN05 cross-engine, MRC08/MEN29 existing storage work.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free existing parser/campaign fixtures plus native-row, role-mask and invalid identity/value mutation tests; independently reproduce native aggregate from raw rows within declared precision and report positions/doc counts. Distinguish identical-run repeatability from valid arithmetic sensitivity and sampling uncertainty. Use existing VTP44 11-doc analysis as precedent, not as a new helper pass. Real attributable helper replay or minimum current capture; fixed verdict plus sensitivity and poisoned negative. No new broad sweep or storage framework.

## Effort & Risk



## Standards



## Acceptance Criteria

Native overall JSON, source and row counts reconcile; malformed/nonfinite, missing/duplicate rows, mismatched reference/tokenizer/corpus or invalid labels refuse required qualification. Explicitly labelled role subset metrics and counts from actual scored rows; missing labels => noncomparable. Fixture tests for quantiles, NLL-derived PPL, top1, score_from alignment, bad identities and negative controls. Named helper-layout replay/capture and BF16/F32/F16 valid controls, >=6 predeclared arithmetic perturbations, identical repeat, document/block paired CIs, held-out robustness and poisoned helper failure. Record historical RAD23 re-score where inputs suffice or explain missing data. Keep existing fixed six limits and RHP22 FAIL; proposed absolute bounds are diagnostic until separate owner approval, no post-hoc outlier exclusion or candidate-defined tolerance. Publish exact run/reference identity, metrics and verdict under RAD07; independent MEN17 reference and release gates unchanged.

2026-11-30 Transferred VTP62 correctness: two six-stream draft-off outputs differed from both controls after prefetch movement in VTP51 rejected arms. Preserve summary and rad0075-patch.py.txt under docs/evidence/2026-11-29-vtp51-derived-prefetch-limit. Mandatory explain root cause or demonstrate same difference without change using exact matched repeats, identities and per-position/first divergence; no numerical tolerance waiver or performance no-go as closure. VTP37 owns parameter derivation only after this safety disposition.

2026-11-30 Transferred RAD07 publication: provide source-bound overall and text+assistant helper-layout metrics with exact reference and noncomparability where unavailable; update affected model docs with each accepted numerical disposition. MEN17 owns initial doc reconciliation and ongoing pin/link/version release gate.

Position 117 not helper-specific (2026-11-10 RAD49 sensitivity/shadow/mask tests). Retain six hard quality gates, current-pin tail proof, per-expert error evidence and no speed regression; no automatic waiver or RDNA2 engine enablement.

## Notes

2026-10-17: radiance --kld-out JSON already holds mean/median/p90/p95/p99/p99.9/p99.99/max, top-1 and PPL overall ('all') and per corpus source ('by_source'); the summary log line carries the same. Parser + gate extended in feat/rad08-kld-metrics (4919eb61). Remaining: (1) read the JSON instead of the log line; (2) a chat-format KLD corpus whose sources tag turn roles, so 'by_source' yields the text+assistant column of the owner's reference table; (3) record the helper layout's full set on the Flash-Next model page (RAD07).



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "SUPERSEDED by #249; keep RAD39 for interpretation" was NOT applied; this item stays open. Why: PR #249 delivered mean, median, p99, p99.9 and top-1 reporting, but RAD08.md:44 still lists JSON input, chat-role-tagged text+assistant split and re-recorded helper metrics as missing. docs/archive/radiance/LAB_HISTORY.md:58-60 independently says the text+assistant column still needs per-token output. Complete role-split KLD and helper-layout reanalysis before retiring RAD08.

CONSOLIDATION 2026-11-22: MEN11's 'KLD through the harness' remaining outcome belongs here, consuming existing Radiance/native KLD producers and role-tagged evidence. RAD07 publishes the results. KLD acceptance remains unproven until the named replay.

2026-11-30 RV4794: RAD39 superseded here. Native 2.3 core/kld.cpp exports .rows in reference order and reference doc row0/score_from; by_source groups documents, not token roles. quality_capture.py already parses native JSON; token_kld is test-only and finite/domain validation incomplete. Reuse existing code and 11-document VTP44 evidence; no new KLD producer. Existing helper gate limits remain 0.02 mean, 0.01 median, 0.2 p99, 0.5 p99.9, 1 point top1, 0.05 PPL-ratio increase. RHP22 deterministic +0.234 p99 FAIL and RAD46 tail gate retained. MEN29 branch owns typed storage; do not edit it. No new hardware evidence or threshold approval.

2026-11-30 RV4861: absorbs VTP45 steps1/6: 11-doc short-07 pos2604 layer19 first routing divergence then 999 rows, three of four independent runs equal; replay exactly matched, deterministic placement is not arithmetic. Use native route/row evidence, compare N repeated under quiet and CPU load, layer18/19 residual and op bisection only if reproduction; fix or document precise limit, no unearned repeatability. Separate natural prose/code from identifier-heavy corpus and 32K, independent R9700-engine reference on exact model identity. Use archived VTP44 evidence and current native methodology, no duplicate capture.

2026-12-18: absorb RAD46; applicable historical steps/validation apply, no pass claimed.

2026-12-19 plan pass: MEN05 cross-engine quality is paused with llama.cpp work and is not a gate (docs/planning/LLAMACPP_PAUSE.md); this item is the Radiance quality owner. Assessment suggests narrowing to strict KLD JSON validation plus a same-config-repeat noise-floor rule and deferring the sensitivity study; owner decision pending.

## Change Log

- 2026-10-14T22:16:29.378987+00:00 (created-by): Created by agent
- 2026-10-17T00:33:31.379569+00:00 (updated-by): Updated: section:notes

## Ledger-events

- chg_20261017_012848_radiance-quality-checks-report_4522
- 2026-10-17T01:28:52.271660+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T04:23:42.444583+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4470
- 2026-11-22T09:19:34.133445+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- RV4794
- 2026-11-30T01:00:55.517765+00:00 (updated-by): Updated: section:title, section:description
- 2026-11-30T01:01:03.161760+00:00 (updated-by): Updated: section:steps
- 2026-11-30T01:01:10.558501+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T01:01:18.320250+00:00 (updated-by): Updated: section:validation
- 2026-11-30T01:01:57.796876+00:00 (updated-by): Updated: section:notes
- 2026-11-30T01:05:59.516192+00:00 (updated-by): Updated: section:steps, priority='P1', work='M'
- 2026-11-30T03:49:47.076246+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:14:03.539877+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:14:27.412234+00:00 (updated-by): Updated: section:acceptance_criteria
- RV9836
- 2026-12-18T08:50:01.582784+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-19T00:50:44.246332+00:00 (updated-by): Updated: section:notes
