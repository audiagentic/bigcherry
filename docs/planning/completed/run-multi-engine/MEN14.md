---
id: MEN14
order: 0
plan: run-multi-engine
state: deprecated
created-at: '2026-10-14T22:28:08.305053+00:00'
breadth: ''
skill: intermediate
created-by: agent
priority: P0
work: L
---

# Finish the shared engine workflow: scope isolation, evidence parity and launcher retirement

## Description

Consolidates MEN03/04/06/08, generic CLI portions of MEN10 and Radiance replay/profiling from MEN21. Native adapters, declarations, pillars, scoped pin commands, campaign and promotion already exist. Finish only remaining gaps. MEN24 owns bump including CPU smoke and canonical lane, MEN17 release and documentation, RCS08 setting evidence, MEN05 cross-engine quality and RAD08 numerical methodology. No second runner, registry or store.

## Steps

1. Inventory generic CLI, lane, jobs, audit, patch-status and path callers; explicit engine/lane/platform or genuine engine-only scope. Verify independent markers and identity. 2. Audit recipe ownership and separate engine-specific CI jobs; prove independent changes, shared platform tests stay shared. 3. Reuse maintained adapters and A/B for native dual-engine queue/depth and reference/Flash-Next migrated run; patch 1350 attributable replay and explicit legacy vLLM decision. 4. Finish native provenance and managed MoE capture/replay/report/scorer/profiling; consume RCS08 setting evidence, reconcile TOOL_DISPOSITION and retire only equivalent wrappers. 5. Reuse exact MEN24/MEN17 release receipts and exercise only missing contract.

## Detailed Solution & Technical Design

Inventory of tools/lab/radiance (2026-10-19). Rule: a lab script stays only if no bigcherry command can do its job; everything that produces evidence goes through bigcherry commands.

Already managed (keep as inputs): the *-ab.json and *-kld.json files are ab-benchmark --server-config inputs; they stay as versioned configuration next to the component that owns the setting they switch.

Replaced by an existing command, retire the script: build.sh and fetch-gcc14.sh -> `bigcherry --engine radiance build --lane radiance:stock:linux-radiance` (toolchain from the platform recipe); run-radiance.sh -> `bigcherry engine-bench --engine radiance`; helper-fp16-e2e.sh, helper-fp16-kld.sh -> `build --lane` + `ab-benchmark --server-config` with the matching JSON.

No command yet (gaps, tracked): helper-evidence.sh (loop of single-setting A/Bs that stages run.json under docs/evidence/) -> MEN20 component-setting evidence command; helper-capture.sh, helper-sweep.sh, small_capture.py, heat-placement/trace_report.py, heat-placement/balance_score.py -> MEN21 moe-harness commands; fn-profile.sh, fn-profile-compare.py (rocprofv3 traces; fn-profile.sh now attaches to a native session, fn-helper.sh is deleted) -> check `profile-campaign` for radiance, else MEN21; gpu-mailbox/mailbox_probe.cpp, wire-quality/, heat-placement/heat_mock.mjs -> offline design aids, move under the component that owns the idea or retire with its plan item.

No scratch scripts outside tools/lab: untracked .capture.sh and .gemvl.sh (RAD06 one-off launchers) removed; dev-side launchers (helper-evidence-b.sh etc.) are copies of the tracked scripts and are not kept.

## Code Samples & Guidance



## Files



## Validation

Use existing engine-scope, adapter/campaign, patch promotion and CI fixtures, negative mismatched lane/engine/receipt cases, paired engine-only changes, unchanged production composition for path-only moves. Reuse real native receipts where exact, one minimal dual-engine fire-test for missing evidence. Missing required proof remains nonpass; legacy reference retirement requires explicit disposition. Original acceptance retained in archived source items.

## Effort & Risk



## Standards



## Acceptance Criteria

MEN03: fake native process and failure/teardown tests; same queue/depth across native engines; real reference and Flash-Next A/B through maintained adapters, identical normalized record schema (TTFT, prompt/decode, draft/acceptance, health/logs/VRAM where applicable). Explicit legacy vLLM reference decision; if retained and supported, fake container and real settings A/B same schema. No unmatched quant as engine parity.

MEN04/MEN10: source/lane or explicit scope selects engine; mismatch refused; generic records carry engine and exact build/pin; independent transition markers. Unchanged build plan IDs/tree identity for unchanged inputs or explicit migration proof. Audit jobs payload, overlay sync, admission, check/doctor, patch-status filtering and clean errors; declare engine-specific validation campaigns; guard new generic engine literals and implicit llama fallback.

MEN08: independent patch IDs/catalog/requires/conflicts, recipe/overlay/vendor/release roots, queue/build isolation; no cross-engine CI cost for engine-only changes except justified shared platform checks. Prove two independent patch changes, unchanged llama production tree hash for mechanical moves, affected offline suite.

MEN06: common ABBA order/arm identity, activation positive/negative, greedy/acceptance and no-regression, same schema consumed by patch-promote; attributable patch 1350 equivalence fixture or explicit missing proof; retained container A/B as above. MEN20/21 retain their unique gates.

MEN14: every surviving launcher has keep/retire and equivalent proof, no unverified deletion; named actual patch-to-release commands and pin/patch/build/evidence/promotion/release receipt via MEN24/MEN17; old MEN11 ROWS eight clean cells preserved as history, not KLD or new pass. RAD08/07 own quality/docs. No new framework.

Transferred MEN21: one managed Radiance capture/replay/report/balance workflow. Preserve requested moe-capture actual A/B request recording, moe-replay one model load with env/declared setting variants and bitwise comparison plus optional rocprofv3, moe-trace-report critical-path and moe-balance-score offline scorer. Reuse worker --replay-sweep/capture format2, move existing small_capture/trace_report/balance_score library logic without duplicate runners. Exact lane/runtime binary and capture identity, idle/owner lifecycle, run JSON in existing workspace. Actual stored capture sweep bit-identical to old script, offline positive/negative report/scorer tests, docs and TOOL_DISPOSITION. Retire helper-capture/sweep and fn-profile wrappers only after equivalent functionality; preserve diagnostic captures/code. profile-campaign currently hardcodes llama-server/LLAMACPP_SERVE; use existing adapter or native attach, keep llama.cpp path unchanged. RAD43 owns kernel optimisation, RCS08 setting evidence.

Transferred MEN20/21 shared native provenance: bench/workloads.py:158 still resolves flashnext/pids/engine and --manifest; replace only Radiance lookup with existing actual owner status/control endpoint and run-dir receipt, bind PID/start time/endpoint/current generation, candidate binary/source/model, resolved settings and power. Explicit historical evidence reader stays read-only; no newest-record fallback, no second registry or legacy launch shim. Unknown provenance cannot qualify; stale PID, two owners, wrong port, stop during measurement and one intended YAML arm change (including port/power) tests. Preserve exact same build and common evidence schema. RCS08 consumes this for setting A/B and MEN17 exact release gate; keep named caller and wrapper migration obligations.

Transferred MEN18: existing bigcherry remote run/status/wait/list, no second executor or native supervisor; run tools/tests/cli/test_remote_run.py offline fake-host preflight/teardown/stalled/failed cases. In first already-authorized real Radiance helper-ab campaign, launch named task using remote run with exact ref, clean configured campaign tree/shared work root, owner/lease and idle checks; await via remote wait, persist ID/ref/config/host/log/terminal status and stall diagnostics. Link real receipt and offline result; no extra GPU launch just to prove remote wrapper. If remote path not authorized or receipt absent, gate remains outstanding.

## Notes

Owner, 2026-10-15: consolidate and clean up, be process focused, follow the automated llama.cpp build/patch/test/validate/promote workflow. Performance work (RAD06 pipelining, 27B GEMM/AR) resumes on top of this.



BACKLOG TRIAGE 2026-11-04 (MERGE into RSC02; revalidated against main 6eb31a708, verdict CONFIRM): Remaining cutover (one workflow, lab launcher retired) is RSC02/RSC04 (bc-serve as the only start-up path); both exist and are open. Evidence: Remaining cutover (one workflow, lab launcher retired) is RSC02/RSC04 (bc-serve as the only start-up path); both exist and are open. Still referenced by: MEN25, MEN20. Original content kept below for history.



REOPENED 2026-11-04: an independent revalidation (against main 6eb31a708) rejected the closure recorded above, which had been based on a lighter check. It stays open. Why: MEN14.md:18-35 requires a complete build-to-release workflow, a disposition for every lab script and a final patch-to-release exercise; it explicitly identifies MEN20/MEN21 evidence and replay commands as gaps. RSC02.md:18-29 is bc-serve startup and RSC04.md:18-26 retires legacy serving configuration, not component evidence, MoE capture/replay and release workflow.

CONSOLIDATION 2026-11-22: MEN11 lab-script disposition and full workflow gate assigned here. This is not a new helper bench, quality producer or component evidence runner. The legacy fn-r9700-engine.sh/fn-bench-once.py/fn-helper-gate.sh names are absent from the current `tools/lab/radiance/` tree; explicitly verify historical replacements instead of unconditionally deleting.

2026-11-25 cross-programme bump review: docs/design/radiance-bump-integration.md is the shared implementation-order and compatibility specification; MEN24 owns sequence and timing, domain implementation remains here. No duplicate checker, bump driver, manifest launch or legacy fallback. Existing one maintained patch-to-release workflow and actual script dispositions remain here, not a new upstream programme. RSC11 removes executable manifest callers, MEN15/16/17 and RCS19/23/MEN24 provide bump sequence/qualification. Final real end-to-end run must use same maintained commands and candidate-bound evidence; preserve unique MEN20/21 evidence/capture gates, no duplicate benchmark/launcher.

2026-11-30 RV4809 controlling scope: supersedes MEN03/04/06/08 generic platform work and MEN10 CLI residual. Prior detailed inventory below and dated notes remain historical; use current native commands. Preserve every original acceptance criterion via the checklist and linked archived items; no hardware pass asserted. MEN24 and MEN17 independently own bump and release, MEN20/21 retain unique setting evidence and replay gates.

2026-11-30: RSC15 broader resolver migration remains deferred. MEN14 owns removal or verified retirement of the three hardcoded model path exceptions in helper-long-rows.sh, helper-sweep.sh and rad32-perf.sh; use native model/layout identity or prove wrapper replacement. Keep category D guard until removed, never downgrade or waive. RCS12 checks the ownership.

2026-11-30 RV4880 controlling scope: absorbs MEN21 complete managed capture/replay/report/scorer and native profiling workflow. RCS08 absorbs MEN20 evidence runner and lint. Earlier references to MEN20/21 are history/transfer, not separate active work. Keep existing MEN14 source/engine isolation, wrapper inventory including three model path guard debts, dual-engine parity and final actual workflow acceptance. No new command claimed delivered; shared llama.cpp unchanged.

Original scope before 2026-11-30 tooling consolidation (historical, not execution instructions):


Consolidates MEN03/04/06/08 and generic CLI portions of MEN10. Native adapters, declarations, pillars, scoped pin commands, campaign and promotion already exist. Finish only remaining gaps. MEN24 owns bump/ABI, MEN17 release including MEN26, MEN20 setting evidence, MEN21 replay, MEN05 cross-engine quality, RAD08/07 numerical methodology and publication. No second runner, registry or store.

### Original Steps

1. Inventory generic CLI, lane, jobs, audit, patch-status and path callers; declare explicit engine/lane/platform or genuine engine-only scope. Remove ambiguous fallback and generic legacy llama-root use. Verify independent markers and build/result identity.
2. Audit recipe ownership and separate engine-specific CI jobs; prove two independent changes avoid shared edits and unrelated checks. Common platform tests remain shared.
3. Reuse maintained adapters and A/B for native dual-engine queue/depth and reference/Flash-Next migrated run with same record schema. Replay patch 1350 verdict from attributable evidence. Explicitly decide legacy vLLM reference; if retained, demonstrate same schema settings A/B and container lifecycle fixtures.
4. Inventory surviving lab scripts with TOOL_DISPOSITION; prove replacements, retain justified diagnostics. Consume MEN20/21 commands.
5. Reuse exact MEN24/MEN17 patch-to-release receipts; exercise only missing contract.

2026-11-30: implement shared Radiance qualification execution view in NEXT_EXECUTION_ROADMAP.md through existing run planning and receipts; before GPU work enumerate missing/invalidated cells, compatible prior receipts and independent repeats, launch/time budget and stop conditions. Report planned/actual GPU launches and avoided duplicates; reuse one run across owners only on matching identity and metric; do not introduce another orchestrator.

2026-12-22 (AEDT): closed as llama.cpp work (docs/planning/LLAMACPP_PAUSE.md). The shared llama.cpp and Radiance workflow it finishes has no llama.cpp arm now; its 2026-11-04 triage had already merged the launcher cutover into RSC02. Its model-path guard exception moved to RCS12. Not met, not waived.

## Change Log

- 2026-10-14T22:28:08.305053+00:00 (created-by): Created by agent
- 2026-10-18T13:04:03.390613+00:00 (updated-by): Updated: section:detailed_solution
- 2026-11-04T03:47:04.194775+00:00 (updated-by): Updated: section:notes
- 2026-11-04T03:47:08.148435+00:00 (state-transition): State: pending → superseded
- 2026-11-04T04:44:59.886778+00:00 (updated-by): Updated: section:notes
- 2026-11-04T04:45:04.814682+00:00 (state-transition): State: superseded → pending

## Reviews

- RV4468
- 2026-11-22T09:17:50.657888+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-11-22T09:18:12.343518+00:00 (updated-by): Updated (no visible changes)
- RV4620
- 2026-11-25T02:12:03.269058+00:00 (updated-by): Updated: section:notes
- RV4809
- 2026-11-30T01:34:59.132350+00:00 (updated-by): Updated: section:title, section:description
- 2026-11-30T01:35:06.629414+00:00 (updated-by): Updated: section:steps
- 2026-11-30T01:35:14.264982+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T01:35:21.578685+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T01:35:31.360301+00:00 (updated-by): Updated: section:validation
- 2026-11-30T01:35:38.483233+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:08:01.886422+00:00 (updated-by): Updated: section:notes
- RV4880
- 2026-11-30T04:37:33.700980+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:37:41.792128+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:37:49.641483+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:41:37.679074+00:00 (updated-by): Updated: section:description
- 2026-11-30T04:41:46.068601+00:00 (updated-by): Updated: section:steps
- 2026-11-30T04:42:26.051070+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:57:26.638652+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T06:05:26.446719+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:40:59.338168+00:00 (state-transition): State: pending → deferred
- 2026-12-21T23:33:35.225893+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:33:40.872910+00:00 (state-transition): State: deferred → deprecated
