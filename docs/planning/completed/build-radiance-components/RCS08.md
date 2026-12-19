---
id: RCS08
order: 8
plan: build-radiance-components
state: deprecated
created-at: '2026-10-18T12:57:58.871719+00:00'
breadth: ''
skill: intermediate
created-by: agent
priority: P2
work: M
---

# Component ownership, setting evidence and explicit promotion

## Description

One owner for component declaration lint, setting A/B execution, evidence validation and promotion (absorbs MEN20). Reuse core/components.py, patch-lint, experiment setting_activation, ab-benchmark and native owner receipts; do not invent a registry, launcher or evidence store. Existing promotion_problems covers part of lint but not the managed evidence command or full ownership/size check. MEN14 owns common lifecycle/provenance and wrapper retirement; MEN17 independent release acceptance.

## Steps

1. Audit existing component file and setting ownership, native YAML/coupling declarations and promotion verifier; add only missing checks and explicit size exceptions. 2. Reuse existing setting activation, A/B and native owner lifecycle in a thin component-evidence command, declared per-setting inputs and exact identity; stage run.json and print an explicit promotion edit. 3. Apply optional promotion only on explicit request and validated evidence; fail closed. 4. Wire lint into existing pin-bump/CI and exercise negative fixtures and one real setting A/B. 5. With MEN14 prove equivalent wrapper retirement; preserve prior historical evidence.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Existing patch-lint and promotion verifier fixtures plus unowned/duplicate/undeclared setting, missing or invalid evidence, oversize and actual tree. Positive/negative single-setting arms, exact identity, activation, failed helper/cell and quality, teardown and explicit promotion denial. One real MEN11-class setting run via maintained native owner and exact staged receipt. Existing CI and bump gates; no extra runner.

## Effort & Risk



## Standards



## Acceptance Criteria

Original RCS08: every component file and executed setting owned by exactly one component declaration, missing/ambiguous owner and undeclared read fail; warn >800 lines, fail >1200 with explicit reviewed transitional allowlist, not mechanical splits. Reuse patch-lint and existing promotion verifier; current production-on missing-evidence warning is not acceptance for newly promoted settings. Validate promoted evidence and hook existing bump/CI; fixture unowned file, duplicate/undeclared setting, missing validated evidence, oversize and real tree. No silent demotion of historical defaults or needless split.

Transferred MEN20: managed component-evidence command uses declared A/B configuration, exact native effective setting difference (only intended setting varies), lane/build/model/pin/runtime hashes and actual activation; reject empty/missing arms, missing/incorrect activation, failed cells/helper/quality, stale or ambiguous identity. Reuse existing ab-benchmark and sidecar/idle/lifecycle; stage complete run.json under docs/evidence and print metadata change, optional explicit --promote only after verified result, failures leave status unchanged. Offline positive/negative fixtures incl teardown and denial; real ROWS or equivalent single-setting run with MEN11-class eight-cell contract and graceful stop. Historical men11-fire-10171108 8/8 clean remains historical. No duplicate benchmark, launcher or registry. helper-evidence.sh absent; prove replacement equivalence to historical contract, not recreate script.

## Notes

Can start before the moves. Also covers the earlier idea of tying production/validated status to evidence.



BACKLOG TRIAGE 2026-11-04 absorbed items (superseded into this one; their notes keep the full history): MEN20: RCS08 (component status/evidence CLI) exists and is open; no duplicate command.



CORRECTION 2026-11-04: the earlier note that MEN20 were absorbed into this item is withdrawn. An independent revalidation found each either still has open scope of its own (reopened) or was delivered outright. This item's scope is unchanged.

2026-11-30 RV4879: MEN20 superseded here after actual transfer of missing runner/staging/promotion gates, not an implementation closure. Existing core/components.py:249 and cli/patch.py:378 verifier partial; old reopening rationale remains correct historically. Use native YAML effective setting identity and MEN14 shared actual owner provenance instead of stale manifest. Model shape guard RCS12 independent. No new runtime change.

Original scope before 2026-11-30 tooling consolidation (historical, not execution instructions):


Keep the split from regressing. A component lint (run with patch-lint) checks: every file under a component is owned by exactly one component.toml; every setting read by code appears in exactly one component.toml; status production or validated requires an evidence run.json that passes the same checks as patch evidence (arms differ in that setting alone, executed activation record, no failed cell); a source-file size budget (warn above 800 lines, fail above 1,200, with a recorded allowlist while RCS02-RCS03 are open).

### Original Steps

1. Add the lint beside patch-lint, reusing the activation/evidence verification code.
2. Wire it into the pin-bump gate and CI.
3. Tests with fixture components for each failure.

2026-12-19 deprecated by owner decision, not completed: no file-size gate and no evidence-gated promotion command are wanted. The existing promotion_problems check stays; promotion is PR plus Gate E.

## Change Log

- 2026-10-18T12:57:58.871719+00:00 (created-by): Created by agent
- 2026-11-04T03:48:03.724548+00:00 (updated-by): Updated: section:notes
- 2026-11-04T04:45:56.048626+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4879
- 2026-11-30T04:37:02.587803+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-11-30T04:37:10.125901+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:37:17.761147+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:37:25.817326+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:41:53.714388+00:00 (updated-by): Updated: section:validation
- 2026-11-30T04:42:18.221092+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:38:55.081703+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:40:46.021036+00:00 (state-transition): State: pending → deprecated
