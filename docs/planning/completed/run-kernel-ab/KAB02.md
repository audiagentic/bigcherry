---
id: KAB02
order: 0
plan: run-kernel-ab
state: completed
created-at: '2026-12-03T09:22:39.910037+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
---

# H13 card-free W4 decode pilot preparation

## Description

Prepare one real-geometry single-card W4 gate-up pilot, document existing executable boundaries and masked dry run. No GPU use, commit or push.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

- docs/evidence/KAB02/README.md
- docs/evidence/KAB02/pilot-cell.json
- docs/evidence/KAB02/budget-incomplete.json
- docs/evidence/KAB02/budget-FAKE.json
- docs/evidence/KAB02/dryrun-summary.json

## Validation

ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99: main kbench_ab/evidence/legacy tests 91 passed,24 subtests; external sibling H04/H11 tests103 passed,75 subtests; real-geometry legacy describe/validate; CPU oracle selftest/fake pass and explicit fixture/512-expert refusals plus coefficient failure; synthetic v3 decode/refusal; fake probe/run, 29AA/6ABBA, evidence verify/compact; cross-row and v2 executor refusal; H10 real incomplete budget and fake arithmetic. No GPU/native build/commit/push.

## Effort & Risk



## Standards



## Acceptance Criteria

Preparation delivered and saved incrementally: real metadata geometry M1 K2560 N0=N1=1280 E512 TK10, one gfx1100; exact available/missing artifacts; truthful native shell fragment and missing legacy/oracle/fixture/analyzer paths; H10 incomplete forecast and stop gates; host evidence and restricted decision scope. Readiness is NO; real pilot remains outstanding.

## Notes

RV4952 author audit incorporated; not an independent GPT/F5 review. Report docs/evidence/KAB02/README.md and requested scratch report.md are identical. Main lacks H04/H11; sibling sources tested read-only. Existing v2 resolver/statistics is not device executor; missing libhalo build and legacy launch prevent a real comparison. Do not interpret fake improvement or sealed bundle as qualification. No new tools/lab pilot driver justified: missing C++ and analyzer seams require their owner slices.

## Change Log

- 2026-12-03T09:22:39.910037+00:00 (created-by): Created by agent
- 2026-12-03T09:22:50.642198+00:00 (state-transition): State: pending → in_progress

## Reviews

- RV4952
- 2026-12-03T09:33:18.571959+00:00 (updated-by): Updated: section:files, section:validation, section:acceptance_criteria, section:notes
- 2026-12-03T09:33:37.249773+00:00 (state-transition): State: in_progress → completed
