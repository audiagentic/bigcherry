---
id: REL04
order: 0
plan: radiance-releases
state: superseded
created-at: '2026-12-02T06:30:34.375997+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P2
---

# Radiance 2.4.x follow-ons carried out of REL02

## Description

Single index for what REL02 deliberately left for later, so REL02 can close. REL02 delivered the 2.4.1 release line (bc-radiance 2041.x, Gate E passed, quality and speed against the 2.3 line recorded in docs/evidence/2026-11-30-rel02-2.4.1-regression, footprint review in docs/evidence/2026-11-30-rel02-patch-reduction). Each follow-on keeps its own plan and acceptance; this item only tracks that none is forgotten.

## Steps

Delivery A RUM16/RUM19/RUM14/RUM17: GPU-free stages and authorised F2s exception, static W4 and IQ8R parity, shared winning rows and retirement; RCS27 kernel qualification and RHP12 static gates. RUM22 IQ2 native helper/fit after RUM19. Delivery B RUM20 (RCS29 provider adoption, serving S1-S3 supersedes RSC29, dynamic placement); C RUM21 remaining patch contraction; residual RCS30 optional cleanup. Other carry RSC24 gates B/C, RSC27 first-run live calibration, RSC28 RDNA2 RAM offload, REL03 tooling, PWR19 step 2 safe-power measurement, RSC30/31 tier-patch review at pin bump. Index only, no new release gate.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Each item has its own plan, acceptance and evidence; this index is current when every line points at an open or completed plan.

## Effort & Risk



## Standards



## Acceptance Criteria

Every follow-on above is completed, superseded or explicitly dropped, with the link recorded here.

## Notes

Current delivery ownership after #2074: RUM16 closes with Delivery A (RUM19 W4/IQ8R); RUM22 owns IQ2 helper/fit after RUM19; RUM20 owns B including RUM16-S/RSC29 serving transfer, RUM21 owns C. Preserve independent follow-ons and acceptance. No new release prerequisite; #2071 current efficient R9700 voltage offset removed, prior -75/-100 figures historical.

2026-12-18 portfolio review: Index only; RUM19, RUM22, RUM20, RUM21, RSC29 retain their acceptance.

## Change Log

- 2026-12-02T06:30:34.375997+00:00 (created-by): Created by agent
- 2026-12-02T06:30:50.955085+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-02T06:49:16.111720+00:00 (updated-by): Updated: section:steps
- 2026-12-02T21:24:59.339812+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:26:38.222141+00:00 (updated-by): Updated: section:steps
- 2026-12-18T08:44:51.855476+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:44:57.266167+00:00 (state-transition): State: pending → superseded
