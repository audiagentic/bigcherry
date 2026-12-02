---
id: REL04
order: 0
plan: radiance-releases
state: pending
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

1. Delivery A first under RUM16: RUM19 shared native helper execution, RUM14 selected materialisation, RUM17 model admission; GPU-free F0-F5 then eligible leased static W4/IQ8R/IQ2. Required RCS27 (build-radiance-components kernel qualification) and RHP12 static gates. 2. Later: RCS29 native RDNA3 provider adoption and IQR binding, RUM16-S serving/helper duplication (supersedes RSC29), broader RUM16 patch reductions, residual RCS30 optional extension cleanup. 3. Carried requirements: RSC24 gates B/C fresh-machine native YAML/external data/init, RSC27 (run-serving-configuration first-run calibration), RSC28 RAM offload with RDNA2; not helper static prerequisites. 4. REL03 tooling gaps. 5. PWR19 step 2 repeat 2.4.1 workloads at shipped safe power. 6. Review tier patches rad0076-0082 and experimental rad0083-0086/rad0090 at next pin via RSC30/RSC31. REL04 is index only, no new implementation or release gate.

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



## Change Log

- 2026-12-02T06:30:34.375997+00:00 (created-by): Created by agent
- 2026-12-02T06:30:50.955085+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-02T06:49:16.111720+00:00 (updated-by): Updated: section:steps
