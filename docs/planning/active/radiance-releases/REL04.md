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

1. Native-first reductions after the baseline: RCS29 (native RDNA3 provider migration and IQR binding), RSC29 (serving and helper policy duplication through native Radiance), RUM16 (large patch reductions), residual RCS30 (optional extension cleanup). 2. Carried requirements: RSC24 gates B and C (fresh-machine native YAML, external data, automatic init), RSC27 (first-run live-placement calibration), RSC28 (RAM offload with RDNA2). 3. Tooling gaps from the 2.4 bump: REL03 (CI refuses a pin without its release record, pin-release and release-please sequencing, pinned-source Radiance patch tests in CI). 4. Measurement left open by the release: the 2.4.1 speed workloads were run with the earlier R9700 voltage; repeat at the shipped setting as part of PWR19 step 2. 5. Review which tier patches (rad0076-0082 promoted for the RAM cache, rad0083-0086 and rad0090 experimental) move or retire at the next pin bump: RSC30 and RSC31.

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
