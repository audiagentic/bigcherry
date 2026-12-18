---
id: PWR19
order: 0
plan: run-power-efficiency
state: superseded
created-at: '2026-12-02T02:28:57.629023+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# R9700 undervolt: bounded search for a safe setting and a detector that works

## Description

The shipped efficient setting on the R9700 (-100 mV, -300 MHz, 210 W) made served temperature-0 replies deviate silently; since 2026-12-02 it ships at -75 mV by owner decision on limited evidence (6 clean full-driver starts). This item carries the work to turn that into a qualified setting and a usable detector. Evidence: docs/evidence/2026-12-02-rsc30-reply-stability. PWR12 keeps the platform screening tool; PWR16 owns R9700 acceptance.

## Steps

1. Candidates between -75 and -100 mV (-85, -90) and the ten-start rule at -75 mV, with the serving-level repeat driver (pass A, 36 requests, about 4.5 min a start) and known-bad controls interleaved in the same series, counted only if at least 2 of 4 controls deviate; the slim 9-request screen is not validated (caught the known-bad setting in 1 of 5 starts). 2. Worth: R9700 board watts, decode ms per step and prefill tok/s per setting (stock, -75, -100, -85, -90, XTX-only), the pwr-phases workload, ABBA, so the saving of each voltage is known. 3. Find the failing operation: run the rad0090 step probe (lab build, level 1, merged experimental; two stock runs must repeat, then stock against known-bad) to name the first differing step and rank; level 2 (device-side per-operation hashes after chosen ops, per-rank ring) only if level 1 names a step. 4. Replay that kernel and shape in the unit harness stress modes (merged: determinism, steady hammer, burst, load gate on measured power); the tools passed the known-bad setting so far and are only useful once a replay detects it. 5. A model-free `with-profile PROFILE -- CHILD` operation in the existing power transaction owner (PWR15/PWR16 pathway) so tools do not need an idle engine with gpu-headroom-mib beside them. 6. Thermal and day-to-day sensitivity: known-bad deviated in 5 of 5 starts one day and 1 of 2 later; record card temperature and ambient with each run. 7. File the lease visibility defect (a gpu0,gpu1 lease still lets the engine enumerate card 2 because bc-serve strips ROCR_VISIBLE_DEVICES).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Per-start comparison of served replies against a stock run at equal cached counts, controls in the same series, run records with decode and prefill separate and power sampled read-only.

## Effort & Risk



## Standards



## Acceptance Criteria

A voltage for the R9700 with at least ten clean starts in a series whose known-bad controls deviated, the watts and speed it costs or saves, and either a named failing operation or a recorded statement that the probe did not find one; the shipped setting matches the qualified one.

## Notes

2026-12-18: superseded by PWR16; inherited gates retained.

## Change Log

- 2026-12-02T02:28:57.629023+00:00 (created-by): Created by agent
- 2026-12-02T02:29:38.529231+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-18T08:49:00.586959+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:49:05.851082+00:00 (state-transition): State: pending → superseded
