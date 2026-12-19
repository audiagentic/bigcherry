---
id: RUM54
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T03:48:09.138893+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P2
---

# Policy calibration without the lane service and effect stage

## Description

The native helper path no longer feeds the lane service signal, so the placement policy's effect gate, relative-service path and the tail_lane_service_ns_per_s / tail_lane_row_ns calibration quantities run on an always-empty signal. Calibration settles only after the effect-window noise ladder (worker_policy_driver.h, worker_policy_effect.h), and SharedTailServiceSource needs a fresh publisher, so removing the producer alone changes decisions. Found by RUM26 C3; named exception there.

## Steps

1. Define how calibration decides it is settled without the effect stage (quiet windows on measured placement signals only), as a short design note.
2. Remove LaneServiceSource, SharedTailServiceSource, the effect gate and their settings; rewrite the policy tests to the remaining behaviour.
3. Remove the registry fields (effect_gate, effect_window_samples, effect_revert_ttl_ns, effect_min_quiet_windows, effect_noise_multiplier_milli, effect_windows), the two derived quantities and the calibration record kind. Migrate stored calibration records with a one-off converter that keeps measured values and re-keys identity: no legacy reader, no re-measure.
4. Regenerate schema and docs.
5. Prove with unit tests, derive goldens and one card reply check.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Policy and calibration unit tests pass; stored production calibration records migrate and still apply without re-measuring; a flashnext-4gpu card reply check is identical to main.

## Effort & Risk



## Standards



## Acceptance Criteria

No code path reads a lane service or effect signal. The removed settings and quantities are gone from registry, schema and docs. Stored calibrations are migrated, not invalidated. Serving never refuses on a record.

## Notes



## Change Log

- 2026-12-19T03:48:09.138893+00:00 (created-by): Created by agent
- 2026-12-19T03:48:18.380629+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
