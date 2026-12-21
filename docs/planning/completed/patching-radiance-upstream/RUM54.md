---
id: RUM54
order: 0
plan: patching-radiance-upstream
state: superseded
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

Finding (2026-12-19): `tail_lane_service_ns_per_s` and `tail_lane_row_ns` are planner-required measurements, not effect-only ones. Their only source, the lane service probe, has read zeros since the native path stopped feeding it (latent before #3194, which removed the dead private stage timing). A fresh calibration therefore cannot reach planner-ready and ends as an unqualified partial record; stored records still derive and apply. Derive uses the service rate for `savings_ns_per_s`, then `min_residency_ns`, then the revert ttl.

Design:
1. Settled means the planner evidence is complete (`calibration_missing_planner` empty). There is no effect stage, no effect timeout, no absence classification and no relative-service comparison; the planner progress watchdog stays the only bound.
2. The tail service rate is measured from what the native path really times: the sampled large-lane request (`sample_start`/`sample_stop` events, read by `collect_lane_timing` after the lane has synced; no GPU hot-path change, no new HIP query). Each sample covers the requests since the previous sample on that lane, so the lane's busy time is estimated as sampled ns times the requests it covers. The epoch tick reads the cumulative busy ns and wall time; the transaction ack carries their deltas as today (`service_ns`, `service_wall_ns`). The quantity `tail_lane_service_ns_per_s` keeps its meaning (busy ns per wall second of the tail large lane) and now has real data.
3. `tail_lane_row_ns` is not used by derive; it and `service_rows` are removed.
4. `LaneServiceSource`'s relative-service, peer-reference and shared-slot machinery (`SharedTailServiceSource`, `WindowNoiseTracker`, `EffectGate`, the `effect_*` settings and manifest fields, `effect_windows`) are removed. Derive no longer produces `effect_*` values; `effect_revert_ttl_ns` was the policy's ban length and is renamed to what it is (`revert_ttl_ns`) only if the registry needs a field for it, else dropped with the effect verdict.
5. If the lane timing were unavailable the fallback would be the full-busy assumption (1e9 ns/s). It is not needed: the sample is published at the existing tick.
6. Stored records keep applying: a one-off converter strips the removed fields and keeps the measured values, re-keying any identity that included them. No legacy reader, no re-measure, serving never refuses on a record.

Slices: (a) worker side (measurement source, driver, effect removal, tests incl. a fresh calibration reaching planner-ready on recorded inputs, derive golden for the payback time, card reply check); (b) registry, schema, docs, calibration record kinds and the migration converter.

## Code Samples & Guidance



## Files



## Validation

Policy and calibration unit tests pass; stored production calibration records migrate and still apply without re-measuring; a flashnext-4gpu card reply check is identical to main.

## Effort & Risk



## Standards



## Acceptance Criteria

No code path reads a lane service or effect signal. The removed settings and quantities are gone from registry, schema and docs. Stored calibrations are migrated, not invalidated. Serving never refuses on a record.

## Notes

2026-12-19: option 3 (keep the effect gate and feed it native lane timing) was built and card-checked in PR #3228, then closed unmerged. The code is on branch `agent/rum54-signal` (head 70eaaed2a).

What it does: finished large-lane samples feed `LaneServiceSource` (time and routed rows), and the worker sets `RADIANCE_AQL_PROFILE` when live policy is on. Both faults were needed: nothing recorded into the source, and every sample read 0 us without CP profiling. On flashnext-4gpu a fresh calibration completed 14 of 14 quantities and live-policy-off replies matched the base build.

Why it is not merged: with timing restored the gate lets live expert moves happen. Forced moves change later output (KL 0.045 on Flash-Next) and the helper stops at the fifth forced swap. Both happen without this change too, and are recorded in RUM57.

Next: close RUM57 first, then reapply the branch and exercise a kept or reverted gate verdict and reply identity across a move. The description above (fresh calibration cannot reach planner-ready) still holds on main; the removal design in Detailed Solution is the other option and was not built.

2026-12-22 (AEDT): superseded, merged into RUM57.

## Change Log

- 2026-12-19T03:48:09.138893+00:00 (created-by): Created by agent
- 2026-12-19T03:48:18.380629+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T22:39:46.498308+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:31:51.196853+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:31:57.074285+00:00 (state-transition): State: pending → superseded
