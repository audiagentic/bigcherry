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

# Feed the placement policy's effect gate from native lane timing

## Description

The native helper path stopped feeding the lane service signal, and its timing samples read 0 us, so the effect gate never left effect_not_calibrated and a fresh calibration could not reach planner-ready. Found by RUM26 C3. The owner chose to repair the signal and keep the gate (2026-12-19), over removing it.

## Steps

1. Feed LaneServiceSource from each sampled large-lane request: its event time and the rows its routes named.
2. Turn AQL queue profiling on in the helper when live policy is enabled, so events carry timestamps.
3. Prove with a unit test of the wiring and card runs.

## Detailed Solution & Technical Design

- `collect_lane_sample` (worker_policy_effect.h) records a finished large-lane sample. Small lanes prequeue, so their row counts may belong to a later request; they stay out.
- Events on Radiance's AQL queues are stamped only under CP profiling. Radiance reads `RADIANCE_AQL_PROFILE` once, and the launcher strips `RADIANCE_` variables, so the worker sets it itself after reading the live-policy setting. Without live policy nothing changes.
- The sample span ends before chunk publication, so it holds no wait on peers: on the card the combining head (1650.9 us average) and the other XTX helper (1657.2 us) match.
- Values are comparable in kind with the stored flashnext-4gpu record, not equal: fresh tail_lane_row_ns 5897 against 3900, tail_lane_service_ns_per_s 122777791 against 388929646 (the latter follows the load offered). Stored records still apply unchanged.

## Code Samples & Guidance



## Files



## Validation

Component tests pass. On flashnext-4gpu: a fresh calibration completes with 14 of 14 quantities; with the stored record the gate takes timings and judges a window; with live policy off, replies are identical to the base build.

## Effort & Risk

With live policy on, expert moves that the gate used to refuse now happen. Kept/reverted verdicts and reply identity across a move were not exercised.

## Standards



## Acceptance Criteria

The gate and calibration receive non-zero lane timing on a live helper. Stored calibrations apply without re-measuring.

## Notes



## Change Log

- 2026-12-19T03:48:09.138893+00:00 (created-by): Created by agent
- 2026-12-19T03:48:18.380629+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
