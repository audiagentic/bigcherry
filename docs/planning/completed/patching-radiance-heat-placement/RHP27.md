---
id: RHP27
order: 0
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-12-10T13:35:19.468791+00:00'
breadth: ''
skill: ''
created-by: bigcherry-2
priority: P2
work: M
---

# Derive a measured heat on first start (handoff.heat: derive) for whole-helper layouts

## Description

A whole-helper layout needs an owner map planned from a heat histogram, and `handoff.heat` is a required, site-supplied path with no default. The 2026-12-08 Qwen4 screen depended on a temporary heat file that was lost; the seed changes decode steps (209 vs 193) and so the rate (165 vs 191 tok/s at one prompt; see docs/evidence/2026-12-11-qwen4-seed-gap). A layout should instead derive its heat itself: `x-bigcherry.handoff.heat: derive`, measured on the first start and reused after.

## Steps

1. Contract: `handoff.heat` accepts the literal `derive` (a typed mode, not a path); a path still means a fixed seed.
2. Calibration set: no hand-picked prompts. The set comes from the model container itself (its recorded activation profile is prefill-heavy, so it only gives the starting map) and from a fixed, versioned prompt generator in the bigcherry tooling that is not part of any version key (the stream_bench word-list prompt family, decode-weighted, seeds fixed in the tool).
3. Measurement: a short measuring start with the engine's `expert-stats` (decode counts apart from prefill) over the calibration set writes the histogram.
4. Reuse key: model identity (container digest) + expert split + helper placement; no engine/release/version fingerprint (owner rule: calibrations are reused across restarts and releases). Stored under the work root next to the other calibrations; a changed key measures again.
5. First start: serves from the container's activation-profile map immediately and measures during the first idle window, so there is no long stall; the next start loads the derived heat. (Alternative if that cannot be made safe: one explicit `bc-serve calibrate` step.)
6. Lab command now (RHP27a): `bigcherry` measures a heat for an arm on a card (~2 min) into the work root under that key, and arms / `workload measure` read it, so no baseline depends on a tmp file.

## Detailed Solution & Technical Design

Builds when a Qwen4 whole-helper layout ships; today only experimental arms exist. Risks: the measured heat depends on the prompt family (outputs differ per owner map, acceptance moves 48% to 54%), so the key must include the calibration-set id even though it is not a version fingerprint; the engine's `RADIANCE_TUNE`-style once-per-process reads mean the map is fixed for the process.

## Code Samples & Guidance



## Files

engines/radiance/components/serving/contract/serving.toml, xbigcherry.cpp, engine_admission.cpp, tools/bigcherry (lab heat command), docs/design/serving-manifest-v2.

## Validation

Card-free: contract/admission tests for `derive`, key stability across a rebuild, key change on split change. Card: ABBA of a derived heat vs a stored measured heat on the 459/512 stream (steps within 1, ms/step equal).

## Effort & Risk



## Standards



## Acceptance Criteria

A layout declaring `heat: derive` starts, measures once, and restarts without re-measuring; no heat file path is written by hand; the rate matches a hand-measured heat within noise.

## Notes

2026-12-15 parked: the seed gap (165 against 191 tok/s) was measured on a Qwen4 whole-helper layout, which is slower than no helper. The heat form is now declared (#2935) and measured seeds carry form counts (measure_heat.py), so a derive step has a clean input when a whole-helper layout matters.

2026-12-18: superseded by RSC27; inherited gates retained.

## Change Log

- 2026-12-10T13:35:19.468791+00:00 (created-by): Created by bigcherry-2
- 2026-12-15T12:49:13.822593+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:48:20.085698+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:48:25.353291+00:00 (state-transition): State: pending → superseded
