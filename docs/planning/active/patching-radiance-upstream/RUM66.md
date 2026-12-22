---
id: RUM66
order: 0
plan: patching-radiance-upstream
state: in_progress
created-at: '2026-12-21T21:43:01.510738+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Qualify the 2.12.0 bundle against installed 2.11.0 and investigate regressions

## Description

Execute phase 4 of the [2.12 plan](RUM64-coverage.md) on RUM65 artifacts. Use RUM61 as the regression checklist and preserve the pre-bump quality contract.

## Steps

1. Confirm runtime identity and measured admission on every deployed profile. Compare candidate and installed artifacts on matched plans under the whole GPU lease.
2. Run the quality, capacity, load and stability matrix. Separate changes in acceptance, step time and cache size. Reproduce unexplained losses interleaved and profile the dispatched path.
3. Feed fixes back through RUM65 and rerun affected cells. Keep experimental Nano results separate from deployment eligibility. Close each proposed retirement with the named evidence.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/configs/, tools/lab/radiance/, docs/reference/engines/radiance/baselines/, docs/evidence/

## Validation

Follow phase 4 including negative cases, repeated launches, fixed references, old-arm spread and independent kernel checks. Report every missing, refused or failed arm.

## Effort & Risk



## Standards



## Acceptance Criteria

Traceable paired evidence for each deployed topology and each removed behavior, with no unapproved regression, unexplained correctness change, fault or admission failure. A blocked experiment stays unqualified.

## Notes

Phase 4 evidence audit after #3438. RUM67 covers release and installed Gate E. See docs/evidence/RUM64/README.md for the port and docs/evidence/RUM66/README.md for Glimmer. The following cells still lack complete matched evidence in this record. A missing record does not imply a failed run.

- Full deployed YAML inventory with fresh and reused plan admission, named restart, negative cases and per-rank memory and KV deltas for every topology. Qwen4 and 27B needed a first remeasurement.
- Complete accept results per retirement. Helper A/B used retired flags and helper KLD lacked an independent reference. Keep these unqualified. Attach the exact own-row and Hadamard checks to each relevant retirement.
- 27B long and capacity variants with three paired six-stream runs, 44K prefill, 27K cold first token, warm hits and ten minutes at maximum context. The quiet 1K/8K/34K single-user comparison does not substitute for these.
- Flash-Next three starts per release in both orders, tail/combine and cache variants, forced moves and stop behavior. The calibrated six-stream p95 gap still needs matched repeats. No live moves occurred in the calibrated runs.
- Qwen4 and Glimmer full variant coverage including R9700, tools and verification behavior under matched 1/8 load with repeat spread. Separate admission groups using #3437.
- Keep experimental Nano TP1, NCK08 paired placements, sparse scoring, mixed-cache and NCK10 helper checks separate. Attach independent evidence before claiming those cells.

## Change Log

- 2026-12-21T21:43:01.510738+00:00 (created-by): Created by codex
- 2026-12-22T04:17:19.413024+00:00 (state-transition): State: pending → in_progress
- 2026-12-22T14:16:09.133151+00:00 (updated-by): Updated: section:notes
