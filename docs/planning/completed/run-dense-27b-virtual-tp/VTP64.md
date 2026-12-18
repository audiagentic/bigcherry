---
id: VTP64
order: 0
plan: run-dense-27b-virtual-tp
state: superseded
created-at: '2026-11-30T12:23:29.216308+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# TP3 27B on 2.4.1: per-rank critical path, cards lined up (measured split, no waiting rank), all metrics

## Description

Owner 2026-11-30: tune TP3 to raise every metric; find delays across the cards and line the cards up so one does not hold the others back. Config qwen27b-tp3-long-q8 (two XTX + R9700, 2.4.1, efficient: XTX 2500 MHz/-125 mV, R9700 -300 MHz/-100 mV/210 W). Baseline today (run records, 2.4.1): decode 1 stream 121.8 tok/s (engine 151.5), 6 streams 287.9 aggregate (prompt phase included), prefill 44K 2,286 tok/s, cold 27K TTFT 11.2 s. The split is hand-written in the config: tp-ownership "kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12" (a literal; the no-hand-picked-constants rule wants it derived). Known from 2026-11-14-tp3-long-context and later: short-context steps are the all-reduce chain; at depth XTX attention was critical (RAD52 since landed); decode at 6-8 streams hits a gfx1100 int8 GEMM row cliff at M 17-32 (VTP37 3a, open); the R9700 waited about 69 us of a 370 us decode cycle at the old split (VTP32, superseded); the R9700's first GEMM after each all-reduce costs about 0.65 ms extra in pipelined prefill (unexplained). The efficient power profile changes each card's speed, so any old balance is stale.

## Steps

1. Measure (GPU, about 1 h, short leases): a diagnostic 2.4.1 build with the step-phase trace; per rank and per op kind, time computing and time waiting at each all-reduce, for decode at 1/6/8 streams and prefill at 2K, 44K and 100K, at efficient. Output: which rank is critical in each phase, how long the others wait, and the launch gaps.
2. Derive the split instead of writing it: per-op-kind cost per rank from step 1 gives the ownership (kv, ffn, lk, lv) that equalises finish times; make bc-serve derive tp-ownership from a stored per-card calibration (measured once per card set and power profile, reused, re-measured only when cards or profile change), replacing the literal; A/B against the current split.
3. The XTX decode row cliff (VTP37 3a): kbench M 10-32 at the per-rank shapes; a gfx1100 int8 row variant for 17-32 rows if the cliff remains on 2.4.1 (proved with the unit harness).
4. The all-reduce chain at short context and the R9700's post-all-reduce GEMM penalty: trace, then the cheapest fix (overlap or launch ordering) proved with the harness.
5. Re-run the four canonical workloads (engine decode reported beside the aggregate) and the hang stress; keep only changes that improve without regressing any metric.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Run records for the four workloads before and after each kept change, same session A/B; per-rank wait time shown falling in the trace; KLD unchanged against the 27b-native-kld thresholds.

## Effort & Risk



## Standards



## Acceptance Criteria

The tp-ownership split is derived from measurement, not written in the config; no rank waits more than the measured noise at the all-reduce in the measured phases, or the remaining wait is explained; every kept change is an improvement on at least one metric with no regression on the others.

## Notes

2026-12-18: superseded by VTP36; inherited applicable gates retained.

## Change Log

- 2026-11-30T12:23:29.216308+00:00 (created-by): Created by agent
- 2026-11-30T12:23:50.199624+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-18T08:55:13.881307+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:55:19.109213+00:00 (state-transition): State: pending → superseded
