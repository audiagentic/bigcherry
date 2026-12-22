---
id: RUM68
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-22T14:14:12.245353+00:00'
breadth: ''
skill: advanced
created-by: codex-rum64-212
priority: P1
work: M
---

# Bound mixed prefill pauses using measured decode and chunk times

## Description

Keep long prompts moving while preserving four active replies. Check total throughput through eight sessions. Off by default.

## Steps

1. Replay the smallest counterexample with post-IQ8R costs.
2. After review, implement only if the replay survives. Compare native scheduler traces and card runs before enabling any layout.

## Detailed Solution & Technical Design

Reuse the upstream mixed-step controller in core/sched/scheduler.cpp. Keep rad0036 responsible for admission. After draft depth selection, track positive finite elapsed times per active width and depth in the current engine. D is the median decode-only step and P the median full mixed step at legal prefill capacity C. Reset on layout or kernel changes. Target sqrt(D × P) balances relative pause T/D against P/T. Use upstream feedback on aggregate prefill rows, never a separate allowance per prompt. An explicit millisecond target wins. Preserve interleave, prefill-only throughput and existing defaults. Missing measurements use the native path. No model-specific constants.

On the first long join after startup, use the existing busy chunk and interleave until a complete shared chunk yields P. Leave a partial final chunk out of that estimate. Keep using native scheduling if no valid pair exists. Explicit targets never enter automatic calibration.

## Code Samples & Guidance

```
if disabled or explicit_target or no_decode or no_prefill: return native_plan
D, P = observed_costs(width, depth, C)
if invalid(D,P) or P <= D or C < quantum: return native_plan
T = sqrt(D * P)
seed = round_down(C * (T-D)/(P-D), quantum)
cap = clamp(seed, quantum, C)
initialize_once(width, depth, C, cap)
apply_native_mixed_controller(T, total_prefill_rows)
observe_finished_step(elapsed, actual_rows, width, depth)
```

## Files

engines/radiance/components/scheduling/, engines/radiance/patches/, tools/lab/radiance/scheduler_burst.py, tools/tests/lab/test_scheduler_burst.py

## Validation

Smallest disproof: replay one long prompt joining four Glimmer TP3 replies, identical arrivals and token counts, with the new kernel costs. Compare auto:1 and auto:0.25. Preliminary replay cut the worst gap from 1202 to 223 ms but raised p95 from 42 to 223 ms. Reject that candidate if reproduced beyond control spread. Test disabled, explicit override, cold and invalid costs, quantum boundaries and no starvation. Compare lone 34K/132K, matched bursts and shared-prefix suffixes at 1/4/8. Record p95 and worst gap, completion, first token, step time and total and per-session throughput.

After the IQ8R fixes, replay intermediate time targets alongside both native interleave settings. Report worst and p95 gaps, completion and incoming first-token latency per target. Control spread is the observed minimum to maximum of repeated runs of the same control at matched width, arrival grouping and inputs. One observation cannot establish spread. If all smaller worst gaps cost p95, present the table for a decision before implementation.

## Effort & Risk



## Standards



## Acceptance Criteria

Stop on a changed disabled trace, starvation, invalid cap or a repeatable loss against the best matched fixed control. Keep defaults unless four sessions retain speed, eight improve total throughput over four, and all latency and prefill comparisons fit repeat spread. Record a negative result if no policy qualifies.

## Notes



## Change Log

- 2026-12-22T14:14:12.245353+00:00 (created-by): Created by codex-rum64-212
- 2026-12-22T14:15:11.497475+00:00 (updated-by): Updated: section:detailed_solution, section:validation
