---
id: RUM68
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-22T14:14:12.245353+00:00'
breadth: ''
skill: advanced
created-by: codex-rum64-212
priority: P1
work: M
---

# Bound mixed prefill pauses using measured decode and chunk times

## Description

**Merged into [ENG23](../../completed/tuning-radiance-engine/ENG23.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Keep long prompts moving while preserving four active replies. Check total throughput through eight sessions. Off by default.

## Steps

1. Replay the smallest counterexample with post-IQ8R costs.
2. After review, implement only if the replay survives. Compare native scheduler traces and card runs before enabling any layout.

## Detailed Solution & Technical Design

Reuse the upstream mixed-step controller in core/sched/scheduler.cpp. Keep rad0036 responsible for admission. After draft depth selection, track positive finite elapsed times per active width and depth in the current engine. D is the median decode-only step and P the median full mixed step at legal prefill capacity C. Reset on layout or kernel changes. Target sqrt(D × P) balances relative pause T/D against P/T. Use upstream feedback on aggregate prefill rows, never a separate allowance per prompt. An explicit millisecond target wins. Preserve interleave, prefill-only throughput and existing defaults. Missing measurements use the native path. No model-specific constants.

On the first long join after startup, use the existing busy chunk and interleave until a complete shared chunk yields P. Leave a partial final chunk out of that estimate. Keep using native scheduling if no valid pair exists. Explicit targets never enter automatic calibration.

### Design review, 2026-12-23: what smaller chunks can and cannot buy

This replaces the target sqrt(D x P) and the seed formula above. Neither accounts for the fixed cost of a chunk, and sqrt(D x P) depends on the configured chunk size, which says nothing about how long a pause is acceptable.

Costs, all measured by the engine while it runs: a decode step takes D. A chunk of m prompt rows takes o + c x m, where o is the cost of a chunk that does not depend on its rows. A mixed step takes D + o + c x m and gives every running reply one step. Reading R rows in chunks of m, with k decode-only steps after each chunk, takes (R / m) x (o + (k + 1) x D) + c x R.

What follows:
1. For the same number of decode steps, a smaller chunk never makes the new prompt finish sooner and never gives the running replies more tokens. Each extra chunk costs o. Its only gain is a shorter longest pause.
2. If o is close to zero, small chunks without decode-only steps give the same average as large chunks with them, and a much shorter longest pause. That is the case worth building.
3. If o is several times D, small chunks are a loss for everyone except in the longest pause.

**The p95 gap is the wrong measure for this choice.** With a full chunk of 1202 ms, decode steps of 42 ms and auto:0.25, there are seven decode-only steps per chunk: eight tokens in about 1.5 s, or 187 ms a token, while p95 over the whole run reads 42 ms, because the chunk gaps are under five percent of all gaps. With every step at 223 ms the reply gets a token each 223 ms. The two are 1.2 times apart in what the user gets, not five times. Compare instead, over the time the prompt is being read: tokens per second of the running replies, the longest pause, and the time to the new prompt's first token.

**Rule.** One setting, `mixed-step-target-ms: auto`; off by default; an explicit number wins. The pause is the shortest one whose cost stays within the share the operator already gave to running replies (`prefill-interleave auto:SHARE`), so there is no new number:
- Native at that share: chunk C, then n = floor(SHARE x P / D) decode-only steps. Prompt time per row: (o + c x C + (n + 1) x D) / C.
- Candidate: chunk m, no decode-only steps. Prompt time per row: (o + c x m + D) / m.
- The smallest m that does not delay the new prompt: m = C x (o + D) / (o + (n + 1) x D).
- Tokens for the running replies against native: (o + (n + 1) x D) / ((o + D) x (n + 1)). This is 1 when o is 0 and falls towards 1 / (n + 1) as o grows.

Use the candidate only when that ratio is within the repeat spread of 1. Otherwise stay on the native path. Upstream's MixedStepTarget controller then holds the pause at D + o + c x m; only the seed and the target are ours.

Where it goes: a small patch beside `step_cost_locked` that also fits o and c, plus the config value. No second controller. `prefill-interleave` is not used while the target is active, since each mixed step already carries every running reply.

Not covered here, by choice: the wide decode step (four sessions against eight). It is a kernel cost, not a scheduling one, and no pause rule changes it. It keeps its own work (NCK21 and the Glimmer kernel items).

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

```
# fit on the step thread, prefill or mixed steps that waited for the card, by exact decode width
observe(step):
    if decode only: D[width] = ema(D[width], ms)
    else:           add (rows, ms - (width ? D[width] : 0)) to a running least squares over rows
                    # needs two row counts at least 4 quanta apart; a partial last chunk is the second one
    o, c = intercept (not below 0), slope

auto_target(width):
    if explicit target: return it
    if D[width], o or c missing, or c <= 0: return none               # native path
    P = o + c * C
    n = floor(share * P / D)
    if n == 0: return none                                             # nothing to redistribute
    ratio = (o + (n + 1) * D) / ((o + D) * (n + 1))
    if ratio < 1 - spread: return none                                 # chunks cost too much to split
    m = round_up(C * (o + D) / (o + (n + 1) * D), quantum)
    return target = D + o + c * m, seed rows = m

# recompute only when no prompt is in progress, so the rule does not change inside one prompt
# spread: relative repeat spread of D, from the same samples; not a setting
```

Worked check with o = 0, D = 42 ms, P = 1202 ms, SHARE 0.25: n = 7, m = C / 8, pause 42 + 150 = 192 ms, ratio 1. With o = 200 ms: ratio 0.28, so the rule keeps the native path.

## Files

engines/radiance/components/scheduling/, engines/radiance/patches/, tools/lab/radiance/scheduler_burst.py, tools/tests/lab/test_scheduler_burst.py

## Validation

Smallest disproof: replay one long prompt joining four Glimmer TP3 replies, identical arrivals and token counts, with the new kernel costs. Compare auto:1 and auto:0.25. Preliminary replay cut the worst gap from 1202 to 223 ms but raised p95 from 42 to 223 ms. Reject that candidate if reproduced beyond control spread. Test disabled, explicit override, cold and invalid costs, quantum boundaries and no starvation. Compare lone 34K/132K, matched bursts and shared-prefix suffixes at 1/4/8. Record p95 and worst gap, completion, first token, step time and total and per-session throughput.

After the IQ8R fixes, replay intermediate time targets alongside both native interleave settings. Report worst and p95 gaps, completion and incoming first-token latency per target. Control spread is the observed minimum to maximum of repeated runs of the same control at matched width, arrival grouping and inputs. One observation cannot establish spread. If all smaller worst gaps cost p95, present the table for a decision before implementation.

Added 2026-12-23. Smallest disproving test, before any code:
1. Get o and c from step times already recorded: two chunk sizes at the same context depth on the same build (TP3 Glimmer 2048 and 8192; Qwen4; 27B). The figures in the scheduler brief (34K prompt: 2,377 tok/s at 2048 rows, 2,900 at 8192) give about 0.86 s and 2.82 s a chunk, so o is about 0.2 s, five times a decode step. They are from before the IQ8R kernel fixes and must be taken again. If o is still above D, the rule selects the native path on Glimmer TP3 and nothing is built for it.
2. If o is below D / 4 on any shipped layout, run the existing simulator with the fitted costs (`SIM_PF0` is o and `SIM_PFB` is c): native at auto:0.25 and auto:1 against the rule, one 34K prompt joining four replies. Pass: tokens a second of the running replies and the first token of the new prompt within the repeat spread of native, and the longest pause at least halved.
3. Card run on that layout at 1, 4 and 8 sessions.

Stop rule: o above D / 4 on every shipped layout, or no layout passes 2. Then close the item with the table of o, c and D per layout as the result; the work that would help is lowering o.

## Effort & Risk



## Standards



## Acceptance Criteria

Stop on a changed disabled trace, starvation, invalid cap or a repeatable loss against the best matched fixed control. Keep defaults unless four sessions retain speed, eight improve total throughput over four, and all latency and prefill comparisons fit repeat spread. Record a negative result if no policy qualifies.

## Notes

2026-12-25, superseded. Not started. RSC59 describes the same aim in a general form (two goals: longest pause in a running reply, longest wait of a short prompt), and it waits for the answer of ENG18.

## Change Log

- 2026-12-22T14:14:12.245353+00:00 (created-by): Created by codex-rum64-212
- 2026-12-22T14:15:11.497475+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-23T03:50:22.520913+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-25T10:19:10.560603+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.691257+00:00 (state-transition): State: pending → superseded
- 2026-12-28T03:24:19.216464+00:00 (state-transition): State: superseded → pending
- 2026-12-28T05:59:20.801996+00:00 (state-transition): State: pending → superseded
