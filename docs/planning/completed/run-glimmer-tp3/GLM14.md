---
id: GLM14
order: 0
plan: run-glimmer-tp3
state: superseded
created-at: '2026-12-22T20:49:46.222144+00:00'
breadth: ''
skill: ''
created-by: codex-rum64-212
work: M
priority: P1
---

# Calibrate three-card transfer overlap by message size and measured hardware performance

## Description

Choose the fastest correct transfer schedule for the actual machine and message. Prioritise four sessions and preserve one through eight, cold prefill and resumed turns. Session count is a test workload. It never selects the launch. Keep performance choices separate from correctness limits.

## Steps

1. Trace the compiled path, message sizes and current overlap. Measure all ranks together and confirm the stock point with the shipped layout.
2. Calibrate in a private benchmark using repeated comparisons and independent validation. Include the actual message sizes at 1 through 8 full-width sessions and representative partial drafts. Report unsupported or ambiguous sizes explicitly. Stop before engine integration for review.
3. Only after approval, connect the measured choices to the selector and collective launch. Compare unprofiled runs against the shipping control. Measure the cost of calibration, lookup and invalidation.
4. Check for performance drift from completed workload measurements. Offer optional idle-only revalidation. Startup never waits for it. Test changed hardware paths and rollback before enabling.

## Detailed Solution & Technical Design

The existing rad0128 prefill overlap excludes speculative batches. Its two halves also require at least 64 rows each. The rad0032/rad0033 three-rank exact collective already has a send, reduce and assemble pipeline. Its usual 262144-element floor excludes four sessions at seven drafts and width 6656. This is a control measurement, not a proposed crossover.

Reuse the all-rank measurement in tools/rad_tune.cpp where possible. The selector in core/plugin/select.cpp applies cached choices at declaration and explicit pins take precedence. A declared upper bound cannot distinguish actual message sizes inside a band. Extend the resolved collective instance with an immutable choice table for actual element counts. Use the same collective plan on every rank, even when the participating plugin names differ. Preserve deliberate operator overrides. When testing automatic mode remove only the competing shipped tuning pin in the experiment.

Select by hardware path (ordered devices and peer or host transport), actual element count, datatype, wire and buffer mode. Use a plain per-shape piece count where it suffices. Never key on versions or digests. Record observed link width, throughput and load as context. Do not force measurement for power or configuration changes. A different topology can use the safe default immediately. Preserve peer access, alignment, scratch capacity, launch validity and synchronization requirements.

Use paired trials in both orders. Choose from training data, then challenge against stock on held-out trials. Keep the incumbent on noisy ties or unexplored shapes. Merge adjacent measured shapes with the same winner only if intermediate points have been validated. Never assume a single monotone crossover. Record the selected point, observations, spread and reason for fallback. Carry no speculative arithmetic or lossy format changes.

Start immediately on an already available compatible choice or the safe default. No cache read, calibration, drift check or refresh may delay readiness. Ignore unavailable, malformed or incompatible tuning records. A completed workload can flag a change in effective exchange time. Drift is advisory only. Allow optional pre-calibration outside startup and recheck only when idle, yielding to incoming work. Keep the incumbent until a challenger wins an independent comparison. No polling, extra transfers or per-step barriers. Activate the same choice on every rank at a drained boundary. If a captured command cannot be updated safely, retain the current choice.

Inside each piece preserve the existing handshake and ascending rank FP32 fold. The installed kernels load the three inputs together. Investigate register prefetch of the next published word group separately only if profiling warrants it and generated code keeps occupancy without spills.

## Code Samples & Guidance

```
start():
    serve immediately with available compatible choice or safe default

optional_idle_calibration(topology, observed_shapes):
    defer if serving work is pending
    for shape in observed_shapes:
        anchor = current_valid_choice(shape)
        measure legal candidates across all ranks in balanced order
        winner = smallest median of slowest-rank elapsed times on training trials
        if exact_output and paired_gain_above_noise(winner, anchor, held_out):
            proposed[shape] = winner
        else:
            proposed[shape] = anchor
    verify common schedule and scratch limits before activating on all ranks

dispatch(collective, actual_elements):
    choice = explicit_override or active.lookup(actual_elements) or current_valid_choice
    publish first piece
    for j in pieces:
        send j+1 and assemble j-1 where present
        sum j in rank order and store once
        publish completion and acquire peer flags
    assemble final piece

on_completed_measurement(sample):
    if comparable_history_shows_drift(sample):
        mark affected shapes for optional idle comparison
```

## Files

engines/radiance/patches/rad0032_ts3_duplex, rad0033_ts3_once, rad0128_glm10_pipelined_prefill, components/libr3d-bc/ar_tunables.h, tools/lab/radiance. Read-only composed sources include kernelcommon/rad_ar_entry.h and libr4d/r4d_ar_twoshot_Nrank_exact.hip.

## Validation

Private screen at 53248 times 1 through 8 BF16 elements. Include one, two, four and eight pieces and stock at each shape. For the initial offline experiment train on four balanced runs, validate on two held-out runs, and demand both validation pairs improve by more than the measured training control range. This filters candidates for further testing only. Check in-place and out-of-place bytes on every rank, non-divisible tails and repeated scratch parity reuse. Test tied data, unseen shapes, rank disagreement, changing link speed, device replacement, altered topology, stale graphs and delayed measurements. No deadlock or rank-local choice is permitted.

Run unprofiled matched ABBA at one through eight sessions, especially four, with predictable and miss-heavy requests. Include long joins, cold prefill and resumed turns. Measure p95 and worst gaps, step time, tokens per step, total tokens/s, first-token latency and calibration overhead. Stop on output disagreement, no end-to-end gain beyond matched repeat spread, or any loss at one, four or eight sessions, cold or resumed.

Start with absent, corrupt and slow storage, and with suspected drift. Verify no readiness dependency and no forced run on power, config or software changes. For the private engine trial use the measured per-shape counts only after held-out success. Default off, identical greedy outputs, no production change pending review.

## Effort & Risk



## Standards



## Acceptance Criteria

Show measured choices and repeat evidence by hardware and actual shape, or record why automatic selection did not win. Require identical results, an improvement beyond control spread at four sessions, no measured load regression, and total throughput rising from four to eight. A changed topology must not reuse an incompatible schedule. An unsupported configuration keeps its safe incumbent.

## Notes

First private three-rank BF16 test on two XTX and an R9700 over host memory, four blocks of 256 threads. One versus two pieces at 212992 elements took 179.94 versus 136.99 microseconds per collective, and at 53248 elements took 50.06 versus 41.90. Means of two reversed-order trials using the slowest rank in each trial. Integer-valued BF16 in-place and repeated out-of-place sums passed byte checks on every rank. This is an isolated exchange measurement. Held-out verification and end-to-end testing remain separate.

2026-12-23 — Private TP3 trial remains open. Two XTX and one R9700 over host memory. At 1/4/8 sessions the measured split used two pieces for 53248/212992/425984 elements against 1/1/8. Control, trial, trial, control wall tok/s on 512-token greedy travel prompts were 95.89/99.79/99.72/95.96, 209.23/233.62/233.62/209.02 and 263.66/288.67/287.94/263.68. Gains were 4.0%, 11.7% and 9.3%. Cold 4188-token prefill changed by −0.70%, +0.01%, +0.81%. Four-session prefill stayed low even when run last. Slowest resumed first token at four rose from 810 to 820 ms against 15 ms control spread.

Hold integration. Only 49 of 52 per-client hashes matched across launches. Eight identical travel prompts always yielded the same seven copies of one output and one of another, but assignment varied even between controls. The final control restarted after a host reboot. Repeat on one boot with distinct prompts and fixed admission order. Require exact per-request outputs and repeat cold single-session and resumed four-session measurements to exclude losses beyond control spread. No serving defaults changed. Local evidence under archive15/eng22/glm14/e2e/matched includes validated.json, report.md, arm data.jsonl files and reverse814/result.txt.

2026-12-25, superseded. The choice of pieces by message size is step 6 of GLM15. The fixed four-piece setting ships.

## Change Log

- 2026-12-22T20:49:46.222144+00:00 (created-by): Created by codex-rum64-212
- 2026-12-22T20:50:36.287783+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-22T20:59:54.067907+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:validation, section:acceptance_criteria
- 2026-12-22T21:01:36.343517+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-22T23:15:44.124147+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:10.685376+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.787085+00:00 (state-transition): State: pending → superseded
