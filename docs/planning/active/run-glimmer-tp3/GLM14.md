---
id: GLM14
order: 0
plan: run-glimmer-tp3
state: pending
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
4. Check for performance drift from completed workload measurements. Recalibrate only affected shapes at an idle boundary. Test changed hardware paths and rollback before enabling.

## Detailed Solution & Technical Design

The existing rad0128 prefill overlap excludes speculative batches. Its two halves also require at least 64 rows each. The rad0032/rad0033 three-rank exact collective already has a send, reduce and assemble pipeline. Its usual 262144-element floor excludes four sessions at seven drafts and width 6656. This is a control measurement, not a proposed crossover.

Reuse the all-rank measurement in tools/rad_tune.cpp and machine-keyed tuning records where possible. The selector in core/plugin/select.cpp applies cached choices at declaration and explicit pins take precedence. A declared upper bound cannot distinguish actual message sizes inside a band. Extend the resolved collective instance with an immutable choice table for actual element counts. Use the same collective plan on every rank, even when the participating plugin names differ. Preserve deliberate operator overrides. When testing automatic mode remove only the competing shipped tuning pin in the experiment.

Key measurements by ordered devices, negotiated link widths and rates, peer or host path, NUMA placement, driver and participating kernel build identities, datatype, wire, in-place mode, lane and relevant compute load. Treat measured effective exchange time as authoritative. Link ratings cannot predict contention. Profile shapes from completed traces and reprice with the slowest participating rank. Begin with the exact kernel's supported piece counts and current block count. Screen block count separately and confirm the winning combination together. Keep peer access, scratch capacity, alignment, launch validity and synchronization rules unchanged.

Use paired trials in both orders. Choose from training data, then challenge against stock on held-out trials. Keep the incumbent on noisy ties or unexplored shapes. Merge adjacent measured shapes with the same winner only if intermediate points have been validated. Never assume a single monotone crossover. Record the selected point, observations, spread and reason for fallback. Carry no speculative arithmetic or lossy format changes.

Precalibrate on installation or during idle capacity and reuse on matching hardware. In live operation use existing completed-step telemetry grouped by the same shape and load. Distinguish inter-rank skew from transfer cost using sampled per-rank timings during a diagnostic run. Drift outside the control distribution requests revalidation, never an immediate switch based on one slow sample. Compare incumbent and challenger directly before changing. No polling, host waits, new per-step barriers or extra transfers on the serving path. Publish a common generation only at a drained collective boundary. Invalidate affected captured commands before reuse. If capture cannot be refreshed safely defer activation to the next start. On mismatch discard the table consistently before dispatch. Keep the previous known-good generation for rollback.

Inside each piece preserve the existing handshake and ascending rank FP32 fold. The installed kernels load the three inputs together. Investigate register prefetch of the next published word group separately only if profiling warrants it and generated code keeps occupancy without spills.

## Code Samples & Guidance

```
calibrate(topology, observed_shapes):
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
        coalesce idle calibration request for affected shapes
```

## Files

engines/radiance/patches/rad0032_ts3_duplex, rad0033_ts3_once, rad0128_glm10_pipelined_prefill, components/libr3d-bc/ar_tunables.h, tools/lab/radiance. Read-only composed sources include kernelcommon/rad_ar_entry.h and libr4d/r4d_ar_twoshot_Nrank_exact.hip.

## Validation

Private screen at 53248 times 1 through 8 BF16 elements. Include one, two, four and eight pieces and stock at each shape. For the initial offline experiment train on four balanced runs, validate on two held-out runs, and demand both validation pairs improve by more than the measured training control range. This filters candidates for further testing only. Check in-place and out-of-place bytes on every rank, non-divisible tails and repeated scratch parity reuse. Test tied data, unseen shapes, rank disagreement, changing link speed, device replacement, altered topology, stale graphs and delayed measurements. No deadlock or rank-local choice is permitted.

Run unprofiled matched ABBA at one through eight sessions, especially four, with predictable and miss-heavy requests. Include long joins, cold prefill and resumed turns. Measure p95 and worst gaps, step time, tokens per step, total tokens/s, first-token latency and calibration overhead. Stop on output disagreement, no end-to-end gain beyond matched repeat spread, or any loss at one, four or eight sessions, cold or resumed.

## Effort & Risk



## Standards



## Acceptance Criteria

Show measured choices and repeat evidence by hardware and actual shape, or record why automatic selection did not win. Require identical results, an improvement beyond control spread at four sessions, no measured load regression, and total throughput rising from four to eight. A changed topology must not reuse an incompatible schedule. An unsupported configuration keeps its safe incumbent.

## Notes



## Change Log

- 2026-12-22T20:49:46.222144+00:00 (created-by): Created by codex-rum64-212
- 2026-12-22T20:50:36.287783+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-22T20:59:54.067907+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:validation, section:acceptance_criteria
