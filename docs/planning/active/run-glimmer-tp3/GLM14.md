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

# Overlap three-card decode transfers and summation at four sessions

## Description

Reduce Glimmer TP3 reply gaps at four sessions. Keep one and eight sessions, cold prefill, and resumed turns at least as fast. Keep the order of the arithmetic and all checkpoint boundaries.

## Steps

1. Measure the installed TP3 and TP2 profiles at 4, 1 and 8 sessions. Separate draft, target compute, reduction and synchronization. Check the actual message sizes and selected launch path. Screen the existing block count knob first.
2. If exchange dominates, test smaller pipelined messages in a private three-card collective benchmark. Use the existing exact kernel. Test independent word prefetch separately only if instruction traces expose serialized reads.
3. Advance only a winning arm to matched unprofiled engine runs. Ship no default without the end-to-end comparison.

## Detailed Solution & Technical Design

Glimmer rad0128 overlaps the two prefill halves across lanes, but excludes speculative steps. Splitting the 32 verification rows would also fall below the 64-row minimum per half. Instead partition independent hidden-dimension words within each exact all-reduce. At seven drafts per session, 1/4/8 full widths carry 53,248/212,992/425,984 elements for 6,656 channels. The standard 262,144 piece threshold excludes four. Verify the resolved floor and shapes in each run.

Exercise rad0032 and rad0033's existing pipeline at 2 and 4 pieces for the middle band only. Test 3 pieces too if supported by the private launcher. Keep the current single piece for small messages and configured 8 for larger ones. For the experiment pass the piece count to the existing exact launcher directly. For engine integration use a disabled-by-default tunable shared by both plugin declarations, resolved from identical rank-invariant dimensions and settings. Preserve current behavior for peer access, other world sizes and other dtypes. Reject inconsistent rank choices before launch. Never skip a flag, reuse scratch early or change ascending-rank FP32 addition. The last layer's result must be ready before its dependent consumer. More pieces mean more handshakes and less work per wave. Do not assume overlap wins.

A second experiment, only if needed, preloads independent word k+stride into registers before summing word k inside reduce2_once. Both words must already be published. Compare generated ISA for existing compiler hoisting and spills before a card run.

## Code Samples & Guidance

```
pieces = current_choice()
if experiment and eligible_exact_host_tp3 and 131072 <= elements < 262144:
    pieces = experiment_count
publish first input piece using the existing handshake
for j in pieces:
    send j+1 and assemble j-1 where present, using fused path where valid
    sum j in rank order and store once
    publish completion and acquire peer flags
assemble final piece
```

## Files

engines/radiance/patches/rad0032_ts3_duplex, rad0033_ts3_once, rad0128_glm10_pipelined_prefill, components/libr3d-bc/ar_tunables.h, tools/lab/radiance. Read-only composed sources include kernelcommon/rad_ar_entry.h and libr4d/r4d_ar_twoshot_Nrank_exact.hip.

## Validation

First disproof: 212,992 BF16 elements on XTX/XTX/R9700, same placement and buffers, one piece against 2 and 4, reversed repeat order. Check all output bytes on every rank, in-place aliasing, non-divisible tails, repeated parity slot reuse and no hangs. Stop on disagreement or no time saved beyond repeated-control spread. Check both edges of the band and unchanged launch choices outside it. On a winner run unprofiled ABBA with matching seeds at 4/1/8 and a long prompt joining four replies. Include p95 and worst gaps, step time, tokens per step, total tokens/s, first-token time, cold prefill and resumed turns.

## Effort & Risk



## Standards



## Acceptance Criteria

Record a rejected experiment or show four-session improvement beyond control spread with identical output and no loss at one or eight sessions, in prefill or on resume. No throughput decline from four to eight.

## Notes



## Change Log

- 2026-12-22T20:49:46.222144+00:00 (created-by): Created by codex-rum64-212
- 2026-12-22T20:50:36.287783+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
