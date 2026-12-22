---
id: KSR04
order: 0
plan: tuning-kernel-specialisation
state: superseded
created-at: '2026-12-21T12:44:46.153248+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
---

# Specialise and fuse execution across supported models

## Description

All KSR01 targets equal. Select measured bottlenecks, use KSR02 findings and KSR03 library boundaries.

## Steps

S2: replay recorded same-pin workload, profile per rank/critical path, select existing upstream fusion first. One candidate per equal target; test isolated row then end-to-end A/B with same model bytes, layouts, prompts, context, draft policy and placement. Record decode ms/step, accepted tokens/step and tok/s, prefill throughput/TTFT, launches and correctness. Screen cold and resident weights and live M versus executor capacity. Use existing qualification gates and GPU lease. Stop if no repeatable gain or parity failure; retain native fallback and record rejection.

## Detailed Solution & Technical Design

First candidate per target (not new owners): Qwen4 IQ4R TP2: hc_read n2048/hc4 and expert/activation preparation; confirm current selected row and isolate residual fusion from the already-tuned hc row. Qwen27B IQ8R TP3: small per-rank M GEMV (256x5120, 5120x2304, 5120x1536) and GDN/quantisation/TP epilogues; remeasure current pin vs older 2026-11-23-27b-decode-gemm-efficiency. FlashNext: RUM26/ENG21 native helper grouped GEMV, routing/reduction handoff critical path; do not resurrect private lanes. Glimmer: GLM10/11 window/FFN, new exact window row already qualified. NemoChonk: NCK03/10 packed group-32 MXFP4 (real sorted routes, matching output/activation controls), GDP and wide-residual; prioritise expert residency before attributing gains to arithmetic. Flash variant source-only until control exists.

## Code Samples & Guidance



## Files

engines/radiance/components, patches, recipes/configs, docs/evidence and owning plans

## Validation

Existing qualification and regression gates; lease before GPU work.

## Effort & Risk



## Standards



## Acceptance Criteria

Promoted variants show measured gains, correctness, speculative acceptance where relevant, hardware/layout compatibility and no unrelated regressions.

## Notes

2026-12-22 evidence: docs/evidence/2026-12-21-glm11-exact-native-window/README.md reports identical outputs and about 2% serving prefill improvement; retain GLM11 ownership. docs/evidence/2026-12-21-nck02-tp1-control/README.md reports corrected XTX MXFP4 scaling but strict BF16 parity still open; packed DOT4 and matched E4M3 close on rotating experts, expanded weights lose bandwidth. Do not promote probe or claim end-to-end speedup. Both use existing evidence rather than redoing completed measurements.

2026-12-22 (AEDT) superseded by KSR05 (one kernel-layout plan, lead's decision); open steps moved there.

## Change Log

- 2026-12-21T12:44:46.153248+00:00 (created-by): Created by agent

## Reviews

- RV9848
- RV9853
- 2026-12-21T13:25:15.275778+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T13:42:57.395983+00:00 (updated-by): Updated: section:steps
- 2026-12-21T13:44:23.770220+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T13:44:47.616849+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:24:22.680188+00:00 (state-transition): State: pending → superseded
