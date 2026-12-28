---
id: RAD22
order: 0
plan: patching-radiance-rdna3
state: superseded
created-at: '2026-10-23T05:23:14.763211+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P3
---

# moe-remote: replicate high-variance hot experts on both XTX helpers and route each to the less-loaded replica

## Description

**Merged into [RUM57](../../active/patching-radiance-upstream/RUM57.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Per-step helper imbalance in the Flash-Next helper layout (2026-10-23 trace, combine off, 2 runs x 2 arms): the busier helper gets +16% routes over the mean on the median step, and the slower helper's GPU time exceeds the per-step mean by ~9-10% (prefill 525 vs 480 ms, decode 5,400 vs 4,870 ms over the bench). Totals are balanced (1.38M vs 1.46M routes), so the skew is per-step variance that static ownership (R3_MOE_WORKER_BALANCE, already shelved) cannot fix. Tensor-splitting every expert across both XTX was assessed and shelved (see the model page). The hot experts are already on the XTX cards (hottest-first ownership), but each is owned by exactly one card. This item: give a small set of high-variance hot experts a second copy, so each is resident on both helpers and send each route to the replica on the less-loaded helper that step, keeping full-width GEMMs.

## Steps

1. Harness first: from TRACE/route captures, simulate per-step assignment with K replicated experts (K = 8..128) and report the critical-path saving vs the VRAM given up (displaced experts fall back to the R9700).
2. Choose replicas by load variance, not mean heat (DeepSeek EPLB eplb.py: replicate, then pack by estimated load).
3. Engine side (rad0002 publish): per step, assign each replicated expert's routes to the helper with fewer routes so far; protocol carries the choice.
4. Helper: hold the replicas; no other change.
5. A/B vs the parent build in helper-ab.json; KLD gated (same expert math, but owner/accumulation order may alter rounding).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/moe-remote/ (r3_moe_worker.cpp, moe_mailbox_ops.hip, moe_lane_common.h)
engines/radiance/patches/rad0002_moe_remote_handoff/
tools/lab/radiance/heat-placement/ (simulation from traces)

## Validation

Simulation shows a critical-path saving larger than the extra R9700 fallback cost; end-to-end A/B pp and tg not worse with complete separation for the claimed gain; output bit-identical.

## Effort & Risk



## Standards



## Acceptance Criteria

A measured end-to-end gain (prefill or decode) over the parent build with no regression, or a recorded negative result with the simulation numbers.

## Notes

Upper bound from the trace: ~10% of helper GPU time, about 2-3% end to end. Lower priority than RAD21 (round-trip overlap). Prior art: DeepSeek EPLB (github.com/deepseek-ai/EPLB), vLLM/SGLang redundant experts, FasterMoE expert shadowing. GPT review req_bigcherry_e3de4a2ecbd9 (2026-10-23).



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "MERGE as costed optional replication only if RHP04 solver/RHP13 can express it" was NOT applied; this item stays open. Why: docs/planning/active/patching-radiance-heat-placement/RHP04.md:25 and :80 require disjoint, exactly-once ownership, directly excluding RAD22's simultaneous hot-expert replicas; RHP13.md:14-30 concerns movement between execution and residency tiers rather than per-step replica routing. RAD22.md:21-32 still requires a measured K-versus-eviction simulation and gated end-to-end comparison; RAD23.md continues to sequence RAD22 after profiling. Active items that reference this one: RAD23. Preserve the simulation-first replica experiment unless the RHP solver contract is explicitly extended to multiple resident copies and per-step replica routing.

2026-11-30 RV4843: Deferred until qualified RHP11/12/16 and current exposed imbalance justify captured replica K8..128 simulation with eviction, fallback and net savings. Preserve exactly-once ownership and H/R contract, independent KL and paired serving. No default replicas.

## Execution gate review (2026-10-23)

- **Simulation-only first PR** after RAD21 profiling. Use captured per-step per-expert route and duration distributions, paired with available VRAM and R9700 fallback costs. Evaluate replica counts K and explicit eviction costs (not only helper route imbalance). Report median/p95/p99 critical path and the theoretical upper bound as a bound, not a forecast.
- Avoid an unsupported claim of bit-identical output: changing expert assignment and cross-helper accumulation order may change FP rounding even when expert weights and route sets match. Require KL mean/p99, top-1, accepted MTP rate and fixed-text decode checks against baseline before declaring safe.
- Only proceed to a separate implementation PR if simulated net saving exceeds transfer/eviction overhead with margin. Dynamic placement must not assume H=2 (depends on RAD23 H/R contract); otherwise record a negative result and stop.

## Change Log

- 2026-10-23T05:23:14.763211+00:00 (created-by): Created by agent
- 2026-10-23T05:23:32.642210+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:acceptance_criteria, section:notes
- 2026-11-04T04:24:02.600474+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4843
- 2026-11-30T03:27:34.272381+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:32:24.954794+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:15.734285+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:19.387570+00:00 (state-transition): State: pending → superseded
