---
id: ENG29
order: 36
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-30T21:36:29.118568+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# Integrated expert execution from Qwen4 to Hy4.1

## Description

Owner request, plan only. Can one Radiance engine use a card for tensor-parallel dense work and also run helper-style whole experts there, with one memory budget and schedule? Start on Qwen4-35B-A3B IQ8R at 32K. Keep production layouts and the dedicated helper path usable throughout. Radiance only. This is the tracking item. Each stage below has its own acceptance tests.

## Steps

1. [ ] [ENG30](ENG30.md) Freeze the Qwen4 production TP3 control and inventory every applicable enhancement.
2. [ ] [ENG31](ENG31.md) Measure the standalone helper control and capture replayable routing traces.
3. [ ] [ENG32](ENG32.md) Bring helper execution into a TP1 engine and prove route, failure and memory parity.
4. [ ] [ENG33](ENG33.md) Share both XTXs between TP2 dense work and integrated expert execution.
5. [ ] [ENG34](ENG34.md) Extend to unequal TP3 and compare attention placement and communication.
6. [ ] [ENG35](ENG35.md) Add the 6900 XT, balance heat and handle misses with no engine-owned routed experts.
7. [ ] [ENG36](ENG36.md) Restore drafting, concurrent serving, prompt overlap, recovery and the rest of the feature matrix.
8. [ ] [ENG37](ENG37.md) Port to Hy4.1, qualify at 1M and decide per layout. Record regressions and rollback.

## Detailed Solution & Technical Design

### Execution contract

Assign roles independently for attention and KV, dense and shared FFN, routed experts, draft, logits and media. One engine owns each physical GPU once. A card may perform several roles. Partition routed experts within every layer so the selected experts on different GPUs can run in parallel. Splitting consecutive layers alone cannot do that. Run a shared expert concurrently only where the graph has independent inputs and buffers. A later layer waits for the previous residual.

Keep three cases distinct in receipts and measurements. Existing whole experts inside a TP rank form the control. The target is an integrated expert executor with its own logical pool and lanes inside the engine. It can share devices with tensor ranks. In the strict arm the conventional TP graph owns zero routed weights, including on a miss. A separate arm may use spare R9700 memory. Report physical residency independently from logical ownership. Never launch two independent allocators on the same card.

### Comparison rules

First prove correctness using identical weights, tokenizer, prompts, cache state, seeds, precision, draft settings and exact transport. Record resolved differences. Compare router choices, scales, per-expert products, weighted sums, residuals and logits on captured inputs. Require exact integer routing and byte-preserving moves. Define floating tolerances from reference repeats before tuning. Explain any routing tie, output difference or tool failure. Include NaN and invalid-route rejection.

Profile each card separately. Split queue wait, copy, kernel, synchronization, combine, spill and idle time. Correlate by request, layer, step and generation. Measure critical path without adding overlapping intervals. Repeat throughput without tracing. Use paired A B B A fresh starts, at least three uncached trials per workload per start, same power and topology. Report per-client decode, aggregate generated tokens divided by group wall time, prompt rate, first token, p50/p95 token gaps, worst stall, VRAM headroom, pinned and available RAM, swap and energy per token where available. Use the existing comparison gate and repeat noisy wins. Require gains beyond observed run variation without material losses in quality, capacity or tail latency. Record trade-offs for owner decision.

Each stage starts from the last passing configuration. Keep a selectable control and isolate changes one at a time. A failed experiment may be removed from the candidate after its failure is recorded. A failed correctness or memory check blocks dependent runs. No silent fallback or automatic production switch.

### Migration checklist

These are starting points for ENG30. Inventory the resolved recipe and active layout again at implementation time. Header names below refer to `engines/radiance/components/moe-remote`. Patch IDs refer to `engines/radiance/patches`. Carry every passing check forward to each larger topology.

| Capability | Current implementation | First check | Required evidence |
|---|---|---|---|
| Whole experts and per-rank kernels | rad0101, rad0016, rad0149 | ENG30 | Per-layer owner counts, actual kernel and device per rank |
| Handoff and route capture | rad0002, rad0043, rad0044 | ENG31 | Replay reproduces the routed rows and reference sums |
| Load, residency and buffers | expert_reader.h, worker_bootstrap.h, worker_footprint.h | ENG32 | Peak and steady allocations reconcile without duplicate weights |
| Admission and generation lifetime | admission_ledger.h, owner_generation.h, lane_reload.h | ENG32 | Cancel, drain and reload leave no stale references |
| Device tables and prequeue | rad0102, native_helper_executor.h, NATIVE_PREQUEUE.md | ENG33 | Launch timestamps, queue depth, eligibility and fallback counts |
| Compaction, lane selection and down projection | route_compact.h, worker_lanes.h, rad0115 | ENG33 | Actual routes and kernels around every width boundary |
| Combine and exchange | worker_combine.h, engine_rank_coordinator.h, libexchange component | ENG34 | Per-link bytes, last rank wait, numerical parity |
| KV owners and checkpointing | kv-cache component and serving session | ENG34 | One budget per owner and identical logical rollback position |
| Heat, misses and movement | heat_publication.h, worker_move_slots.h, worker_policy_live.h | ENG35 | Forced misses, transfer cost, no mixed generations |
| Draft and verification | rad0142, rad0153 | ENG36 | Acceptance by depth, rejection rollback and useful tokens per second |
| Mixed prefill and decode | rad0020, scheduling/bc_prefill_governor.h | ENG36 | Fairness, time to first token and tail gaps at 1, 4 and 8 clients |
| Recovery and diagnostics | moe_helper_watch.h, rad0148, recorder and serving components | ENG36 | Fault identifies rank and stage, restart and fallback succeed |
| Model-specific path | HY01 and the selected Hy4.1 recipe | ENG37 | RAM Engram, full-context retrieval, measured placement and memory limits |

## Code Samples & Guidance



## Files

Engines and layouts under engines/radiance and layouts/radiance. Use existing tools/lab/radiance and tools/lab/hy41. Link stage evidence here. RSC56 owns standalone helper throughput, RUM57 owns live moves, RSC72 owns placement reporting, HY01 owns model qualification. Reuse their results where identities match.

## Validation

At every stage apply the comparison rules above. Start with card-free tests. Hardware evidence must name the effective configuration and kernel, placement and scheduling receipts. Store compact reproductions and hashes under docs/evidence. Performance measurements use isolated leases. Never infer runtime activation from a build or a graph alone.

## Effort & Risk



## Standards



## Acceptance Criteria

Close after each stage has a recorded disposition with evidence. Every applicable shipping feature must have passed on its target path before claiming parity. A blocked or failed feature keeps that path experimental. Retain negative results and the fastest safe fallback. Only the owner can promote a layout or retire the standalone path.

## Notes



## Change Log

- 2026-12-30T21:36:29.118568+00:00 (created-by): Created by agent
- 2026-12-30T21:39:36.232082+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-30T21:43:36.385917+00:00 (state-transition): State: pending → in_progress
