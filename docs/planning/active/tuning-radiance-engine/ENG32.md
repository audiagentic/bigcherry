---
id: ENG32
order: 39
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-30T21:37:04.848685+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# 3. Run the helper executor inside one engine

## Description

After ENG31. Use the R9700 as the only dense rank and the XTXs as expert devices. Keep the same ownership, lanes and math as the standalone control. This first change isolates process and transport overhead.

## Steps

1. [ ] Expose the existing native executor through an engine-owned device context. Keep model-specific shape, quantization and combine rules in adapters. Reuse kernel selection, table claims, lane descriptors, weight reading and route packing. Keep standalone transport behind the same execution contract. Key plan and calibration identities by executor kind and actual devices.
2. [ ] Give each physical device one allocation ledger, queues, power policy, event pool and lifetime. Account for immutable weights, KV and checkpoints, draft, activations, staging, prequeue tables, replicas, swap slots and reserve before expert placement. Reconcile measured peaks against the budget. Preserve all existing duplicate-device protections for separate processes.
3. [ ] Replace the interprocess handshake only where an in-process event proves the same ordering. Carry request, parent, layer, token span, lane, generation and completion identity. Bound admission and require consumption before reuse. Test deterministic reference mode before enabling native prequeue, graph replay, lane resizing, row compaction and combine one at a time.
4. [ ] Exercise reload, drain, cancellation, fault during capture, device loss and stale table replacement. A failed integrated engine can affect all devices. Stop new work, retire outstanding claims safely, provide actionable diagnostics and restart from the standalone control.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/moe-remote/{native_helper_executor.h,native_prequeue_contract.h,owner_generation.h,admission_ledger.h,worker_epoch.h,moe_remote_hook.cpp}, kernel-shared/mailbox, serving/{owner_map.cpp,session.cpp,v2}, rad0002, rad0102.

## Validation

Run the ENG31 oracle with local and remote execution on identical inputs. Test refusal before table claim versus faults after claim, simultaneous clients, reverse completion, repeated starts, leak checks and wrong-device handles. Trace actual launches and prove no separate helper process exists on integrated devices.

## Effort & Risk



## Standards



## Acceptance Criteria

TP1 integrated execution matches the reference at each layer and end to end. No double allocations, unresolved requests, silent device fallback or retired-generation writes. Profiling and restart evidence precede co-location.

## Notes

30 December. First single-process Qwen4 control with native prequeue matched all 14 standalone choices. Both worker libraries in the serving engine with clean shutdown. No speed gain from this change alone. See docs/evidence/2026-12-30-integrated-qwen/README.md and tools/lab/integrated/embed.py. Still disjoint devices, stock mailbox, private work root, separate measurement workers. Front does not read worker counters from the engine log. Identity, recovery, concurrency and event ordering still need qualification before promotion.

30 December. First single-process Qwen4 control with native prequeue matched all 14 standalone choices. Both worker libraries in the serving engine with clean shutdown. No speed gain from this change alone. See docs/evidence/2026-12-30-integrated-qwen/README.md and tools/lab/integrated/embed.py. Still disjoint devices, stock mailbox, private work root, separate measurement workers. Front does not read worker counters from the engine log. Identity, recovery, concurrency and event ordering still need qualification before promotion.

Embedded prequeue off reproduced all 14 standalone texts and all 20 first-token top-five IDs and scores. Engine log confirmed zero prepared lanes on both embedded workers. See docs/evidence/2026-12-30-integrated-hy41. No live device loss or teardown proof yet.

## Change Log

- 2026-12-30T21:37:04.848685+00:00 (created-by): Created by agent
- 2026-12-30T22:09:16.814823+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T22:10:23.635747+00:00 (updated-by): Updated: section:notes
- 2026-12-30T23:20:31.623897+00:00 (updated-by): Updated: section:notes
