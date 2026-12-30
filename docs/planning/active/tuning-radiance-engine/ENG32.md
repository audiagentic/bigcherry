---
id: ENG32
order: 39
plan: tuning-radiance-engine
state: pending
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

## Change Log

- 2026-12-30T21:37:04.848685+00:00 (created-by): Created by agent
