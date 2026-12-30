---
id: ENG33
order: 40
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-30T21:37:39.493702+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# 4. Share the XTX pair between TP2 and whole experts

## Description

After ENG32. Run dense work and the integrated expert executor on the same two XTXs. Start with an all-resident 32K IQ8R case. Keep attention geometry constant for the first comparison.

## Steps

1. [ ] Compare native TP2 with identical whole-expert placement where supported, integrated execution with static placement, then integrated execution with prequeue. Mark a width-sharded reference separately. Prove data ownership through actual weight handles, including the strict case with zero routed allocations in the normal TP branch.
2. [ ] Compute one consistent routing decision per token and layer. Partition by expert owner, compact token rows, execute whole experts concurrently, and weight each contribution exactly once. Keep local rows on device. Test one owner versus replicated deterministic routing if broadcasting the IDs costs more. Preserve router tie-breaking and expert labeling.
3. [ ] Start serialized, then use events to overlap shared FFN with routed work and independent copies. Compare one stream with bounded compute and transfer queues. Track scratch lifetimes, graph replay, priority inversion and starvation when the dense and expert schedules meet. Never launch later dependent layers using guessed activations.
4. [ ] Try combining local partials before communication, reduce to the next consumer when possible, and fuse residual addition with the final combine. Keep a full exact reduction when every rank needs the result. Check whether experts can be grouped by active routes without padding inactive rows.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/{moe-remote/engine,libexchange,libr3d-bc,scheduling,serving}, rad0017, rad0018, rad0101, rad0115 and the pinned common MoE graph via managed patches.

## Validation

Run ENG29 gates at one client and concurrent stress with local-only, remote-only, split, empty-rank and all-hot-on-one-card routes. Show from a trace which work overlaps. Count route copies, bytes, collectives and queue wait. Compare identical tensor values before and after combine and replay.

## Effort & Risk



## Standards



## Acceptance Criteria

Both XTXs execute dense and integrated expert work safely. No duplicated expert tensor, unaccounted activation copy, missed route, double combine or deadlock. Record effects of each scheduling change separately.

## Notes

## Change Log

- 2026-12-30T21:37:39.493702+00:00 (created-by): Created by agent
