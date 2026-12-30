---
id: ENG33
order: 40
plan: tuning-radiance-engine
state: in_progress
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

30 December. Built and ran the native whole-expert shared-device graph on two XTXs. Both dense ranks use engine weight handles and a single resident set of 128 whole experts per layer. No separate worker allocation. A second stream cost ~9 tokens/s, the single-stream interleaved schedule recovered to within 1 token/s of stock, all 14 choices matched on four arms. See docs/evidence/2026-12-30-integrated-qwen and tools/lab/integrated. Testing draft concurrency and porting a single-queue schedule to Hy4.1 as an early diagnostic. Still open: numerical comparison of intermediate tensors, strict independent table ownership, transfer and GPU fault cases. No production change.

30 December. Built and ran the native whole-expert shared-device graph on two XTXs. Both dense ranks use engine weight handles and a single resident set of 128 whole experts per layer. No separate worker allocation. A second stream cost ~9 tokens/s, the single-stream interleaved schedule recovered to within 1 token/s of stock, all 14 choices matched on four arms. See docs/evidence/2026-12-30-integrated-qwen and tools/lab/integrated. Testing draft concurrency and porting a single-queue schedule to Hy4.1 as an early diagnostic. Still open: numerical comparison of intermediate tensors, strict independent table ownership, transfer and GPU fault cases. No production change.

Three-token drafted concurrent requests at one, four and eight clients give no clear TP2 schedule gain. The unchanged reference itself varied under concurrency, matching 2/2, 3/8 and 2/16 messages across two runs. See docs/evidence/2026-12-30-integrated-hy41/qwen-clients.tsv. Concurrent equality cannot settle the intermediate numerical check.

30 December. Built and ran the native whole-expert shared-device graph on two XTXs. Both dense ranks use engine weight handles and a single resident set of 128 whole experts per layer. No separate worker allocation. A second stream cost ~9 tokens/s, the single-stream interleaved schedule recovered to within 1 token/s of stock, all 14 choices matched on four arms. See docs/evidence/2026-12-30-integrated-qwen and tools/lab/integrated. Testing draft concurrency and porting a single-queue schedule to Hy4.1 as an early diagnostic. Still open: numerical comparison of intermediate tensors, strict independent table ownership, transfer and GPU fault cases. No production change.

30 December. Built and ran the native whole-expert shared-device graph on two XTXs. Both dense ranks use engine weight handles and a single resident set of 128 whole experts per layer. No separate worker allocation. A second stream cost ~9 tokens/s, the single-stream interleaved schedule recovered to within 1 token/s of stock, all 14 choices matched on four arms. See docs/evidence/2026-12-30-integrated-qwen and tools/lab/integrated. Testing draft concurrency and porting a single-queue schedule to Hy4.1 as an early diagnostic. Still open: numerical comparison of intermediate tensors, strict independent table ownership, transfer and GPU fault cases. No production change.

Three-token drafted concurrent requests at one, four and eight clients give no clear TP2 schedule gain. The unchanged reference itself varied under concurrency, matching 2/2, 3/8 and 2/16 messages across two runs. See docs/evidence/2026-12-30-integrated-hy41/qwen-clients.tsv. Concurrent equality cannot settle the intermediate numerical check.

The engine now transfers all four handle vectors to graph-local tables. Inlined TP2 recovered 139.95 writing versus 124.85 when routed products cross queues. Both matched the 14 texts, each other on 20 short answers and all top-five scores. Same dispatches, 160 fewer recorded events. Physical allocation and promotion stay with the engine. Keep independent allocation and live-fault parity gates open.

## Change Log

- 2026-12-30T21:37:39.493702+00:00 (created-by): Created by agent
- 2026-12-30T22:19:08.614809+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T22:33:12.583863+00:00 (updated-by): Updated: section:notes
- 2026-12-30T22:53:52.411769+00:00 (updated-by): Updated: section:notes
- 2026-12-30T23:23:34.276762+00:00 (updated-by): Updated: section:notes
