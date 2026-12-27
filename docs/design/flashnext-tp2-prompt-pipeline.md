# Flash-Next prompt overlap on two XTX cards

[RSC56 P5](../planning/completed/run-serving-configuration/RSC56.md), Radiance 2.13.0. Replay first. This proposal revises the separate copy queues proposed in section 14. Keep the existing worker streams and buffers. No engine or protocol changes until the replay meets both performance targets.

## Where the pair waits

In `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `step_pipelined` calls `l.mlp.pass` on lane 0 before joining lane 1 and submitting the MoE reduction. The wait inside that pass can prevent publication of the next piece. After P2 the pair spends about 9.1 ms computing, 3.6 ms exchanging and 2.4 ms waiting per layer of 2,048 rows. An R9700 request takes about 4.7 ms. These intervals can overlap.

The proposed order gives the pair useful work during the wait. Prepare each piece by writing the mixer result, reading the expert input, routing and sorting. Publish both requests before running either local expert pass. Merge each result in slot order before its reduction.

```text
current     prep0 send0 local0 wait0 merge0 | prep1 send1 local1 wait1 merge1
proposed    prep0 send0 | prep1 send1 | local0 local1
            wait0 merge0 exchange0 | wait1 merge1 exchange1
```

Issue each exchange on the existing exchange lane. Overlap piece 0's exchange and subsequent independent work with piece 1 where dependencies allow. Preserve causal order for attention, residuals, KV writes and recurrent state. With 2,048 rows per piece, prep1 and both local passes occupy roughly 2 + 5.2 ms after send0. Two serial R9700 requests take 9.34 ms. The remaining time could be covered by merge0, exchange0 and the next residual write and read. The estimated 0.3 ms exposed wait per piece is a hypothesis to test.

## Payload ownership

Use `consumer = (layer + piece) % ranks` on both ranks for eligible two-piece steps. Decode, verification, mixed steps and serial prefill use piece 0 and retain the current consumer. The helper slot is `slot_of(helper, consumer, ranks)`. Each consumer has its own activation area shared by its helpers, each slot has its own routes and result, and each consumer has a combine plane. Each XTX merges one piece. Preserve the within-piece order of contributions. Check intermediate bytes because changing the consumer can change floating-point addition order.

Carry the piece number explicitly in the request. Revise the shared layout once. Change every producer and validator of `consumer_of` together, including engine ops, route ownership, helper validation, combine, tracing and replay. Reject a mismatched revision or consumer before enqueue. Do not infer the piece from sequence parity. Piece 1 of layer L and piece 0 of L+1 use the same consumer. Reuse its activation area only after all helpers have finished reading it, and its result and combine state only after matching consumption. Retain sequence, generation and epoch checks.

Each lane already has a thread, stream, buffers and executor. Include its completion sync and the full `combine_step` mutex interval. A second sum waits for the first to release the lock. Before engine work, replay recorded pairs on the two existing helper lanes to measure contention for simultaneous copies and compute. Include the serial fallback in the model if no overlap is demonstrated. Consider separate helper copy queues only in a later design if the completed implementation still exposes more than 0.5 ms per layer of R9700 wait.

## Memory and placement before timing

In `rad_block_moe_q.h` the two outstanding passes need disjoint `sorted`, `edn`, `eoff` and `ecnt` ranges. They currently share scratch without a row offset. Keep each range live through its last reader. At 2,048 rows the additional `edn` alone is 2,048 × 10 × 2,560 × 2 bytes, or 100 MiB per XTX, about 85 experts. Price 50 MiB for 1,024 rows before alignment and the other arrays.

Obtain startup plans without prompts, after P2, for the current 2,048-row limit and a 4,096-row limit with 2,048-row passes. Record work bytes per card, expert counts by owner, host spill and KV capacity. Add only scratch absent from the plan. A larger step may take another 1.7 GiB per XTX, about 14% of 12.3 GiB of expert weights. Reprice the actual displaced expert IDs against both texts, including routes transferred to the RX 6900 XT. Reject a new spill or reduced context. If exact placement is unavailable, report bounds and withhold a build decision.

The 2 × 1,024 alternative keeps the 2,048-row step limit. Measure the smaller local expert kernels and the 6900 XT's per-request cost (about 2 ms fixed). Include the R9700 expert work rising from 2.35 to 3.14 ms per 2,048 rows. The earlier split test priced this increase without the independent local work available here.

## Replay instructions

Use the comparison text and the P1 text that loads the slower helper. Keep P2, power, KV budget, interleave, drafts and other tuning fixed. Record the revision and any P4 changes. Run these stages in order. Stop after any stage if no candidate can meet both targets.

1. Compare startup plans without prompts. If 4,096 rows introduces a spill or reduces context, drop the entire 4,096-row column.
2. Replay recorded request pairs on the two existing helper lanes for the remaining sizes. Measure whether the R9700 overlaps the requests and price any serialization.
3. Collect traces only for the remaining cells. Replay each on both texts alongside the best measured serial control and flashnext-4gpu on the same text.

| Schedule | Step of 2,048 | Step of 4,096 |
|---|---|---|
| Serial, one complete pass at a time | 2 × 1,024 | 2 × 2,048 |
| Exchange overlap only, original publication dependency | 2 × 1,024 | 2 × 2,048 |
| Exchange overlap plus early sends and late merges | 2 × 1,024 | 2 × 2,048 |

Align host and device events on matching requests and completions. Trace each rank, layer, piece and helper. Include route readiness, publication, copy, compute, chunk visibility, combine, consumption, exchanges and residual writes. Use measured simultaneous durations and charge shared links, queue contention, lost fusions, fill, partial tails and drain. Preserve arrivals and scheduler boundaries. The observed 13–19% slowdown during exchange is a sensitivity range until measured on this build.

```text
for each operation in dependency order, respecting per-stream issue order:
    start = max(finish of dependencies, availability of every required resource)
    end = start + measured cost at this shape, placement and concurrency
    reserve each resource through its release event
    release shared activation storage after the last helper read
    release combine lock after the whole combine step
finish step at last consumer including final copy
normalized ms = 2048 * sum(step wall ms - non-layer ms) / sum(actual prompt rows)
ms per layer = normalized ms / measured layer count
```

Use a consistent timing boundary for controls and replay. Report whole-prompt throughput from total wall time including non-layer work. Separate non-layer time before computing the layer comparison.

Require absolute wall-time error of **at most 3% on each measured control**. Judge both targets at the unfavourable end of the error range, using the candidate’s higher latency and lower throughput. If any control misses the limit, timestamps are missing or uncertainty spans a decision threshold, report the replay as inconclusive and stop before implementation.

Report per cell the moved experts, exposed waits by helper, exchange time hidden, ms per layer per 2,048 rows, total tok/s and spread. Include cold 32K and 128K, resumed turns and a long prompt joining four replies.

**Stop before code** unless 70% of the exchange accounts for at least 10% of best serial time and the same candidate satisfies both conditions after placement and contention costs.

- Comparison text at most 11.4 ms per layer per 2,048 rows, roughly 3,740 tok/s against the four-card reference of 12.0 ms and 3,560 tok/s.
- P1 text faster than flashnext-4gpu beyond repeat spread. Repeat the historical 12.6 ms and 3,380 tok/s control because the host was busy.

The preliminary ranges of 11.8–14.3 ms with exchange overlap alone and 10.6–12.2 ms with early sends exclude displaced experts. Neither establishes a win. If the replay passes, propose one patch under one setting for both changes.

## Engine constraints after replay

Limit the experiment to the Qwen4 expert plugin, two engine ranks, explicit `pipelined-prefill: on` and an eligible span. Keep auto, off and other models unchanged. Carry the decision in the declaration geometry, including shape probes. Derive the protected row count from the largest admitted decode and verify shape including drafts, capped at max_tok. Use the existing wide-row calculation where equivalent. Reject a candidate with no wider eligible shape.

Use that one bound at declaration and dispatch in `rad_linear.h`, `rad_block_hc.h` and the plugin. Cover embedding, first norm, residual write, gather, preceding block and each attention, delta and MoE exchange. A helper adds its rows before the MoE reduction. Preserve exactly one reduction per required row and block. Check partial tails against the full step decision. When the serial path uses unfused wide rows it must still issue their reductions.

Retain upstream `pipelined()` guards, calibration, PID token gating, debug mode, embedding availability, every layer's `issues_ar`, and the existing joins for PLE, KV and delta-state updates. For the first experiment admit only pure prompt steps. Keep mixed and verification work serial. Preserve the existing report of why a requested pipeline cannot run. Count actual pipeline entries separately from declaration eligibility.

## Tests and decision after implementation

- Exercise a late second route, slow reads, delayed combine, stale marks, a missing helper, sequence exhaustion, stop and faults after each enqueue. On fault close admission, wake dependants and drain both lanes before reuse. Retire combines and borrowed weights before a placement or epoch change. Verify no double counts, early release or deadlock.
- Test the protected row bound and either side, a single piece, one row into the second piece, two full pieces and partial tails. Include a layer with no remote experts. Check exchange counts per rank, operation, row and layer. Auto and off keep their original graphs.
- Verify serial and pipelined intermediate rows, helper rows and greedy output byte for byte. Check resumed KV and long retrieval. Trace actual early publication, local compute during remote work and exchange overlap. Separate a real overlap from a faster launch.
- Compare unprofiled matched ABBA runs against the best serial arm and the four-card control on both texts. Report prompt wall time, first token, longest and p95 gap, aggregate tok/s, decode ms/step and draft acceptance at 1, 4 and 8 clients. Prioritize four clients, require throughput to rise from four to eight and reject decode loss at any load. Require gains beyond repeated control spread with no loss on cold or resumed turns.
