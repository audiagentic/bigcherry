# Flash-Next prompt overlap on two XTX cards

[RSC56 P5](../planning/active/run-serving-configuration/RSC56.md) design for review, Radiance 2.13.0. The first experiment is a replay. Leave production settings and the mailbox protocol unchanged until the replay justifies a change.

## Two separate opportunities

1. Run one piece's exchange alongside work on the next piece. Use the existing two engine lanes. This can pay even when every helper request is serial.
2. Stage the next helper request while its predecessor computes and return the previous result while the next computes. This requires an early independent producer and storage for two requests. Measure the additional saving over the first experiment alone.

The unit of work is a complete MoE pass for one prompt piece. Two pieces of 2,048 rows in a 4,096-row step are the first test. Never divide a 2,048-row helper call into two 1,024-row calls. Section 14 measured 2.35 ms of expert work for the former and 3.14 ms for the latter.

### What must change for the second opportunity

In upstream `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `step_pipelined` issues the next mixer reduction, calls `l.mlp.pass` on lane 0, joins lane 1 and then submits this piece's MoE reduction on lane 1. A helper merge inside the first pass can keep the next route publication behind that merge. Two pieces in an engine step do not establish two outstanding requests.

On the worker side, `worker_lanes.h` runs combine and synchronises the large lane before handling the next sequence. `native_helper_executor.h::enqueue` puts input copies and compute on one stream. `moe_remote_gpu.h::enqueue_native` consumes the executor's result directly in `lane_native_rows`. A second stream alone would race the next use of that result.

The request ring in `kernel-shared/mailbox/moe_remote_shm.h` indexes descriptors by sequence. Its routes are allocated per slot, activations per rank, and result planes per slot or consumer. Inspect the actual offsets and lifetimes before allowing a second publication. Ring depth does not establish payload independence.

## Disprove it first

Replay the P1 traces and the best measured serial configuration including whole-step passes. Keep the same placement, route counts, cache, interleave, power and text. Separate results before and after any P2 or P4 change. Include the held-out text that loads the slower helper. Align host and device timestamps at the same request and completion boundaries. Reject profiles whose reconstruction misses measured wall time by more than 10%.

Trace each layer, piece, engine rank and helper separately. Capture route-ready, publication, input copied, local and remote expert start/end, chunk visibility, combine, consumption, both exchanges and residual writes. The earliest second publication is the latest of its own route-ready event, the previous payload release and the producer lane becoming free. Withhold a speculative improvement when a required timestamp is missing.

```text
schedule(node):
    start = max(resource_free[node.queue], finish of each prerequisite)
    finish = start + measured_duration(node, simultaneous work)
    resource_free[node.queue] = finish

for each step in recorded order:
    preserve KV order, decode arrivals and scheduler boundaries
    schedule ready operations in producer order on each queue
    charge exchange and compute contention on both ranks
    charge each helper's link and copy engines according to measured concurrency
    retire step at last consumer, including waits and final output copy
```

Compare serial, engine lanes alone, then engine lanes with helper queues. For the last case replay both today's publication dependency and an early publication. A helper's ideal completion times for piece i are

```text
in[i]  = max(published[i], in[i-1], input_released[i-2]) + copy_in[i]
gpu[i] = max(in[i], gpu[i-1], output_released[i-2]) + expert[i]
out[i] = max(gpu[i], out[i-1]) + copy_out[i]
```

Start empty. Include route preparation before publication and combine after chunk marks. Serialize opposite transfer directions when the measured link requires it. For the R9700 section 14 means (0.80, 2.35, 1.52 ms), two immediately available requests finish in 7.02 ms versus 9.34 ms serial, at most 2.32 ms saved per pair. If the second publication waits until 4.67 ms the saving is zero. This is a bound for one helper, never an additive saving on the step. An XTX waiting for another helper may see none of it.

Require the section 6 bound (70% of exchange at least 10% of best serial time). Include the measured price of replacing fused writes, the loss of whole-step expert work, pipeline fill and drain, and contention. Sweep the observed 13–19% slowdown as a sensitivity check until measured on this build. Report predicted wall time and throughput for cold 32K and 128K, resumed prompts and a long prompt joining four active replies. Include decode steps at 1, 4 and 8 clients. Drop each change whose predicted benefit is within repeated control spread. If helper overlap only wins with earlier publication, require the independent route and buffer proof below before implementing that part.

## Engine change

Limit the experiment to the Qwen4 expert plugin, two engine ranks, explicit `pipelined-prefill: on` and an eligible span. Keep auto, off and other models unchanged. Carry the decision in the declaration geometry, including shape probes. Derive the protected row count from the largest admitted decode and verify shape including drafts, capped at max_tok. Use the existing wide-row calculation where equivalent. Reject a candidate with no wider eligible shape.

Use that one bound at declaration and dispatch in `rad_linear.h`, `rad_block_hc.h` and the plugin. Cover embedding, first norm, residual write, gather, preceding block and each attention, delta and MoE exchange. A helper adds its rows before the MoE reduction. Preserve exactly one reduction per required row and block. Check partial tails against the full step decision. When the serial path uses unfused wide rows it must still issue their reductions.

Retain upstream `pipelined()` guards, calibration, PID token gating, debug mode, embedding availability, every layer's `issues_ar`, and the existing joins for PLE, KV and delta-state updates. For the first experiment admit only pure prompt steps. Keep mixed and verification work serial. Preserve the existing report of why a requested pipeline cannot run. Count actual pipeline entries separately from declaration eligibility.

## Helper change, only after the replay

Before coding, prove piece B can reach route-ready without A's merged result. If needed, separate preparation and publication from the wait and gather in the existing MoE pass. Run B's independent pre-expert work after its mixer reduction. Retain A's local contribution, route map and residual until its merge. Enqueue the merge only after the helper and local rows are ready. Keep the order of reductions identical on both ranks. Draw the wait edges first. Reject any schedule where B's publication depends on A's completion on the same occupied queue.

Use one input queue and one output queue alongside the existing large compute lane. Use native stream/event primitives for the native executor. Leave small lanes and prequeue alone. In each large lane reserve two banks indexed by request sequence, with the existing epoch and generation identity retained. A bank cannot be reused on parity alone.

| Owner | Release condition |
|---|---|
| Engine route and activation payload | All addressed helpers have consumed the input or completed a private copy |
| Worker input including ids, weights, activation and scales | Compute has finished reading this bank |
| Worker result, row mask, count sample and chunk counters | Last output kernel and sample copy have retired |
| Host result, chunk marks and combine state | Every consumer acknowledged the matching sequence and generation |

If the current payloads alias, give the two requests distinct storage or delay reuse to the release event. If that delay erases the gain, stop. Any shared layout change requires a coordinated engine/worker layout revision and review before enabling it. Never reinterpret a live segment.

```text
accept(q):
    validate all routes, row bounds, owner, bank and epoch before enqueue
    input stream copies q into free bank and records input_ready[q]
    compute waits input_ready[q], runs one native pass, snapshots counts once
    retain the actual result until output completes, or copy to private storage
    output waits compute_done[q], writes rows, publishes each complete chunk
    publish done for q only after the last write with existing visibility rules
    combine consumes only the matching generation, then consumers release q
```

Keep shared executor scratch serial. If staging requires a device copy into bound executor buffers, measure and charge it. Split submission from ordered completion in the worker so blocking combine or timing collection cannot prevent B's copy. Preserve per-request stats and the existing final completion contract. On fault close admission and wake dependants before draining. On stop or placement change retire all three queues, outstanding combines and borrowed weight references before acknowledging drain. Never recycle a failed generation or wrap sequence zero.

Use one checked sizing helper in `worker_footprint.h` and the allocator for every open large lane. Add the second input, mask, output, counters, publish limit and any duplicated executor bindings at actual aligned capacities. Count each allocation once. Add pinned host payloads and extra stream costs to their respective budgets. The section 14 estimate of 16 MB is not an allocation rule. Compare computed bytes with allocations at maximum rows on each helper. If the extra memory changes expert residency, include its cost and reject a new spill.

## Verification and decision

- CPU replay first. Exercise late B, slow output, stale marks, late consumers, simultaneous stop, fault after each enqueue, epoch change, exhausted sequence space and a missing helper. Check no early publication, overwrite, deadlock or double count.
- Graph checks at the protected row bound and either side, one piece, one piece plus a row, two full pieces and a partial tail. Count exchanges by rank, layer, operation and row. Include a layer without remote experts. Compare auto and off graphs with the original.
- On leased cards compare matched inputs and intermediate rows with the serial reference. Require identical helper rows and greedy outputs, correct resumed KV and successful long retrieval. Trace one run to prove B's input overlaps A's expert work and the previous write overlaps compute. A shorter aggregate time alone does not prove either overlap.
- Time unprofiled matched ABBA pairs against the best serial arm and against engine-only overlap. Repeat both texts. Report total tok/s, prompt wall time, first token, longest gap, p95 gap, decode ms/step and acceptance at 1, 4 and 8 sessions. Compare with the four-card control separately. Prioritize four sessions and require total throughput to rise through eight. Keep only gains beyond control spread with no regression on decode, cold or resumed turns. The projected 3,700–4,050 tok/s is a hypothesis.
