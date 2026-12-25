---
id: NCK24
order: 0
plan: run-nemochonk-tp3
state: superseded
created-at: '2026-12-23T14:53:34.675612+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: L
---

# NemoChonk prefill with two pieces and the existing expert reductions

## Description

Overlap the exchange for one part of a prompt with computation on the other. Keep the three-card layout, the shared expert split and the routed projection split. The whole-expert trial failed the rank agreement check in the notes. Its old forecast of 4.5–5.2 seconds for 32K depended on removing a reduction and is withdrawn.

On the experimental 2.12.1 control, cold 32K took 9.10 seconds. A 10% reduction requires saving about 0.91 seconds on that run. Re-establish the baseline on the target engine before judging the change. Decode, verification and unsupported steps retain the serial schedule.

## Steps

1. [x] Native gfx1100 MXFP4 up projection. Repeat the per-operation timing and qualify the corrected kernel.
2. [x] NCK23 measurement 4. All ranks agreed at every measured residual and route site over 64 decode passes.
3. [x] Stop replication after the rank mismatch. Retain both splits and the exact reductions.
4. [ ] Check prefill residuals and routes, measure the overlap bound, then test two pieces in serial and with overlap. Keep the pipeline off by default.
5. [ ] Only after step 4 passes, compare 2,048 and 4,096 rows at equal cache capacity and decide whether to enable auto.

## Detailed Solution & Technical Design

### Scheduling without replication

Keep the order of the existing trunk operations. A shortcut block reads mixer and router inputs from the same incoming streams. Its shared expert reads the post-mixer activation. Its routed expert uses the earlier router input. The split latent projection and shared expert contribute to the pending wide write. Reduce that write exactly once at the next junction, or at the tail. Preserve the existing addition order. No joined message, replicated weights or simultaneous change to router arithmetic is needed for this test.

First record the serial exchange sequence for each block, including conditional gathers inside the quantised expert path, any sparse attention exchange, dense FFN and the final write. Make every cross-card operation a separate stage boundary. Split a fused call only at a boundary the serial path already exposes. An unclassified collective makes the step ineligible. Keep the same rank ownership for a given token's route computation in both pieces. Preserve the route IDs, coefficients and their order, including padding. If the old routing partition cannot be represented by a slice, route the whole batch once from the two saved input spans before either expert body. Charge that barrier to the measured bound. Never substitute per-rank local routing on the strength of the decode check.

Lane 0 runs local work. Lane 1 issues every collective, including the embedding sum, the first junction in enter_streams and the final tail. The all-reduce slot number follows launch order. Disable the nested dual-lane shortcut inside this schedule. rad_lane_join(from, to) waits for everything issued so far on the source lane. After local A, join the prior exchange to compute before handing A to lane 1. Local B can run beside A's transfer because the wait on lane 0 was issued before that transfer. After local B, join A to compute before handing B to lane 1. At the next stage A can run beside B's transfer. Drain both pieces before any full-batch route barrier.

### Legal cuts and memory

Start with a single text sequence in pure prefill. Choose the aligned midpoint from the engine's pipe_rows helper. Both pieces need at least 64 rows. Pass absolute positions and slot IDs, with a local view of row tensors. At each GDP layer A consumes the original start state, including a restored checkpoint. B continues from A's updated convolution and recurrent state. GdpQ::step passes batch->ctx_lens as the initialisation table. Zero means start cold. For a continuation of the same sequence, pass B its own context length equal to the original length plus the cut R. Reusing A's zero would silently restart B. A new sequence in B keeps its original context. For sparse attention, store and select A before B writes, and allow B to see A through its ordinary causal mask. Keep the original request length and offset for rotary and sparse index calculations. Commit the sequence cursor once after the complete step.

Before enabling several sequences, cut at a legal boundary between sequences. Rebase the local row offsets and retain each sequence's own start entry. Use serial execution when no valid boundary exists. Keep mixed decode and prefill, draft verification, image rows, internal checkpoints, streamed KV, calibration, helpers, nonresident experts and inexact wire serial. Derive eligibility from common batch metadata and the intersection of rank capabilities before mutating any state. Log a reason once per fallback kind. Refuse explicit on at startup where a model or layout has no implementation, naming the unsupported setting and the off option. Auto stays off for this architecture until qualification.

Use disjoint row spans for the residual streams, router inputs, normalised inputs, packed codes and scales. Reserve separate live spans for every in-flight send, destination, sorted expert indexes, offsets and latent gather source still consumed by lane 1. Reuse lane-0 computation scratch only after its last reader. Extend arena liveness from the first producer through the final join and charge it before sizing the cache. Do not overlap arena storage with the drafter until both lanes drain. On cancellation or error, finish outstanding collectives in the agreed order, invalidate partial state and release pages only after all ranks have drained. No serial retry after state has advanced.

## Code Samples & Guidance

The recording builder and the overlap estimate use the same whole-lane operations. Each stage ends immediately before a collective. Include the embedding sum, entry junctions and the pending tail in this list. A stage with several exchanges emits each boundary in serial order on lane 1.

    def prefill(batch):
        plan = common_plan_before_state_changes(batch, layout)
        if not plan.eligible:
            return serial_step(batch, plan.reason)
        A, B = plan.pieces
        if B.continues(A):
            B.ctx_lens = [A.ctx_lens[0] + A.rows]
        lane(0)
        for stage in plan.stages:
            if stage.needs_full_route:
                join(1, 0)
                prepare_full_route_inputs()
                lane(1)
                join(0, 1)
                gather_routes_once_in_serial_order()
                lane(0)
                join(1, 0)
            for p in (A, B):
                local_segment(stage, p)
                join(1, 0)
                lane(1)
                join(0, 1)
                exact_boundary(stage, p)
                lane(0)
        finish_local(A)
        join(1, 0)
        finish_local(B)
        readout_head_and_draft_once(batch)

    def simulate_join(source, destination):
        clock[destination] = max(clock[destination], clock[source])

Charge each segment to its lane, including all route barriers. Apply simulate_join at every join above and use the final maximum clock. For an expert block preserve the mixer junction, route gathers, latent reduction and next wide write. A dense block uses its own FFN reduction. A mixer-only block advances directly to its pending write. The two finish calls are local only. Mixed decode and prefill steps stay serial.

## Files

- A separate architecture patch above rad0126 for the schedule and declaration hooks in arch/mistrallarge5/mistrallarge5.cpp.
- Row views in rad_block_gdp.h, rad_block_sdsa.h, rad_block_latent_moe.h and rad_block_wide_resid.h, plus route slicing in arch/common/rad_block_moe_q.h if needed.
- The existing model capability check and serving validation for explicit on, coordinated with RSC49.
- Recording builder and oracle fixtures in tools/tests/patch. Keep production layouts unchanged until step 5.

## Validation

- Build 4255b2b92384ee82ba29d0d526e50244 already passed 120 of 120 split residual comparisons. Repeat the unsplit residual check only if the pin changed. Check gathered routes on cold text at 128, 512 and 2,048 rows. Require zero cross-rank mismatches for each committed residual and each gathered route ID and coefficient, including the last block. Record the first layer and tensor on failure. Do not compare intentionally different partial projections.
- Record local and exchange times for two sequential pieces at 2,048 rows and the unchanged serial control. Simulate the event list with measured stage durations and no contention. Include non-overlappable work and the full-route barrier. Stop before overlap implementation if the optimistic 32K saving is below 10%.
- Without cards, compare rank-by-rank operation order, lengths, offsets, scratch live ranges and whole-lane dependencies. Check empty projections, cancellation at each boundary and each fallback reason. Reject cycles and reads before completion.
- For a fresh prompt with both pieces forced serial, require the final GDP convolution and recurrent states to equal unsplit execution. Repeat with an existing prefix. Then compare real overlap to the forced-serial pieces byte for byte. A split-only difference requires isolating the changed kernel shape and passing NCK07. Any cross-rank drift or overlap-only difference stops the trial.
- Exercise 127, 128, 192, 2,047 and 2,048 rows, restored prefixes, two and four sequences, checkpoints, cancellation, mixed traffic and the final tail. Check the next continuation after resume.
- Run three ABBA blocks on cold 32K, 128K and 250K with planted facts, then decode at 1, 2, 4 and 8 clients. Record overlap on all cards, memory use, resident experts and cache size. Attribute wall time from unprofiled runs only.

## Effort & Risk

Large. The first risks are an extra or missing collective, a read of an overwritten span and an incorrect state restart at the cut. Stop on a rank mismatch, a failed quality or residency check, a decode loss beyond repeat variation, or less than 10% cold 32K improvement against the unchanged split control. Keep the model serial on failure.

## Standards



## Acceptance Criteria

- 32K, 128K and 250K prompts each faster beyond the interval, against the serial split control.
- Decode not slower at 1, 2, 4 or 8 clients.
- One full session of 1,048,576 tokens still fits, with all experts resident.
- Paired quality passes NCK07 on the release build.
- A step that cannot be pipelined runs serially and says why; unsupported `on` is refused at start.

## Notes

2026-12-24, bigcherry-3: written from codex-nck13's cold 32K per-operation timing and the 2.12.1 sources. No card was used. Supersedes the schedules of NCK14.

### XTX prefill projection design

The original 16×128 tile is byte-identical on the one-card screen. At 512 tokens its median falls from 12.61 to 2.52 ms but at 2,048 it moves from 7.40 to 7.43 ms. Reject a blanket switch. Prototype a native gfx1100 row using BF16 WMMA. Read packed E2M1 directly and widen each pair once into a workgroup lookup table. Each wave computes a 16×16 tile. Keep the 128-wide scale grouping and round the limited activation and its square as in the current operation. Unchanged input order, row pitches, pointer tables and no-zero-tail policy are required. Keep existing dispatch outside measured prefill geometry.

    for each expert-aligned row tile and 128-column stripe
        map sorted rows to token IDs and skip padded jobs
        for each 128-channel group
            test whether the four scales fold exactly for this column group
            for each 32-channel pair of WMMA fragments
                accumulate with matching activation and weight scale order
        write positive BF16 through LDS and quantize groups of 32 to E4M3

Screen the ABI inputs at the dispatch boundary, 128, 256, 512, 1,024 and 2,048 tokens. Compare live output bytes and scale bits including tails, pointer and strided storage, narrow and broad exponent ranges. Stop on mismatch, scratch or a slower served shape. Then run a stock-power engine comparison at 1/4/8 streams, 32K/128K cold and paired BF16. The initial native loop differed by two bytes at 128 tokens. A 128-wide accumulation improved agreement but still diverged for larger batches. These attempts are excluded.

### Native projection screen

The first wide tile retained 17 differing bytes at 2,048 tokens after matching the scale grouping. Pairing channels in each 16-wide fragment as 0–3, 8–11, 4–7, 12–15 restored identical output and scale bytes on both strided and pointer fixtures. Build c47fd1f4883e1c49d495c5eed25ff0da against 3403324d68d65af08967747185a86a52 changed no existing gfx1100 device function. The 32K profile records 1.015/0.889/0.341 s for the up projection against 3.422/3.107/0.340 s. The 16-document paired check passes. See [the gate projection evidence](../../../evidence/2026-12-23-nck24-gate/README.md).

Complete three ABBA blocks at stock power, with 250K retrieval and 1/4/8-client decode. No prefill schedule changes before the rank digest. The common collective component still costs 4.44 s under synchronized profiling.

### Corrected build qualification

Review required cohort-relative indexing and the same clamp before E4M3 packing as the original quantizer. Build 4255b2b92384ee82ba29d0d526e50244 passed 42 plugin comparisons, including odd expert counts, nonzero first offsets and E8M0 codes 0 and 255. The BF16 paired result repeated exactly. Three ABBA blocks reduced cold time by 22.3%, 21.3% and 21.8% at 32K, 128K and 250K. All twelve 250K requests retrieved all three codes. Greedy throughput rose from 188/372/483 to 192/422/571 tokens/s at 1/4/8 clients. The intervals for step time include zero. The [measurements](../../../evidence/2026-12-23-nck24-gate/README.md) distinguish the original screen, the 64-pass digest and the corrected build. No change to cache size or the service default.

### Step 3 stopped at the rank comparison

Build 4255b2b92384ee82ba29d0d526e50244, private architecture plugins, exact TP3 wire, 164/164/184 experts, eight sessions, 262,144 BF16 tokens shared, adaptive depth three. The probe hashed each rank's live BF16 residual after the next junction flushed the pending write, including the tail. It also hashed the quantized latent codes immediately before the routed output projection, the routed projection result, and the shared expert result. Each request used an uncached synthetic prompt of length T with token 629 followed by 1000 + 17j + T for j starting at zero, and one greedy output token.

| T | Split residual mismatches / 40 | Whole residual mismatches / 40 | First differing latent codes, layer | First differing whole shared output, layer | First differing residual, block |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 37 | 5 | 7 | 3 |
| 512 | 0 | 36 | 7 | 9 | 4 |
| 2,048 | 0 | 37 | 5 | 7 | 3 |

Both XTXs agreed on every whole-mode probe. In that mode the R9700 first differed at the latent codes and routed output in the same layer, while the shared result there still matched. The shared result diverged later in 80 of 84 comparisons. The split control also had latent code differences (56/84), but its partial projections combine by an exact reduction and all 120 residuals agreed. Partial outputs before that reduction are expected to differ.

Making the shared expert whole also disabled the column split of the routed output projection. This trial therefore cannot attribute drift to shared arithmetic alone. Keep the split and its reduction. Before revisiting replication, isolate the latent normalization and quantization on identical inputs, then require identical residuals with the proposed reduction removed. The 64-pass decode check does not certify prefill. A contiguous row alias could cover the shared up projection, but a column slice of the down projection cannot use the same alias.

### Step 4 prefill screen, 2026-12-24

Build `1091e75649c0236e09e6569ee2dfc1fa`, TP3 164/164/184, exact wire, 262,144 shared BF16 cache tokens and eight slots. A private architecture probe compared the live BF16 residual after the pending write, the sorted-input router IDs and the F32 coefficients before expert issue across all three ranks. Each request started with token 629, then 1000 + 17j + T for j from zero through T−2, and requested one greedy token. The second set added the zero-based request ordinal to each generated input ID. All prompts were cold.

| Input rows | Residuals equal | ID arrays equal | Coefficient arrays equal |
|---|---:|---:|---:|
| 128 and 512 | 80/80 | 56/56 | 0/56 |
| 2,048 | 40/40 | 28/28 | 28/28 |
| 1,024 twice and 2,048 again | 120/120 | 84/84 | 84/84 |

The XTX pair always agreed. The R9700 differed on the locally computed weights at 128 and 512. GlmRouter::step_rows uses a minimum of max(kRowSplitMin, 64 × world), here 1,024, and rejects a nonzero first or output offset. Below it there is no gather to share the coefficients. The test identifies the path where the disagreement occurs. It does not isolate the floating-point operation responsible. Keep those sizes serial. Limit the first trial to 2,048 → 1,024 + 1,024 on one sequence, route the full step once and slice its gathered results. The two standalone 1,024 tests establish rank agreement only. A true continuation still needs the GDP and split-versus-unsplit checks.

**Measured inputs to the bound.** Run the same 32,768 cold tokens with a 2,048 and a 1,024 batch limit, one output token, adaptive MTP3 and per-operation timing. After 629, use 1000 + ((317j + 32768) mod 30000). The two profiled requests took 9,528.9 and 10,083.8 ms over 16 and 32 dispatches. No expert promotions, demotions or staging on any rank.

Read each rank's final cumulative device times in declaration order, grouping local work up to each collective. The three trunk lists matched in kind and count at 101 reductions and 56 route gathers. Model each exchange with the minimum elapsed across ranks to discount early arrivals. Synchronise the three communication clocks at each exchange. For the control wait for every exchange before the next local stage. For the trial divide the measured 1,024 totals equally between A and B and apply both whole-lane joins above. At the 56 route boundaries drain both pieces and use the original 2,048 local segment and gather once. Charge 135.9 ms of readout and draft work serially in both models. Carry the 717.0 ms gap between the control model and its measured duration unchanged.

| Cold 32K | Modelled work, ms | Including residual overhead, ms |
|---|---:|---:|
| Serial | 8,811.9 | 9,528.9 |
| Optimistic overlap | 7,053.6 | 7,770.6 |

The **18.45% optimistic saving** clears the 10% screen. It assumes balanced halves, the declared stage order and no contention. It is not a measured speedup. Next validate the recording builder and serial split, including every collective and the second piece's warm start. Keep mixed steps serial. No production change.

### Review of the bound, 2026-12-24 (AEDT)

bigcherry-3 repeated the simulation from the two profiles and got the same 18.45%. The joins are those of the design: each piece waits for the exchange before it, both pieces drain at all 56 route gathers, and ranks meet at every exchange. The second pass adds no hidden overhead: the time the model does not explain is 717 ms with 16 dispatches and 721 ms with 32.

**18.45% is the best case.** It takes the exchange as fast beside compute as alone. The result depends mostly on that:

| Exchange time | Local work | Saving |
|---|---|---:|
| as measured alone | as measured alone | 18.5% |
| as measured alone | 10% slower | 15.7% |
| 19% slower | as measured alone | 10.0% |
| 25% slower | as measured alone | 7.1% |
| 25% slower | 10% slower | 4.7% |
| 40% slower | as measured alone | 0% |

Slower exchanges are likely. An exchange beside compute uses the narrow `overlap` form of the kernel, and the profiles timed the full-width form. On Glimmer with two cards, the widest GEMM also ran 16 to 31% slower beside an exchange (GLM10).

The idea itself works on these three cards. Glimmer's two-piece prefill raised 32K from about 1,760 to 2,190 tokens a second, a fifth less time. At 128K it gained only 4 to 7%, so 32K alone does not decide.

**Decision: go, in two parts.**

1. Now: the recording builder and the two pieces run serially, with every check listed under Validation. This is needed in any case and overlaps nothing.
2. Before the overlap code: in that serial build, select the `overlap` form for every exchange that would run on lane 1, and profile cold 32K again. Put those exchange times into the same simulation, with local work 10% slower. Go on only if the saving is still at least 10%, which allows exchanges about 13% slower than today's. Otherwise stop, or first find a faster narrow exchange.

Judge the finished overlap by unprofiled wall time. The unprofiled control takes about 9.1 s at 32K, so 10% is 0.91 s.

### Serial split result and next step, 2026-12-24 (AEDT)

codex-nck13 ran one 2,048-row step as two serial pieces of 1,024. Every comparison was equal: 192 recurrent and 192 convolution states, 240 residuals, and all route IDs and weights between the cards, including a warm second step. The simulation with the times of that run saves 11.5 to 11.9% with local work 10% slower. bigcherry-3 repeated the calculation.

**This does not clear the gate above.** The run asked for the narrow exchange with `overlap=1`, but no exact exchange for three cards has an `overlap` form. The parameter is ignored and the wide kernel ran, up to 24 blocks of 1,024 threads. The gate assumed a form that does not exist. The exchanges took 8.7% longer in this run for a reason not yet known.

| Local work beside the exchange | Saving, exchange times of this run |
|---|---:|
| as measured alone | 14.2% |
| 10% slower | 11.5% |
| 20% slower | 8.6% |
| 30% slower | 5.6% |

**Try the existing exchange setting first.** The three-card 27B layouts pin a narrow, pipelined exchange (rad0032 and rad0033):

    tune-pin: "all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1"

The NemoChonk layout has no pin. The setting is designed to give the same bits. On the 27B it shortened the time to first token by 24 to 27% at 2,048 tokens. Exchanges are 4.6 s of the 9.5 s profiled 32K here, so an exchange 25% faster would take about 12% off without new code. That is a projection.

1. Unprofiled ABBA on the normal build, no pin against the pin with `ts_pieces` 4 and 8: cold 32K and 128K, decode at 1, 4 and 8 clients, equal greedy output. Add the winner to the layout.
2. Profile the serial split with the winner.
3. Time the largest local kernels beside that exchange on lane 1, on an XTX and on the R9700.
4. Repeat the simulation against the pinned serial run with the measured slowdown. Write the overlap code only if it still saves 10%. With an exchange 25% faster it would add about 12.6% at 10% slower local work and 8.8% at 20%.

### Overlap parked, 2026-12-24 (AEDT)

codex-nck13 ran the steps above. The exchange setting with four pieces took 15.6% off cold 32K and 15.9% off cold 128K, with no mean decode rate below the default. It ships first. The overlap is **parked, not closed**.

| Result with the setting | Value |
|---|---:|
| Cold 32K, profiled, whole step / two serial pieces | 8,307 / 9,198 ms |
| Overlap, no slowdown beside the exchange | saves 15.9% |
| Overlap, measured slowdown (XTX 1.13 and 1.19, R9700 2.13) | saves 4.5% |

bigcherry-3 repeated the projection and read the probe's per-kernel times without its first four steps. The slowdown is not general contention. It has three separate causes:

| Card | Extra time a step | Where it comes from |
|---|---:|---|
| XTX | 38 and 54 ms | about two thirds is one kernel, `gdp_chunk`, which takes twice as long; the other kernels lose 5 to 10% |
| R9700 | 165 ms | 47 ms lies between kernels, where the probe's own timer packets sit; a normal run has none |
| R9700 | (part of the same) | 52 ms is a fixed 330 to 440 us, nearly always on the first kernel of a segment (`wres_write`, `gemm_nt_q`), whatever its length |
| R9700 | (part of the same) | 66 ms is a median of 35 us a launch, on short and long kernels alike |

So the R9700 figure is an upper estimate. Its extra time is mostly a fixed delay a launch, not slower arithmetic. The cause of the delays is not known. Switching between the two queues and waiting for the exchange's writes to host memory both fit.

| Case, projected from the same run | Saving at cold 32K |
|---|---:|
| R9700 without the time between kernels (1.83) | 6.5% |
| the same, and no first-kernel delay (1.47) | 8.7% |
| the same, and `gdp_chunk` not slowed on the XTXs | 11.6% |

**What would revive it**, in this order:

1. Repeat the probe with one timer a segment and none a kernel. This shows the real R9700 slowdown. It needs one short lease.
2. In the same lease, replace the exchange on lane 1 by a kernel that only waits, with no transfer. If the delays stay, the cause is the second queue. If they go, it is the traffic to host memory.
3. Remove the cause found, for example with fewer or chained launches on the R9700, or by starting the exchange after the first kernel of a segment.
4. Find why `gdp_chunk` takes twice as long beside the exchange. A fix helps both XTXs.
5. Cut the cost of splitting: two pieces of 1,024 rows need 14 to 18% more local time than one of 2,048, and 9% more exchange time.

Write the overlap code when a repeated projection saves 10% again. A faster single-queue exchange (GLM14) reduces what is left to gain, so project against the exchange in use at that time.

### Four-piece exchange, 2026-12-24

[Six starts and the combined launcher check](../../../evidence/2026-12-24-nck24-exchange/README.md) support pinning the existing exact three-rank exchange at four blocks, 256 threads and four pieces with fuse, once and duplex enabled. Cold 32K and 128K times fell 15.6% and 15.9%. The six mean rates at 1/4/8 clients and temperatures 0/1 held or rose. Solo greedy matched, including the fixed-depth 2K and 32K controls. Concurrent adaptive replies varied even across default repeats. With the restored shared budget and resumable host cache, bc-serve reported all experts resident, 8.039 seconds cold at 32K and 0.524 seconds for an immediate return.

2026-12-25, superseded. Prompts got faster another way: the four-piece exchange ships in nemochonk-tp3-xtx, with 32K 15.6 % and 128K 15.9 % faster (docs/evidence/2026-12-24-nck24-exchange), and the native up projection shipped. The two-piece pipeline failed its bound and was not built; the notes above say what would revive it. 250K prompts were not measured here.

## Change Log

- 2026-12-23T14:53:34.675612+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T14:54:55.901667+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-23T15:12:54.547910+00:00 (updated-by): Updated: section:notes
- 2026-12-23T16:12:36.892807+00:00 (updated-by): Updated: section:notes
- 2026-12-23T16:18:45.529345+00:00 (updated-by): Updated: section:code_samples
- 2026-12-23T18:52:13.809541+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-23T20:26:12.726768+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:11:48.593837+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria

## Reviews

- RV9875
- 2026-12-24T08:14:55.727542+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-24T08:31:19.274619+00:00 (updated-by): Updated: section:notes
- 2026-12-24T10:43:24.475409+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:10.946542+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.943206+00:00 (state-transition): State: pending → superseded
