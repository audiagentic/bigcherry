---
id: NCK24
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-23T14:53:34.675612+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: L
---

# NemoChonk prefill: replicate the shared expert, then overlap exchanges with a two-piece pipeline

## Description

`pipelined-prefill` is accepted for every model, but only Glimmer and the 27B read it. This item designs it for NemoChonk, together with a smaller step that should come first.

A cold 32K prompt takes about 12 s. Per step of up to 2,048 rows, averaged over 27 steps:

| Part | ms | Share |
|---|---:|---:|
| Slowest card's computing | 262 | 59% |
| of it the XTX expert up projection | 127 | 29% |
| Exchange between cards | 180 | 41% |

The R9700 is busy for only 72 of the 442 ms.

Expected 32K time by model:

| State | Step, ms | 32K prompt |
|---|---:|---:|
| Today | 442 | 12 s |
| XTX up projection five times faster (codex-nck13) | 331 | 9 s |
| and the shared expert whole on every card | 281 | 7.6 s |
| and mixer and experts in one message (NCK23's order) | 271 | 7.4 s |
| and two overlapping pieces | 166 to 191 | 4.5 to 5.2 s |

The last row assumes 0 to 15% loss from running two things at once. The kernel factor of five is an assumption. The order of the steps is not sensitive to it.

## Steps

1. [x] Native gfx1100 MXFP4 up projection. Repeat the per-operation timing and qualify the corrected kernel.
2. [x] NCK23 measurement 4. All ranks agreed at every measured residual and route site over 64 decode passes.
3. [ ] Shared expert whole on every card for prefill. One PR.
4. [ ] Two-piece pipeline on top. One PR, off by default.
5. [ ] Compare 2,048 and 4,096 rows a step, then set the shipped value.

## Detailed Solution & Technical Design

### Why the first overlap trial gained nothing

NCK14 overlapped one exchange with half of the GDP output projection. That projection is 2.3 of 442 ms, so there was almost nothing to hide the exchange behind. The other trial used the shared expert, 8.6 ms. This design puts a whole half-step of computing beside each exchange.

### Step 3: the shared expert whole on every card

Today the shared expert is split 1536/1536/1024 and its 3072-wide result is summed over the cards: 2.3 ms for each of 28 blocks, 63 ms a step. Computing all 4,096 rows on every card costs about 14 ms more on an XTX and needs no exchange. Expected 11% today and 15% after the kernel fix.

For decode it is slower (4.5% with one client), so decode keeps the split. Both forms are declared:

- Weights: whole on each rank, 0.66 GiB, beside the split copy. If a row or column span of the whole weight can be used as an operand, one copy serves both and the extra is 0.41 GiB on an XTX and 0.49 GiB on the R9700. Check this first.
- Memory: at 1,048,576 tokens the R9700 has 2.3 GiB free and each XTX 5.8, so it fits. It is charged as fixed weight, before experts and cache are sized. If a card cannot hold it with all experts resident, the whole form is not declared and the split form serves both.
- Choice per step: whole when the step has at least `pipelined-prefill-min-rows` rows, else split. All ranks use the batch's row count.

Condition: the result is no longer summed, so every card must compute the same bytes. The latent projections, the router and the residual writes already rely on this. NCK23 measurement 4 checks them; repeat it with the shared expert included. If the shared expert differs between gfx1100 and gfx1201, stop: the streams would drift apart.

### Step 4: two pieces

The rows of a step are cut in two at R, a multiple of 64 (`pipe_rows`, as in Glimmer). Lane 0 computes one piece while lane 1 exchanges the other.

    lane 0:  body(b, A)        | body(b, B)         | body(b+1, A) ...
    lane 1:  exchange(b-1, B)  | exchange(b, A)     | exchange(b, B) ...

    body(b, p):      finish block b-1 for p, then the mixer and the experts of block b
    exchange(b, p):  joined sum of mixer and latent, residual write, FFN read

What keeps the order right:

| State | Rule |
|---|---|
| GDP state and convolution | A before B at each layer, both on lane 0. B continues from A's state, so B must not start cold: pass no start table for B (the kernel then treats the state as warm). A keeps the batch's table |
| Sparse cache and index | A stores before B selects. B may read A's rows |
| Positions, slot mapping | Offset by R. Sequence bounds stay absolute: {0, R} and {R, T} |
| Residual streams | Rows of A and B are disjoint; every read and write takes a row range |
| Exchanges | All on lane 1, in one fixed order on every rank. The runtime numbers them by launch |
| Routing | Prefill shares routing over the cards and gathers the routes: two exchanges in the middle of the body. In a pipelined step each rank computes all routes instead, as decode does. Otherwise the gather would queue behind the running exchange and undo the overlap. Needs equal routes (step 2) |
| Expert scratch | Used by one body at a time on lane 0; no second copy |
| Drafter, output head | After both lanes have joined, unchanged |

There is one join after each body: wait for the running exchange, then queue this body's own. So when `body(b, B)` starts, the exchange it needs, (b-1, B), has just been joined, and exchange (b, A) runs beside it.

A step runs serially, with one log line naming the reason, when:

- it has fewer rows than the minimum, or a piece would have fewer than 64 rows
- it holds draft verification or image rows
- a checkpoint falls inside it
- a helper or calibration is on, the cache is streamed, or experts are off the card
- the exchange is not exact

Several sequences: cut at the sequence boundary nearest the middle, as Glimmer does; then B's sequences keep their own start entries. Decode rows beside one prefill sequence: decode rows go with A.

`auto` stays off for this model until step 5 passes. `on` with an unsupported layout is refused at start by name. Today it is accepted and ignored, which misled this work; other models that do not read the setting should say so in the log too.

### Buffers

Lane 1 touches the streams, the joined buffer, the normed inputs with their codes and scales, and the routing input. Mark these concurrent, inside a lane-1 window over the trunk, so that the drafter can still share their bytes. Expected arena growth: the joined buffer and input pairs, tens of MiB. Report it.

### Limits

With the kernel fix, computing (153 ms) and exchange (118 ms) are close, so the pipeline has little left to hide. After it, the next limit is the R9700's x4 link: every 3072-wide sum moves about 12.6 MB each way for 2,048 rows. For the 8 attention mixers the XTX cards send only zeros, so a broadcast from the R9700 would save about half of those. Small (about 2%), later.

## Code Samples & Guidance

The two pieces alternate between the compute and exchange lanes.

    def step_pipelined(T, R):
        pieces = A, B = (0, R), (R, T - R)
        embed and enter the streams, both pieces; read ports of block 0
        for b in blocks:
            for p in pieces:
                body(b, p)
                join(lane 1 -> lane 0)      # the other piece's exchange is done
                queue on lane 1, after lane 0: exchange(b, p)
        join; finish(last, A); finish(last, B)
        readout; head; drafter

    def body(b, p):                                # lane 0
        if b > 0: finish(b - 1, p)
        mixer(b, p, bounds[p], start = batch.start if p == A else NONE)
        if b.ffn == EXPERTS: experts(b, p, routes = local)

    def exchange(b, r0, n):                        # lane 1
        all_reduce_overlap(joined piece)
        residual_write(mixer, r0, n)
        if b.ffn: ffn_read(r0, n)

    def finish(b, r0, n):                          # lane 0
        if b.ffn == EXPERTS:
            residual_write(latent_up(latent_norm(lat)), shared_whole(act), r0, n)
        read ports of the next block (act, route)

A dense block has a second body and a second exchange for each piece: the dense FFN and its sum.

The last exchange of B is joined before `finish(last, ...)`.

Joined buffer: each piece has its own part, sized for the piece, [n x 3072 | n x 768], at element 3840 x r0. The mixer part starts at row 1.25 x r0 of width 3072, so R must be a multiple of 4; it is a multiple of 64.

## Files

- a new package above rad0126: arch/mistrallarge5/rad_mistrallarge5_pipeline.h, plus hooks in mistrallarge5.cpp
- rad_block_gdp.h, rad_block_sdsa.h, rad_block_latent_moe.h, rad_block_wide_resid.h: row ranges for the step functions, whole shared expert
- arch/museglimmer/rad_museglimmer_pipeline.h as the model for lanes, cuts and serial fallbacks
- tools/tests/patch: recording builder test
- engines/radiance/configs/nemochonk-tp3-xtx.yaml in step 5

## Validation

- Without a card: the exchange order and sizes are equal on all ranks; every exchange of a pipelined step is on lane 1; A's state write comes before B's read at every layer; no shared bytes between buffers in use on both lanes; every serial reason is reached by a test.
- Serial against two pieces with the lanes joined after every launch: same bytes in the streams after each block. This separates a wrong cut from a race. Then with real overlap: same bytes.
- If the bytes differ only because a kernel picks another form at 1,024 rows, name the kernel and use the NCK07 paired test instead.
- Cuts at 128, 192, 2,047 and 2,048 rows; two and four sequences; a resumed prefix; prefill beside decoding sessions; cancel in the middle.
- Cold 32K, 128K and 250K prompts, three ABBA blocks, with planted facts recalled at 250K. A device timeline showing the overlap on all three cards.
- Decode at 1, 4 and 8 clients unchanged.

## Effort & Risk

Step 3 is small to medium, step 4 large. Risks: a wrong GDP start for B (wrong text without an error), an exchange on the wrong lane (hang), and routes that differ between card types.

The gain of step 4 depends on the kernel fix. Without the kernel fix and step 3, the pipeline alone would bring 442 ms to about 320 to 370 ms.

Stop rules: step 3 below 5% on 32K; step 4 below 10% on top of step 3.

## Standards



## Acceptance Criteria

- 32K, 128K and 250K prompts each faster beyond the interval, for each step on its own.
- Decode not slower at 1, 4 or 8 clients.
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

## Change Log

- 2026-12-23T14:53:34.675612+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T14:54:55.901667+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-23T15:12:54.547910+00:00 (updated-by): Updated: section:notes
- 2026-12-23T16:12:36.892807+00:00 (updated-by): Updated: section:notes
- 2026-12-23T16:18:45.529345+00:00 (updated-by): Updated: section:code_samples
- 2026-12-23T18:52:13.809541+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-23T20:26:12.726768+00:00 (updated-by): Updated: section:notes
