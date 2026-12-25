---
id: NCK22
order: 0
plan: run-nemochonk-tp3
state: deprecated
created-at: '2026-12-23T03:27:41.876424+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Four cards for NemoChonk: find what the RX 6900 XT can add over the best three-card layout

## Description

Find the fastest NemoChonk layout against shipped TP3. Compare calibrated TP3 and TP2 with eight sessions on a shared cache. Add the 6900 XT only if it wins.

## Steps

1. [x] Establish helper ownership, paired BF16 method and initial heat/idle screens.
2. [ ] S and benchmark joint-route calibration. Split conversations before fitting.
3. [ ] TP2 with R9700, then both helpers (1, 2).
4. [ ] TP1 with both XTX, then add 6900 XT (3, 4).
5. [ ] Calibrated TP3 with H and standard prefill checks, then add 6900 XT (5, 6).
6. [ ] Retest finalists at 16/8 once NCK25 has proved the kernels exact, incorporate the separate RAM reuse findings and qualify a winner without decode loss.

## Detailed Solution & Technical Design

### Owner matrix in execution order

S is the shipped TP3 control with eight sessions. Run 1 through 6 in order after S. Earlier 159.9/150.6 figures used uncalibrated placement and an unsuitable reference. Neither counts. The old lettered exclusions and screens do not veto any numbered arm.

| Arm | Engine | Expert helpers | Placement |
|---|---|---|---|
| S | XTX pair and R9700 | None | Shipped 164/164/184 control |
| 1 | TP2 XTX pair | R9700 | Balance co-active local routes. Size hot helper work against TP2 rank time and memory. |
| 2 | TP2 XTX pair | R9700 and 6900 XT | Refit both workers, keeping infrequently touched groups together on the slower card. |
| 3 | TP1 R9700 | Both XTX | Balance remote co-routes across both helpers while retaining useful local work. |
| 4 | TP1 R9700 | Both XTX and 6900 XT | Refit three workers with a cold tail and account for the extra combine cost. |
| 5 | TP3 XTX pair and R9700 | None | Tune split and joint placement. Compare H, A and B. Enable standard pipeline only if P1 passes. |
| 6 | As 5 | 6900 XT | Refit helper and rank maps at the same shared cache. Verify worker ownership and transfer cost. |

Every arm uses 262,144 shared BF16 tokens and eight sessions. Leave the session limit unset so the pool and model determine it. Maximize cache only on the winner. Keep the same verification policy and adaptive MTP3. Calibrate each numbered arm before timing. Pair against the native BF16 trunk. Record 1/4/8 decode, 32K/128K cold prefill, workers, memory and spill per GPU. Report each result. When support is missing, identify the gap, build the missing capability and rerun the arm. No decode regression ships. Allow 4–6 GPU minutes for a first timing and 2–4 for quality per supported arm, plus calibration and repeats.

Check TP2 declarations, MXFP4 worker support and byte budgets before card time. Split Gate E benchmark conversations and benchmark code, prose and long documents by conversation before calibration. Exclude production and user content. Retain only expert IDs grouped by layer and token. Marginal counts cannot identify co-activation. Keep held-out traffic separate. Fit on training routes and freeze the map before timing.

For each layer, replay top-10 sets at the observed widths. Score the slowest rank per step plus measured helper overhead. Start from a heat-balanced assignment, swap pairs while training cost falls and memory fits, then apply the same permutation to router and expert tensors. Preserve the draft layer. Check ownership against the sealed plan.

Run every layout in BF16 first. The current Nano engine rejects packed KV. Experiment rad0127 permits TP1 or owned TP3 with 16 local query heads on gfx1201. TP2 needs the 8-head gfx1100 path. codex-rum64-212 owns that build. Retime finalists with BF16 keys and INT8 values, report paired quality changes against native and BF16 cache, and retain the 16/8 measurements even if accuracy falls. NCK25 owns the 16/8 kernels, their exact tests and the quality decision. It uses the shipped layout, so it does not wait for the finalists.

### Fixed comparison pool

First compare every arm with 262,144 tokens shared across eight clients. A single client may consume the pool. Require no host expert transfers or staged experts and record the sealed helper assignment. Keep embeddings and the vision tower in their shipped placements. Retime S at this pool. The 1M diagnostics below cannot be used to rank the 262K arms. Use measured rank accounting because TP2 replicates the sparse cache on both XTX cards.

### Earlier 1M sizing and card budgets

Arm 6 replaces the preliminary E1 idea. The earlier spill at 2,097,152 total tokens does not establish a failure at one million. C excludes **only TP2 with an idle R9700**.

Preflight in MiB per GPU. X is each XTX, R is the R9700 and H is the 6900 XT. The container has 28 trunk layers of 512 experts at 3.1875 MiB each, plus one MTP layer. The MTP column counts its experts. The dense column includes other MTP tensors in the weight pool. Dense estimates subtract expert payloads from previous weight budgets and include padding. Work estimates show the activation arena only. Replace estimates with actual settled free memory and buffers from eight-session starts before drawing conclusions.

| Arm and card | Trunk experts | Dense and other weights | MTP experts | KV | Work | Free |
|---|---:|---:|---:|---:|---:|---|
| S, H, A, P1 and 6 X (example) | 14637 | ~1838 | 523 | ~181 | ~1167 | Measure |
| S, H, A and P1 R | 16422 | ~1377 | 587 | ~10441 | ~1137 | Measure |
| 6 R (642 offloaded example) | 14376 | ~1377 | 587 | ~10441 | ~1137 | Measure |
| 6 H (642 offloaded example) | 2046 | 0 | 0 | 0 | Worker buffers | Measure |
| B X/R | 89.25 × local expert count per layer | Recompute per split | 3.1875 × local count | S geometry | S geometry | Measure |
| C X | 22848 | Additional | 816 | ~10619 | Additional | Deficit >9700 before dense |
| 1–2 X | 22848 less offloaded weights | Declare TP2 | 816 | ~10619 | Declare TP2 | Measure |
| 1 R | Both XTX offloads | 0 | 0 | 0 | Worker buffers | Measure |
| 2 R/H | Divide offloads by calibrated load | 0 | 0 | 0 | Worker buffers each | Measure |
| 3–4 R | 45696 minus offloads | Declare TP1 | 1632 | ~10441 | Declare TP1 | Measure |
| 3–4 X and 4 H | 3.1875 × assigned experts | 0 | 0 | 0 | Worker buffers each | Measure |

The MTP non-expert tensors total about 288 MiB in the file. Do not count them twice or infer per-rank residency from the file. C alone would require 23,664 MiB per XTX for experts including MTP, leaving just 912 MiB for attention, dense layers, KV and buffers. Arm 1 has a separate 32 GiB helper and needs its own admission check.

### Independent trials against S

- H reopens because step time was flat and the 32K prompt improved 1.8%, while acceptance changed on only six greedy prompts. Reconstruct the recorded heat permutation. Use identical seeds and at least 48 distinct benchmark prompts at temperature zero, one client, alternating stock and heat order. Pair by prompt for step milliseconds, acceptance and throughput. Report 95% paired bootstrap intervals. Check four and eight sessions, cold prompts and BF16 before promotion. Accept any repeatable gain with no measured regression. Estimate 6–10 GPU minutes per pair.
- P1 changes only standard `pipelined-prefill` from off to on. Check that a wide single-sequence prompt actually takes the pipeline. Compare 32K and 128K cold prefill and 1/4/8 decode. Recheck 16-document BF16 with the pipeline active because prior experiments diverged. The December 21 GDP and shared-path trials do not test this switch. Estimate 4 minutes plus quality.
- Arm 1 retains the R9700 helper. Check real requests and compare the measured handoff cost against TP3 collectives. Do not attribute helper results to H or P1.

### Serving features to check

Compared at bdfb64dc1. S reproduces the three-card settings with eight sessions. Screen placement with matching cache policy first. The separate RAM proof belongs to bigcherry-2. Keep the shipped host and resume settings throughout the matrix.

| Feature | Flash-Next four-card | 27B long | Nano decision and reason |
|---|---|---|---|
| Heat ranking and live histogram | Mixed hot-first, 1 s | No helper | **Test** joint routes in every numbered arm. Use heat and 1 s histograms on helper arms to verify real worker load. Keep ownership fixed for scoring. |
| RAM KV | No explicit override | Auto | **Test, default on if verified.** Change Nano host KV from 0 to auto. Keep the separate 8192 MiB host pool. Confirm the zero-KV leader can restore R9700 pages. |
| Prefix resume | Nearest | Nearest | **Test, default on if verified.** Change exact to nearest. Measure useful checkpoint depth, correctness and time to first token on returning chats. |
| Checkpoint interval | 4096 | 4096 | **Test** 4096 against observed 2048. Wider spacing preserves older state but may replay more tokens. |
| Session count | 8 | 8 | **On** in every arm. Use one shared cache and no per-session override. |
| Prefill interleave | 0 | 2 | **On** at auto:1. Test 0 and 2 with a long arrival during four replies, checking event gaps and throughput. |
| Helper combine | On | No helper | **Does not apply** to engine-only S and 5. **Test** on supported workers against separate results. Require real routes and paired quality. |
| Host eviction method | Unset | Overlap | **Test** overlap against copy-all with identical RAM budgets. Report promotions, transfer volume and restored tokens. |
| Early prefix publication | Unset | On | **Test** simultaneous requests sharing an unfinished prompt. Check reuse and answer integrity. |
| Draft window checkpoint | Unset | On | **Does not apply** to the 27B-specific DFlash window on Nano. Verify MTP3 resumes and still proposes tokens. |
| KV format and extension | INT8, native length | BF16/I8, YaRN ×4 | **On** at Nano native BF16 and native length. Mixed cache needs supported rows and its own quality pass. |
| Prefill pipeline and governor | Unset | Pipeline, budget governor | **Test** standard pipeline in P1. Evaluate the governor separately after placement selection. Check cold time and competing replies. |

RAM proof uses a cold 34K chat, a warm repeat, then unrelated benchmark chats until the original leaves VRAM. Return to the original and require a real host promotion, nonzero cached tokens, correct response and zero verification failures. Record host MiB, surviving checkpoints and restored depth. Report a failed arm explicitly and retain the working setting.

### Earlier four-card investigations

### What went wrong in the first trial

Evidence: docs/evidence/2026-12-21-nck10-helper, 2026-12-21-nck10-latent-helper, 2026-12-22-nemochonk.

| Suspect | Finding |
|---|---|
| Wrong comparison | Yes, for quality. Mean KL 0.00471 and 0.00530 compare helper on with helper off on three cards. The shipped layout was accepted by a different test: paired against the native BF16 trunk on one card (one card 0.00612, shipped layout 0.00637, difference +0.00025, 95% interval -0.00023 to +0.00068). Any change of arithmetic order in this model gives a KL of this size: two layouts of the native trunk differ by 0.00565. Routing amplifies small differences; forcing equal routes cut the residual error from 0.098 to 0.040. The helper was never scored with the paired test. |
| About 160 tok/s | Wrong comparison too. 159.9 is layout C: one R9700 engine with two XTX workers. With the 6900 XT added, C gave 150.6. The helper on the three-card layout gave 114.8 to 115.8 solo and 274 to 316 at four, against 127 to 129 and 346 to 360 without it. |
| Numerics of the helper | Not a defect so far. The lane matches the scalar reference to a relative error of 5.4e-5. Two things do differ from the helper-off graph. On a layer the helper has experts in, the engine publishes the latent in BF16 and the helper quantises it again; and rad0126 turns off the fused down projection with quantiser (up to 64 rows) for that whole layer, on every engine card. So all routes of the layer change slightly, not only the helper's. This fits KL hardly rising with the helper's share (0.0059 at 96k routes, 0.0064 at 377k, both before the XTX barrier fix). |
| Placement | Partly. The first maps took the highest expert IDs instead of the coldest, and one ranking put them on an XTX, so no R9700 memory was freed. Fixed later (642 slots freed). The cold map then touched 24 layers for almost no work. |
| Speed | Real. See the next section. |

### Why the helper cost decode speed

Cold map, 2 GiB, 642 experts: 608 requests and 1,469 routes in the whole run, yet about 0.85 ms more per step solo.

- 205 of the requests were decode size, over about 500 steps: 0.4 calls a step at 0.68 ms, about 0.3 ms.
- The rest, about 0.55 ms over 24 touched layers, is about 23 us a layer paid whether or not a route goes to the helper: publishing, merging, and the lost fusion. This split is an estimate; test F measures it.

Time a layer has, from the step times of the shipped layout (29 expert layers):

| Load | Step | Per layer | 6900 XT lane, whole call |
|---|---:|---:|---:|
| 1 session, drafting off | 7.5 ms | 268 us (28 layers) | 678 us at 1 row |
| 1 session, drafting on | 11.4 ms | 394 us | 1,320 us at 4 rows |
| 4 sessions, drafting on | 17.1 ms | 589 us | 1,868 us at 16 rows |

The same call on an XTX worker takes 165, 164 and 427 us (4 routes a row). Any decode layer that sends a route to the 6900 XT waits for it.

### Where a fourth card can help

**Context.** At 164/164/184 the R9700 holds about 16.6 GiB of experts and 10.2 GiB of KV for 1,048,656 tokens. Two million tokens with drafting need about 20.3 GiB of KV, which leaves room for about 90 experts a layer.

- Three cards: about 210/210/92. It should fit, but the split sweep (drafting off) shows the price: from 164 to 214 experts per XTX, solo about -2%, four sessions about -6%, 32K prompt +15%.
- Four cards: 164/164/92 on the engine plus the 92 coldest a layer on the 6900 XT, about 8.3 GiB. The XTX cards keep their speed. In the recorded traffic the coldest 100 a layer took 0.46% of decode and 0.66% of prompt routes, chosen from the same traffic, so real shares will be higher.
- Expected at that map with today's lane: about 1.3 helper calls a step solo, so decode about 10% slower solo against about 3% for three cards. At four and eight sessions and for prompts it can win. A lane at XTX speed and a halved fixed cost are needed for solo to be level.
- Ceiling, estimated: about 2.7 million tokens on four cards and 2.2 million on three.

**Prompts.** Per route in large batches (128 to 512 rows) the 6900 XT takes about 7.0 us and an XTX 2.05 us. Balanced, it takes 8% of the routes and each XTX does 13% less expert work. The sweep gives about 0.05 s of a 32K prompt for each expert an XTX gives up, so about 1 s of 15.4 s (7%). With a lane twice as fast: 14.5% of the routes, 23% less, about 1.8 s (12%). These routes must come from the middle of the heat order, not the cold tail, and those same experts then hurt decode. One static map cannot serve both, so arm P is judged separately.

**Hot experts on the R9700, no fourth card.** The profile taken before the dot2 kernels had the XTX pair at 2,363 ms of 4,874 ms in expert work, the R9700 at 299 ms, and the R9700 waiting 61.5% of decode and 88.9% of prefill. The split is by expert number, so heat is spread evenly: 32%, 33% and 35% of decode routes. The hottest 184 a layer carry 89% of decode routes and 93% of prompt routes in the recording. Giving the R9700 a larger share of the heat in the same number of slots costs no memory.

Warning on calibration: the 184 hottest by prompt traffic took only 38% of decode routes, hardly better than chance (36%). The recording is a small repetitive trial. Maps must come from representative traffic and be scored on traffic they were not made from.

### Reuse, nothing rebuilt

| Flash-Next part | Use here |
|---|---|
| Route recording (expert statistics, histograms) and calibration at start | As is. Both already work on this model. |
| Placement by heat | The helper map uses it as is. For the engine cards, a rank owns one contiguous range (rad_expert_split.h), so the order of the experts must change; see below. |
| Live moves | Off. The planner refuses this layout (it needs head helpers and one tail), and RUM57 measured mean KL 0.043 to 0.046 when experts move. Reopen only through RUM57. |
| RAM cache | rad0132 makes it work when only the R9700 holds KV. Turn it on in both arms or neither. It adds reuse, not live context. |
| Helper process and hand-off | As is: MXFP4 format, latent publication (rad0126) and gfx1030 rows are on main. |
| Drafting | On in every deciding run, depth 3, adaptive. The draft layer's experts stay on the engine cards. |

**Expert order (test H).** First test without engine code: a copy of the container with the experts of each layer renumbered. For layer l and permutation p: new expert e = old expert p[l][e], applied to both projections with their scales, the router's rows and the correction bias. The split setting then hands out heat ranges. Ties and summation order change, so it needs the paired quality test. If it wins, the lasting form is a load-time order file read by the engine, not a second 48 GB container; that is a separate item.

Assignment, per layer:

    capacity = experts per rank (split), t[r] = measured us per route on rank r
    for e in experts by falling heat:
        r = the rank with free capacity and the least (load[r] + heat[e]) * t[r]
        give e to r; load[r] += heat[e]
    swap pairs while the slowest rank's expected time falls

Use the expected maximum over ranks per step, replayed from recorded steps, not the sum of routes: at one row a layer has only 10 routes and the slowest card decides. The recording has totals only, so step 5 must add per-step route samples (the trace tool nck_trace_configs.py already captures routed IDs).

### Kernels on the RX 6900 XT

| Work in the lane | Row in libr2d-bc | Today | Native version |
|---|---|---|---|
| Quantise the latent to E4M3, groups of 32 | quant_act_fp8_g32_bc | upstream source through r3_compat.h | small; the E4M3 packer exists natively in had_quant_act_fp8.hip |
| Up projection with clamped squared ReLU and quantiser | moe_mxfp4_relu2_fp8_bc | through r3_compat.h | main candidate, first at 1 to 8 rows |
| Down projection | moe_gemm_mxfp4a8_bc | through r3_compat.h | main candidate, same tile |
| Clamped squared ReLU with quantiser, separate | relu2_clamped_quant_fp8_g32_bc | through r3_compat.h | only if the fused row does not cover a band |
| Gather | moe_gather_bf16_bc | libr4d unit through r3_compat.h | shared with Flash-Next: belongs to GLM11, not here |
| Router, sort | none | done by the engine | not needed |

What native code could gain: a one-row call reads four expert pairs, 12.75 MiB, about 26 us at the card's peak memory rate, and takes 678 us. So memory is not the limit. How much is kernel, launch, pickup or a card that has clocked down (the worker runs with power save on) is unknown; test K splits it. For scale, Flash-Next's hand-off costs 108 to 117 us a layer in all, and its native many-row W4 kernels on this card were 3.3 to 5.2 times faster than the compatibility build. If the lane reaches about 200 us, a decode visit still costs about as much as an XTX call, so it ends the loss and gives no gain.

Template: r2_w4_rows.hip (streaming form at few rows, tiled above), with E2M1 decode and one E8M0 exponent per 32 columns. No new header imitation.

Coordination, so nothing is done twice:

- GLM11 owns replacing r3_compat.h in units Flash-Next uses (gather, grouped W4). NCK22 owns only the MXFP4 units. If step 7 is not reached, GLM11 need not port them: they are deleted.
- KSR09 lists kernels no shipped layout can launch. The four MXFP4 rows are such rows. Keep them until step 6 decides.
- KSR07 building blocks: use them for the tile if they have landed; do not wait for them.
- KSR08 drops libr3moe from configs without a helper. A four-card config must list it.

### Tests, smallest first

All on one build, stock power, BF16, 164/164/184 unless stated. The 6900 XT is capped at 272 W and 2000 MHz until the next reboot: record clock and cap with every run, and repeat a deciding 6900 XT result after the reboot.

| Test | What | Passes when |
|---|---|---|
| Q | The 16-document paired test of NCK07 against the native BF16 trunk, for the shipped layout and for the 2 GiB cold map. Require routes on the helper. | nck13_paired.py --gate passes for the helper arm |
| F | Three starts, decode at 1 and 4: helper off; map of experts with no route in the recording on 24 layers; the same bytes on 4 layers | Gives cost per touched layer. Stop decode work above 3% at 24 layers after moving the map to few layers |
| K | 6900 XT alone under a gpu3 lease: replay recorded lane requests at 1, 4, 16, 128, 512 rows with per-kernel times, power save on and off, output compared with the CPU reference | Names the part that takes the time |
| H | Three cards: number order against heat order, map made from one traffic set and timed on another, 3 ABBA blocks | Decode or 32K prompt better beyond the interval, paired quality passes |
| Earlier C | Eight sessions sharing the largest pool that fits with adaptive drafting and all experts resident. Compare three cards at about 210/210/92 against four cards at 164/164/92 plus 92 cold | See acceptance |
| P | 32K, 128K and 250K prompts: best three-card layout against a four-card prompt map | See acceptance |

Q and F share one start series. Check in every run: helper requests and routes above zero (except F), no expert moves, no staged experts, three draft tokens.

### Decision

- Q fails: find the layer first (publish with no helper routes separates the lost fusion from the helper's arithmetic). If restoring the fused quantiser beside the BF16 publication does not fix it, stop.
- If decode slows, report the cost. Keep S unless a candidate clears the speed and quality checks.

## Code Samples & Guidance

Test Q, scoring (candidate and baseline are per-row files of nck07_trial.py --mode quality against the same BF16 trunk recording):

    python3 tools/lab/radiance/nck13_paired.py REF CANDIDATE --baseline SHIPPED --gate

Helper map for test F:

    unrouted = [(l, e) for l in layers for e in owned_by_r9700(l)
                if prefill[l][e] + decode[l][e] == 0]
    wide   = spread(unrouted, layers=24, bytes=2 GiB)
    narrow = spread(unrouted, layers=4,  bytes=as many as fit)   # report the bytes, they differ

Reduce the fixed cost by filling whole layers' cold tails in as few layers as possible:

    layers by rising (routes of their coldest n experts); fill until the budget is used
    cost(map) = touched_layers * fixed_us + expected_calls * (lane_us - xtx_layer_us)

## Files

- tools/lab/radiance/nck07_trial.py, nck13_paired.py, nck_trace_configs.py and their tests
- engines/radiance/components/libr2d-bc/{mxfp4.cmake,mxfp4_rows.h} and, in step 7, a new native unit beside r2_w4_rows.hip
- engines/radiance/components/moe-remote/{native_helper_executor.h,moe_remote_gpu.h}
- engines/radiance/patches/rad0126_nck06_nemochonk/patch.py (publication and fused quantiser)
- engines/radiance/configs/candidates/nemochonk-tp3-helper.yaml (new, only after test C or P)
- docs/evidence/<date>-nck22-*

## Validation

- Quality: paired test against the native BF16 trunk on 16 documents, per-row files kept. KL against a helper-off run is reported as a diagnostic only.
- Timing: three ABBA blocks per comparison, helper log with requests and routes, mover summary with no moves, clocks and caps recorded.
- Kernels: output against the CPU reference at every band edge, and rad-kbench on the 6900 XT before any served run.
- Recall: planted facts in a cold 250K prompt on any layout proposed for service, and eight live sessions filling the pool for the context claim.
- Heat maps scored on traffic not used to make them.

For both three and four cards set `max-num-seqs: 8` and omit `max-model-len`. Verify the engine reports the smaller of the model maximum (currently 1,048,576 including extensions) and the shared pool for any single session. Clients choose how to divide the shared pool. Compare at 262,144 shared tokens first. Maximize total cache on the winner only. Report each rank’s resident and staged experts, promotions, demotions and transfer volume even on failed trials. A smaller session limit invalidates a result.

## Effort & Risk

Steps 1 to 4 are small and decide most of it. Step 7 is the large part and is reached only with evidence.

Most likely outcome on present figures: no decode gain from the fourth card, a possible prompt gain of 7 to 12%, and a context option. The estimates rest on lane times taken with other maps, a split sweep without drafting, and a profile older than the dot2 kernels.

Test H needs scratch space for a second container (about 48 GB); delete it afterwards.

## Standards



## Acceptance Criteria

Use the same build, stock power, adaptive block MTP3, host cache setting and held-out requests for S and all candidates.

- Report decode at 1/4/8, cold 32K and 128K prompt time, experts resident per card, spill and total shared KV. Confirm finalists with three ABBA blocks and intervals.
- Require NCK07 paired native BF16 quality on 16 documents for every candidate (budget 2–4 GPU minutes each). Check 250K recall before deployment.
- Require a measured speed win beyond noise and no decode regression against S at any concurrency. Extra cache alone cannot qualify. Keep S if none pass.

## Notes

2026-12-23: written from recorded evidence, no card was used. Heat shares were computed from the expert statistics of the stats8 trial (41,078 prompt and 1,298 decode tokens), in which 2,864 of 14,336 trunk experts had no prompt route.

2026-12-23. Test H complete. Keep stock 164/164/184 number order as the three-card control. [Three ABBA blocks and paired quality](../../../evidence/2026-12-23-nck22-heat/README.md) on provisional 2.12.1 kept 1,048,656 BF16 tokens, adaptive MTP up to three and no expert moves. Heat cut 32K from 12.327 to 12.104 s. Stock versus heat tok/s at one and four clients were 187.10/374.02 versus 182.70/372.19 at temperature zero and 199.62/366.64 versus 201.78/377.69 at temperature one. Neither four-client interval excludes zero. On six greedy prompts, steps were no slower (11.269 versus 11.256 ms), but draft acceptance fell from 46.6% to 44.4%. Both orders passed NCK07 against the native trunk over 16 documents. No serving change or load-time order file warranted. Revisit only with new expert kernels or different traffic. Q and F remain separate helper tests.

2026-12-23. [Helper checks Q and F](../../../evidence/2026-12-23-nck22-helper/README.md). Q passed paired quality with 642 experts on the 6900 XT and 31,132 real routes. Mean KL 0.006391, p99.9 0.13605 and top-1 97.00%. F used 44 experts on all 22 layers with unused experts or on four layers. Both maps had zero calibration routes but real held-out work, so the 8.6% and 5.3% greedy solo step losses include service time. Keep stock for decode. The 3% threshold is a screen only. No measured decode loss qualifies for shipping. K, context and prefill remain open.

Gate E 2120.9.1. Adaptive verification width changes floating-point rounding at temperature zero. The real-prompt repeats were 3/4 adaptive, 4/4 fixed and 4/4 undrafted in all three repeats. Gate E keeps the shipped adaptive timing load and adds a separate untimed fixed repeat. Continue C and P for a distinct four-card context option. Keep the three-card config unchanged and report all losses.

2026-12-23. Earlier fixed-length C trials are diagnostic only. With 8,222 MiB assigned to the helper, C3 staged about 123 GiB on the R9700. Recheck all layouts with eight sessions at the full model limit and report actual shared capacity separately.

2026-12-23. The owner changed the comparison pool to 262,144. [Earlier 1M diagnostics](../../../evidence/2026-12-23-nck22-matrix/README.md) measured S and established R9700 helper admission. The 21 GiB worker left 3.59 GiB on host per XTX. At 29,200 MiB with the calibrated map, 32 expert swaps per rank remained because the mover reserves 32 shadow slots. The larger-pool retry was cancelled.

2026-12-23. [Matched 262K comparison](../../../evidence/2026-12-23-nck22-matrix/README.md) on build 3403324d. Both TP2 maps passed paired BF16 quality with exact helper ownership and no expert movement. At temperature zero S delivered 188/371/489 tokens/s, arm 1 delivered 124/292/439 and arm 2 delivered 112/261/383. Keep S. For arm 3 the single engine reserved 7,316 payload units with 32 shadow slots inside a 7,316-slot slab. Limit the helper reservation by rounded pool room after KV, statics and mover spares, then verify live ownership and zero moves before comparing speed.

### NCK22 measured TP3 costs and gate-up design

Profiling build 3403324d synchronized operations. Measurements cover 128 solo passes, 95 passes from the first half of the eight-stream phase, and the full cold 32K request. Match collectives by program order and verify equal calls across ranks. For each collective use the lowest rank time as common work and the remaining time as a proxy for waiting. The common time includes synchronization. Neither component measures PCIe bandwidth directly.

| Condition | FFN | Sparse | GDP | Routed | Shared | Common collective | Excess collective |
|---|---|---|---|---|---|---|---|
| Solo ms/pass | .28/.28/0 | 0/0/.81 | 2.11/2.10/1.46 | 3.98/3.97/3.46 | .94/.94/.68 | 2.11 | 1.31/1.42/2.42 |
| Eight ms/pass | .35/.35/0 | 0/0/.95 | 2.92/2.92/1.77 | 17.16/17.27/10.59 | 1.40/1.41/.81 | 6.15 | 2.11/2.06/10.61 |
| Cold 32K seconds | .12/.12/0 | 0/0/.41 | 1.22/1.20/.33 | 4.31/3.95/.71 | .23/.23/.09 | 4.87 | 1.37/1.78/5.69 |

Rank order is XTX, XTX, R9700. These are selected components. Residual, drafter, other device operations and gaps between launches also consume time. S uses three ranks for GDP, shared and routed work. The two XTX cards split dense FFN equally. The R9700 holds all sixteen sparse query heads and the single KV head.

First reduce XTX gate-up time, then fit expert shares to the resulting rates. At 32K the projection costs 3.42/3.11/.34 seconds. Packed MXFP4 uses group-32 scales. The gfx1100 port widens E4M3 to BF16 for WMMA. The 128×128 tile spills 129 VGPRs and requires 392 private bytes, the 64×128 two-column variant spills 845 with 2420 bytes. The existing 16×128 tile reports zero for both. Screen it in isolation before any selection change.

```text
for each measured route width, including short last chunks
    place identical packed weights and sorted local routes on one leased XTX
    run the dispatched tile, then the 16×128 tile with its own job count
    compare live E4M3 output bytes and FP32 scales and median device time
if widening the spill-free path fails
    evaluate native gfx1100 WMMA on the same sorted experts
    load activation and weight fragments once per wave and 32-wide scale group
    accumulate in order, apply the same BF16 rounding, clamp, square and requantize
```

Stop a tile on changed live bytes or scales, added scratch or slower serving shapes. A surviving candidate must pass the engine comparison at 1/4/8 sessions and cold 32K/128K plus paired BF16. Keep native work in libr3d-bc with no compatibility layer. Derive dispatch from geometry and resource limits.

Then test measured expert and GDP shares. An equal GDP split could save about .4 ms solo if cost scales with heads. The older three-way FFN timings imply only about .08 ms of solo headroom. Reducing collective count has more scope but needs a new reduction schedule. Splitting sparse Q requires replicating the sole KV head and changing the plugin guard for at most .81 ms of solo work. Drafting ahead requires future hidden states. Layer pipelines need new scheduling and have little scope for one stream. Keep the 6900 XT off the decode critical path. Record each result against S before promoting any change.

### Shared cache with eight sessions and no token cap

Keep 164/164/184 for speed. On build 4255b2b92384ee82ba29d0d526e50244 with the vision tower in RAM it held 1,243,872 BF16 tokens. Moving 58 experts per layer to each XTX raised that to 2,324,592 but cost 9.5% solo and 11.6% at eight clients on the greedy screen. Neither placement moved any experts. One session remains limited to 1,048,576. The [capacity comparison](../../../evidence/2026-12-23-nck22-matrix/capacity.md) records the memory budget, timing, and why an earlier direct launch fell short of 1M. No default change.

2026-12-25, stopped. The shipped three-card layout stays. On 11.25 ms a step the RX 6900 XT cost 5 to 9 % with only 44 experts, and at the shipped cache size every expert fits without it. The estimate for a larger pool is about 10 % slower decode with a fourth card and 3 % with three. Not tested: steps 3 to 6. Open it again when somebody needs a shared pool near 2 million tokens.

## Change Log

- 2026-12-23T03:27:41.876424+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T03:29:20.897686+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-23T06:39:06.373383+00:00 (state-transition): State: pending → in_progress
- 2026-12-23T07:52:52.506748+00:00 (updated-by): Updated: section:notes
- 2026-12-23T09:18:15.820152+00:00 (updated-by): Updated: section:notes
- 2026-12-23T09:18:44.031045+00:00 (updated-by): Updated: section:notes
- 2026-12-23T10:01:25.127540+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-23T10:07:23.421207+00:00 (updated-by): Updated: section:notes
- 2026-12-23T11:27:10.850124+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:notes
- 2026-12-23T11:32:08.885015+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-23T11:43:09.119718+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T11:44:37.563089+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-23T11:46:55.790245+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T11:49:22.295216+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-23T11:51:02.195118+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-23T12:12:50.305921+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:notes
- 2026-12-23T14:26:32.629735+00:00 (updated-by): Updated: section:notes
- 2026-12-23T15:10:56.475724+00:00 (updated-by): Updated: section:notes
- 2026-12-23T21:25:40.109046+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.029447+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.061962+00:00 (state-transition): State: in_progress → deprecated
