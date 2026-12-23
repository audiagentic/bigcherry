---
id: NCK22
order: 0
plan: run-nemochonk-tp3
state: in_progress
created-at: '2026-12-23T03:27:41.876424+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Four cards for NemoChonk: find what the RX 6900 XT can add over the best three-card layout

## Description

Owner request, 2026-12-23: a four-card NemoChonk that beats the three-card layout, built from what Flash-Next already has (expert placement by heat, calibration, RAM cache, helper, drafting), and an answer to whether better RX 6900 XT kernels would change the result.

Short answer from the recorded runs:

- The earlier trial was judged against the wrong reference, so its quality verdict is open. Its decode loss is real.
- The 6900 XT cannot speed up decode by computing experts. One expert call on it takes longer than a whole layer of the engine. Native kernels can remove most of that loss but not turn it into a gain.
- It can plausibly help in two ways: more context with drafting on, without moving experts onto the XTX cards, and faster prompts by about 7 to 12 percent. Both are estimates to be tested in the order below.
- Ordering experts by heat across the three engine cards may gain more than the fourth card, and needs no helper. It has not been tried. It belongs in the three-card control, or the fourth card gets credit for it.

The item stops at the first gate that fails and records the three-card result.

## Steps

1. [x] Port measured helper placement, reservation checks, cold and layered comparison, named layers and zero-route selection to the trial tool.
2. [x] Quality with the right reference (test Q). Stop if it fails.
3. [ ] Cost of an idle helper (test F), then lane timing on the 6900 XT (test K). Stop decode work if F alone costs more than 3 percent.
4. [x] Three-card control ordered by heat (test H). Its best result becomes the baseline for everything after it.
5. [ ] Record representative routes (calibration) and compute the maps offline.
6. [ ] Four-card context arm (test C) and prompt arm (test P) with today's kernels.
7. [ ] Only if K and C or P show the lane is what is lost: native gfx1030 MXFP4 rows, in the order of the kernel table, one PR each, then repeat C and P.
8. [ ] Keep or drop. Keep: a candidate config, then a shipped one after Gate E. Drop: remove the unused MXFP4 helper path, see Decision.

## Detailed Solution & Technical Design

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
| C | 8 slots of 262,144 with drafting: three cards at about 210/210/92 against four cards at 164/164/92 plus 92 cold | See acceptance |
| P | 32K, 128K and 250K prompts: best three-card layout against a four-card prompt map | See acceptance |

Q and F share one start series. Check in every run: helper requests and routes above zero (except F), no expert moves, no staged experts, three draft tokens.

### Decision

- Q fails: find the layer first (publish with no helper routes separates the lost fusion from the helper's arithmetic). If restoring the fused quantiser beside the BF16 publication does not fix it, stop.
- F and K leave decode slower and C shows no more context than three cards: stop, keep three cards.
- On stop: delete the four MXFP4 rows, mxfp4.cmake and the worker's MXFP4 format, and the publication branch in rad0126, in one PR. The 6900 XT stays free for other work.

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

## Effort & Risk

Steps 1 to 4 are small and decide most of it. Step 7 is the large part and is reached only with evidence.

Most likely outcome on present figures: no decode gain from the fourth card, a possible prompt gain of 7 to 12%, and a context option. The estimates rest on lane times taken with other maps, a split sweep without drafting, and a profile older than the dot2 kernels.

Test H needs scratch space for a second container (about 48 GB); delete it afterwards.

## Standards



## Acceptance Criteria

Compared with the best three-card layout of this item (test H included), same build, same drafting, same RAM cache setting:

- Quality: the paired interval against the BF16 trunk passes the NCK07 limits and is no worse than the three-card arm's within that interval.
- Decode at 1, 4 and 8 sessions and prompt time at 32K, 128K and 250K are reported separately, each with its interval.
- Kept as a faster layout: better beyond the interval in decode or prompt time and not worse in the other at any of the session counts.
- Or kept for context: more allocatable KV tokens with drafting on than any three-card split, proven by full sessions with correct recall; the added tokens and the decode cost at 1, 4 and 8 are stated as the trade, and the config description says so.
- Otherwise three cards stay, the unused path is deleted, and this item records which test ended it.

## Notes

2026-12-23: written from recorded evidence, no card was used. Heat shares were computed from the expert statistics of the stats8 trial (41,078 prompt and 1,298 decode tokens), in which 2,864 of 14,336 trunk experts had no prompt route.

2026-12-23. Test H complete. Keep stock 164/164/184 number order as the three-card control. [Three ABBA blocks and paired quality](../../../evidence/2026-12-23-nck22-heat/README.md) on provisional 2.12.1 kept 1,048,656 BF16 tokens, adaptive MTP up to three and no expert moves. Heat cut 32K from 12.327 to 12.104 s. Stock versus heat tok/s at one and four clients were 187.10/374.02 versus 182.70/372.19 at temperature zero and 199.62/366.64 versus 201.78/377.69 at temperature one. Neither four-client interval excludes zero. On six greedy prompts, steps were no slower (11.269 versus 11.256 ms), but draft acceptance fell from 46.6% to 44.4%. Both orders passed NCK07 against the native trunk over 16 documents. No serving change or load-time order file warranted. Revisit only with new expert kernels or different traffic. Q and F remain separate helper tests.

2026-12-23. [Helper checks Q and F](../../../evidence/2026-12-23-nck22-helper/README.md). Q passed paired quality with 642 experts on the 6900 XT and 31,132 real routes. Mean KL 0.006391, p99.9 0.13605 and top-1 97.00%. F used 44 experts on all 22 layers with unused experts or on four layers. Both maps had zero calibration routes but real held-out work, so the 8.6% and 5.3% greedy solo step losses include service time. Keep stock for decode. The 3% threshold is a screen only. No measured decode loss qualifies for shipping. K, context and prefill remain open.

Gate E 2120.9.1. Adaptive verification width changes floating-point rounding at temperature zero. The real-prompt repeats were 3/4 adaptive, 4/4 fixed and 4/4 undrafted in all three repeats. Gate E keeps the shipped adaptive timing load and adds a separate untimed fixed repeat. Continue C and P for a distinct four-card context option. Keep the three-card config unchanged and report all losses.

## Change Log

- 2026-12-23T03:27:41.876424+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T03:29:20.897686+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-23T06:39:06.373383+00:00 (state-transition): State: pending → in_progress
- 2026-12-23T07:52:52.506748+00:00 (updated-by): Updated: section:notes
- 2026-12-23T09:18:15.820152+00:00 (updated-by): Updated: section:notes
- 2026-12-23T09:18:44.031045+00:00 (updated-by): Updated: section:notes
- 2026-12-23T10:01:25.127540+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-23T10:07:23.421207+00:00 (updated-by): Updated: section:notes
