---
id: RSC58
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-24T18:59:55.181520+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Make a helper card beat copying overflow experts into the engine card

## Description

Owner, 2026-12-25: get an RX 7900 XTX helper to beat keeping the overflow experts in host memory and copying them into the R9700.

In both arms a GPU runs the experts. "Host memory": the experts are stored in host memory, copied into the R9700 and run there. "Helper": they are stored and run on the other card; each layer's activations go there and the results come back through host memory (the host has no peer-to-peer).

Known (KSR12 step 3, qwen4-r9700-iq4r at 1,048,576 tokens, overflow 2,048 MiB): step at 1 client 11.4 ms host memory, about 14 ms XTX helper with prequeue and combine (18.7 without); tokens a second at 8 clients 868-881 against 652-655; time to first token at 32K 365-370 ms against 521-522. The XTX kernel takes about 0.1 ms a call, so the loss is mostly hand-over and waiting. That split comes from old traces and has not been measured directly, and the copy path's own timing has not been traced.

## Steps

1. Deeper analysis and design (bigcherry-3): items 1 to 3 and 5 above, written into this item with predicted savings; ask bigcherry-4 for any card runs needed.
2. Review of the design and the owner is told the predicted result before any build.
3. Implement the changes predicted to pay, smallest first; each with its own before and after.
4. Compare again on the KSR12 layout and on one Flash-Next layout.



**Order after the analysis of 25 December**

1. bigcherry-4, settings only: record expert counts on this layout with all experts counted. Repeat the helper arm with the least used experts from them (S1).
2. bigcherry-4: both arms with the cache at least 95 % full, one client, eight clients, and a 32K prompt. The engine log must show the loan taken back. This is the first real comparison of helper and copying.
3. bigcherry-4: one traced run and one R9700 profile of each arm from step 2, with every request traced, for the missing half of the table in section 2.
4. Replay of recorded Flash-Next routes with 5,700 and 9,200 experts on the R9700 (S3).
5. Owner sees the results of 1 to 4 and decides on S3. S2 is small and can go ahead after step 1 confirms the publish cost.



**Step 2 changed, 25 December** (see section 8). A full cache at 1,048,576 tokens tests prompts only. For replies the cache must be larger, so that experts are really off the card:

| Cache tokens | Overflow | Off the R9700 in decode, cache full | Use |
|---:|---:|---:|---|
| 1,048,576 | 1.9 GiB | 0 | 32K prompt only |
| 1,600,000 | about 7.6 GiB | about 5.3 GiB | replies and prompt |
| 2,000,000 | about 11.7 GiB | about 9.5 GiB | replies and prompt |

Fill the cache first with finished long conversations, then measure with short requests. Leave as much room as the measured requests need. Both arms get the same settings; the helper's budget is the overflow. This also covers the size sweep of item 4.

## Detailed Solution & Technical Design

Analyse before any code.

1. Timeline of one layer in both arms, from one traced run each: when the engine starts and ends each dispatch, when the request is published, taken, finished and seen; for the copy arm, when each expert copy starts and ends and whether the engine ever waits on it. Name what is on the critical path.
2. The floor of the helper path: a kernel that takes no time, with 1 and 8 clients. If the floor is above the copy arm, say which part of the hand-over sets it.
3. Ways to take the wait off the critical path, each with a predicted saving from the timeline: publish earlier and merge later (the same idea as the RSC56 P5 review); work queued ahead in the lane in use (RSC56 section 15 step B); late start of large requests (RSC54); the helper's counter copy (RSC57); fewer or larger hand-overs per layer; which experts the helper holds (most used against least used).
4. Where helpers start to win as the overflow grows: host memory against XTX helper at three sizes, 1 and 8 clients (asked of bigcherry-4 with the KSR12 rerun).
5. State whether the result carries to Flash-Next layouts, where helpers hold far more.

Not in scope: peer-to-peer designs, new compute kernels (KSR12 owns the RX 6900 XT grid fix), production layout changes.

### Analysis, 25 December (bigcherry-3)

Source: the logs and traces of KSR12 step 3, and the code on Radiance 2.13.0. No new runs. Figures marked *estimate* are not measured.

**Result in short.** The KSR12 comparison did not compare a helper with copying. In the host-memory arm nearly all overflow experts sat on the R9700, in cache memory that was not in use. And the helper was given busy experts in place of the least used. Both must be put right before anything can be said about which way is faster.

#### 1. What the two arms really did

**Host-memory arm: hardly any copying during replies.** The cache was nearly empty, and Radiance lends unused cache memory to experts. The log says that 1,312 places (1.94 GiB) can be lent, which is the whole overflow, and that 1,321 different experts were moved onto the card, once each apart from a few. So a step ran with nearly every expert on the R9700. By size the loan shrinks only when the cache is more than about 80 % full (*estimate*).

**Helper arm: that memory stayed empty.** Experts owned by a helper are left out of the lending. The log says 48.5 MiB can be lent. The R9700 had about 1.9 GiB free for experts and still sent the work to the other card.

**The helper held the wrong experts.** It was meant to hold the least used. Its list was made by inverting a count file of rank 0 of a two-card layout, and that file has no counts for experts 128 to 255 of any layer. They looked unused. In the trace the helper got 3.8 of the 8 expert calls of each row, 48 %, with 12 % of the experts. In that count file the least used 25 % of the counted experts get 0.02 % of the calls.

#### 2. One layer, one client

| us a layer | Host-memory arm | XTX helper, prequeue |
|---|---:|---:|
| Whole layer, step time / 40 | 285 | 343 |
| Publish the request | - | 16 |
| R9700's own work after that | not traced | 83 |
| Wait for the helper | - | 52 |
| Helper's kernel | - | 124 |
| Hand-over outside the kernel | - | 12 |

The wait and the publish make 2.7 ms a step. The arms differ by 2.3; the rest is work the R9700 no longer does. On the critical path are the publish and the part of the helper's kernel that outlasts the R9700's own work. The hand-over itself is small.

There is no trace of the host-memory arm and none at 8 clients. The 8-client figures also differ in work: the helper arm drafted 31 to 36 tokens a step, the other 16 to 35.

#### 3. Floor of the helper path, one client

With a kernel that takes no time the wait goes to zero, since 12 us of hand-over fit inside 83 us of own work. The step is then about 11.6 ms against 11.4. **So with a call in every layer the helper cannot beat experts that are already on the R9700, whatever its kernel does.** It can only win against experts that must be copied, or by not being called.

The publish is paid even when a layer has no work for the helper: the kernel copies the rows to host memory before it looks at the routes.

#### 4. Changes and predicted results (all *estimates*)

| # | Change | Predicted, one client | Size |
|---|---|---|---|
| S1 | Give the helper the experts that are really least used, from counts of this layout | 13.7 to at most 12.0 ms: nearly no calls, the publish remains | Settings |
| S2 | Look at the routes first; copy rows only when a helper gets one | 12.0 to about 11.5 | Small, one kernel |
| S3 | Let unused cache memory hold helper-owned experts too. The helper is called only for experts that are not on the R9700 | Same as the host-memory arm while the cache is not full, at any overflow size that fits in the loan | Large |
| S4 | One lane queued ahead (RSC56 step B); RSC57's fix | No gain on this layout at one client | Planned elsewhere |

Not proposed: hiding the wait behind the next layer, since the next layer needs this layer's sum. Splitting a request into more hand-overs costs a publish each.

#### 5. Where a helper starts to win

From the same counts, for a step of 8 rows, with the least used experts off the card. A copy is taken as 1.52 MiB over the R9700's x4 link, 0.23 ms, with nothing else running beside it. A helper call is taken as 57 us for each layer that needs one, plus up to 0.6 ms a step for publishing until S2.

| Experts not on the R9700 | Share of calls | Copying, ms a step | Helper, ms a step without publishing |
|---|---:|---:|---:|
| 12.5 % (1.9 GiB, this layout) | about 0 | about 0 | about 0 |
| 30 % (4.6 GiB) | 0.07 % | 0.4 | 0.1 |
| 35 % (5.3 GiB) | 0.2 % | 1.2 | 0.3 |
| 40 % (6.1 GiB) | 0.4 % | 2.6 | 0.5 |
| 50 % (7.6 GiB) | 1.4 % | 8.5 | 1.4 |

So at 1.94 GiB neither way costs anything in decode, and **no helper can beat the host-memory arm there; a tie is the best result.** From about 5 GiB off the card the helper should win, and clearly at 7 GiB. The counts cover half of the experts and one kind of text. Text that spreads its calls more evenly moves the point down. Prompts and 8 clients call more experts and also move it down; not estimated.

#### 6. Flash-Next

The hand-over figures carry over, the comparison does not: its experts do not fit on the R9700 with any cache.

**S3 matters most there.** flashnext-4gpu keeps 8.68 GiB for the cache and can lend 77 MiB of it. While the cache is little used, the rest is idle. It would hold up to about 3,500 more experts beside the 5,700 on the card. With those on the R9700, fewer requests go to the helpers. The upper bound for one client is the whole time spent publishing and waiting, about 3 ms of a step of 19.4. The real saving needs a replay of recorded routes with 5,700 against 9,200 experts on the card. More work on the R9700 can also cost time, so the replay must count both sides.

#### 7. Design of S3, for review after the replay

1. A helper-owned expert stays in the helper for good. The engine may also hold a copy in lent memory. The helper is the fallback in place of host memory.
2. For each expert one bit in card memory says whether the helper computes it: owned by a helper and not on the R9700. The publish step and the masking of the R9700's own work must read the same bit in the same step, or a route is computed twice or never.
3. The bit changes only where Radiance already updates its expert addresses, in order on the card's queue: after the copy is complete when an expert arrives, before its memory is given back when it leaves.
4. Giving memory back needs no copy, as the helper still has the expert.
5. The copies come from host memory, so the engine keeps those experts there as well: up to 1.9 GiB of RAM for Qwen4, about 8.6 for Flash-Next. The start must count it.
6. Which experts to borrow: the busiest by the engine's own live counts, as for other lent experts today.

Risks: a route computed twice or lost (needs a test that counts every route once across a change); slightly different replies, since the same expert may run on either card; the loan must give way when the cache grows, which is where RUM76 found its fault.

To check before building: whether the engine's expert mover can take units that the planner today marks as never read here.



#### 8. Correction, 25 December: working memory is lent as well

Sections 1, 4 and 5 count only the cache as lender. The engine also lends its working memory (the activation arena) while steps are small. On qwen4-r9700-iq4r the log gives 2.25 GiB for steps of up to 256 tokens. That is more than the whole overflow of 1.94 GiB, **whether the cache is full or not**. This replaces the statement that the loan shrinks above 80 % cache use.

What follows:

- At this size replies never need an expert from host memory. A full cache at 1,048,576 tokens would show no copying in decode. Only prompts take the working memory back.
- The sizes in section 5 are experts really off the R9700. The overflow in the plan must be 2.25 GiB larger for the same effect: a helper should start to win in decode at about 7 GiB of overflow with a full cache, not 5 (*estimate*).
- S3 gains more than stated. flashnext-4gpu could lend 1.46 GiB of working memory in decode, also with a full cache, and is held to 77 MiB for the same reason as with the cache.

**No setting turns lending off** (searched in 2.13.0). A finished conversation counts as holding its cache only while the RAM cache is off. This layout has it off ("kv tiers: off" in the log), and entries then stay until the space is needed.



#### 9. Correction, 25 December: every helper arm so far held the busiest experts

Step 1 was repeated with counts of this layout. The XTX helper still took 13.2 to 13.5 ms a step at one client, not the predicted 12.0 or less, and served 3.2 of the 8 expert calls of each row.

**Cause.** The owner map first reserves the busiest experts for the engine, 9,019 here (`engine_resident_units`), and the helper gets the rest. So a plain count file already gives the helper the least used ones. The file was inverted, as this item advised, and the rest was then the busiest. The missing counts named in section 1 made it worse but were not the main cause.

**Proof.** The 1,221 experts in the owner map of the new XTX arm take 32 % of the calls in the new count file. The least used 1,221 take 0.5 %.

**What it changes**

- S1 is untested. Give the helper the plain count file, form `counts`, and check its share of calls in the owner map before measuring: about 0.5 %. The prediction stays at 12.0 ms or less.
- All helper arms of KSR12 step 3 and of the first repeat here are void as a comparison. The host-memory arms stand.
- **Section 5 is too favourable to copying.** Its counts missed half of the experts and one kind of text. With all experts counted over code, documents, chat and random words, calls are spread more evenly:

| Least used experts | Share of calls, section 5 | Share of calls, new counts |
|---|---:|---:|
| 12.5 % (the overflow of this layout) | about 0 | 0.5 % |
| 30 % | 0.07 % | 4.3 % |
| 35 % | 0.2 % | 6.1 % |
| 40 % | 0.4 % | 8.2 % |
| 50 % | 1.4 % | 13.9 % |

The engine moves experts to follow the text, which this table does not show, so no new crossover is given here. The full-cache arms decide it.

#### 10. Result, 25 December

Evidence: `docs/evidence/2026-12-25-rsc58-xtx-helper/`. With the helper holding the least used experts:

- **1.6 million cache tokens, filled:** the XTX helper wins in every case that can be compared. One client with a fixed window of 3 drafts: 11.01 against 13.83 ms a step, two starts each. 8 clients: 736 and 748 against 338 and 346 tokens a second. First token of a 54K prompt: 7.6 against 31.4 s.
- **1,048,576 tokens, the shipped size:** no gain in decode. The helper is 1.6 ms a step slower with a nearly empty cache and equal after a 54K prompt.
- **What prevents a gain there:** the hand-over, about 39 us in every layer and 1.55 ms a step, also in layers without work for the helper.
- The prediction of 12.0 ms for S1 was wrong; 12.7 was measured. S2 is now estimated at 0.6 to 0.7 ms a step.

S2 and S3 move to RSC62, "Unused memory of the engine card holds helper-owned experts too", with a replay as first step. No layout changes: at the shipped cache size the helper does not pay.

## Code Samples & Guidance



## Files



## Validation

Same build, settings and prompts in both arms, order host, helper, helper, host: step time at 1 client, tokens a second at 8, time to first token at 32K, engine wait per call and helper kernel time per call. Replies unchanged; no layout that does not use helpers changes.

Done on 25 December. The reversed order (helper, host, host, helper) was used for the last check with a fixed draft window; before that draft length differed between the arms and one-client steps could not be compared.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] A measured per-layer timeline of both arms
- [ ] The helper path's floor measured
- [ ] Each proposed change has a predicted saving and, if built, a measured one
- [ ] Either the XTX helper beats the copy arm on step time and 8-client throughput with no regression elsewhere, or the part of the hand-over that prevents it is named with its cost and the owner decides

## Notes

KSR12 step 3 (docs/evidence/2026-12-24-ksr12-step3-arms) states that the helper holds the least used experts and calls the other arm host memory. Both need a correction there; its measured times stand. The runs on qwen4-tp2-xtx-iq8r-r9700-helper with the same inverted list have the same fault.

2026-12-25, closed. The question is answered on the cards (docs/evidence/2026-12-25-rsc58-xtx-helper, #3778): with experts that no longer fit, an RX 7900 XTX helper beats copying them (11.01 against 13.83 ms a step; 736 to 748 against 338 to 346 tokens/s with 8 clients). At the shipped cache size all experts fit and the hand-over costs 1.55 ms a step, named by part. The owner has been told. No layout changes. S3 (idle memory of the engine card) is RSC62, parked. S2 (skip an empty publish) is recorded there.

## Change Log

- 2026-12-24T18:59:55.181520+00:00 (created-by): Created by agent
- 2026-12-24T19:00:06.097265+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-24T19:04:27.245854+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:notes
- 2026-12-24T19:07:23.569206+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-24T21:43:52.984866+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T09:35:30.676132+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T10:19:10.193856+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.313290+00:00 (state-transition): State: pending → completed
