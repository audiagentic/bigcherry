---
id: RSC56
order: 14
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T11:33:50.499528+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P2
work: L
---

# Expert helpers: faster prompts and more clients, first on two XTX with the R9700 and RX 6900 XT as helpers

## Description

**Queued, 29 December 2026.** Two helper lanes are in production (#4024), `small-lanes: auto` is available (#4028) and the lane budget is fixed (#4030). Still open: two pieces of a prompt at once (P5), the expert order for the slowest helper (P2, P7; the RUM57 ranking already took most of it on flashnext-4gpu), the XTX kernels (P6) and the RAM cache return on this layout.

Since 28 December 2026 this item also holds, at the end of the notes: clients sharing the helpers, prompt pieces and overlap, smaller results, where results are combined, spare engine memory, the precision planner and three-bit experts.

Owner, 2026-12-24: "We should be trying dual xtx with the other cards as helpers and optimizing for performance". Second direction the same day, through the lead: much more is expected from the two XTX with helpers, so no prompt speed counts as a ceiling unless we can say what sets it.

The layout exists as a test layout: `flashnext-tp2xtx` (XTX pair as engine, R9700 as head helper, RX 6900 XT as tail helper). The layout to beat is `flashnext-4gpu` (R9700 as engine, the other three as helpers). This item takes over step 8 of RSC50.

### Where it stands

Main of 24 December, two starts each in the order A B C C B A, mean of the two. Compilers ran for a while during both starts of the two XTX with both helpers and during the first with the R9700 only. The repeats agree within 3 % on prompts and mostly within 5 % on decode; the widest is 13 % (two XTX with both helpers, code, 4 clients).

| Measure | flashnext-4gpu | two XTX, both helpers | two XTX, R9700 only |
|---|---:|---:|---:|
| 1 client, ms a step (words / code) | 19.4 / 19.4 | 21.3 / 20.4 | 20.0 / 19.7 |
| 4 clients | 44.1 / 49.6 | 45.8 / 49.7 | 45.2 / 48.8 |
| 8 clients | 55.5 / 68.4 | 54.8 / 61.5 | 52.9 / 58.8 |
| Cold prompt, 26,279 tokens | 3,560 tok/s | 2,790 | 2,740 |
| Cold prompt, 222,548 tokens | 3,530 tok/s | 2,700 | 2,530 |

Decode is about level at one and four clients and better on two XTX at eight. Prompts are what is missing.

### What limits prompt reading (measured, step P1)

One cold prompt of 32,815 tokens took 13.6 s, 2,410 tok/s, or 17.9 ms a layer for each 2,048 tokens. That is slower than in the table because this text used other experts. The profile accounts for all of it:

| Part, ms a layer | Mean of both ranks | Note |
|---|---:|---|
| Waiting for the helpers | about 4.8 | booked under `all_reduce` and `moe_mailbox_add` |
| of which: RX 6900 XT later than the R9700 | 2.2 | in 28 of 48 layers |
| Exchange between the XTX | about 3.6 | 1.4 to 1.8 separate, 2.0 to 2.2 inside the fused write |
| Reading and mixing the hidden state (`hc_read`) | 2.7 | |
| Dense matrix work (`gemm_nt_q`, `gemm_nt`) | 1.9 | |
| The pair's own experts | 2.6 | |
| Attention and the rest | 1.9 | |

**The exchange is not the largest item; waiting for the RX 6900 XT and the R9700 is.** The two ops that look like exchange take 5.9 ms a layer in the 48 layers, but only 2.2 ms in the four layers without a helper. Across the layers their time follows the RX 6900 XT's (correlation 0.96). The rank that waits in one op makes the other rank wait in the next.

**Text decides how slow the RX 6900 XT is.** In the comparison runs it served 1.6 % of the expert work. For this prompt it served 6 %, up to 5,000 routes in one layer, and took up to 14 ms there. Without that the prompt would run at about 15.7 ms a layer, close to the 15.1 of the comparison runs.

The limits, in order:

| Limit | ms a layer | tok/s |
|---|---:|---:|
| Text that suits the expert ranking | 15.1 | 2,800 |
| Text that does not | 17.9 | 2,400 |
| All waiting and exchange hidden, present kernels and split | 9.1 | 4,700 |
| The same with more expert work on the R9700 | about 8 | 5,300 |

**This replaces the limit of 6,900 tok/s stated on 24 December.** That figure took 4 ms for the pair's other work from an old profile. It is 6.5 ms. Past 5,300 tok/s only faster kernels help, `hc_read` and the dense matrix work first.

### Two findings that set the order for decode

1. **The expert ranking does not fit all traffic.** The heat file was recorded on flashnext-4gpu with code and documents. It matters for prompts as well, as shown above.
2. **Only one client gets the fast hand-off.** The pre-queued lane takes at most 4 rows: one sequence with three drafts. Four clients send 16 rows and eight send 32, and both take the slow path. For one client on flashnext-4gpu, pre-queueing cut a step from 42 to 19.5 ms.

## Steps

**Owner, 26 December 2026: the work is about adding features, not about layouts. This list replaces the order below; the tables stay as the record of the estimates.**

| Step | What it adds | State |
|---|---|---|
| Decode 2 | The helper's lanes queue ahead (#3832), key `small-lanes` (#3842) | Merged, with the key; 12 fresh starts done (RSC57). No layout states two lanes (section 16) |
| P5 | Engine and helper code: two pieces of a prompt at once | Next, codex-rum64-212 |
| P2, P7 | Owner planner: the coldest experts on the RX 6900 XT, more work on the R9700. Needs decode 3's recording | Deferred |
| P6 | Faster `hc_read` and dense matrix kernels on the XTX | Deferred |
| Decode 8 | Proof that a conversation returns from the RAM cache on this layout | Deferred, with a start that is needed anyway |
| Decode 10 | 16/8 rows for two XTX | Merged as an experiment (#3798) |

Dropped, settings or comparisons only: P4, decode 4, 7, 9 and 11. A code step is shown on a card against the build before it, not against flashnext-4gpu.

Each step is its own run or PR and keeps the best setting so far. Gains are estimates until measured.

### Prompts

The sums start from 15.1 ms a layer (2,800 tok/s) for text that suits the ranking. Section 13 of the design has the arithmetic from the profile; where it differs from section 12, section 13 holds.

| # | Step | ms a layer after it | tok/s | Needs | Owner |
|---|---|---:|---:|---|---|
| P1 | Profile and helper trace | 17.9 on that text | 2,400 | Done, 25 December | bigcherry-4 |
| P2 | Keep the RX 6900 XT from setting the pace: give it the experts that stay cold on every kind of text, with a limit for each layer | 15.1 on any text | 2,800 | Recorded routes of several kinds of text; owner planner | bigcherry-4 records, bigcherry-2 builds |
| P3 | Split a request to the R9700 in two halves, so its transfers run beside its compute | - | - | **Dropped, 25 December: measured, gains at most 0.4 ms (section 14)** | - |
| P4 | Exchange in four pieces, both directions at once (section 5) | 14.4 to 14.8 | 2,850 to 2,950 | Tuning run | bigcherry-4 |
| P5 | Two pieces of a prompt at once (section 6), with separate copy queues in the helper (section 14) | 10.5 to 11.5 | 3,700 to 4,050 | One patch and one helper change, after RUM73 | codex-rum64-212 |
| P6 | Faster `hc_read` and dense matrix work on the XTX | 1 ms less for each 22 % taken off the two | 4,100 to 4,500 | A bound for each kernel first | codex-nck13, proposed |
| P7 | More expert work on the R9700 (section 3) | about 1 ms less, only after P5 | up to 5,300 with P5 and P6 | Owner planner | bigcherry-2 |

flashnext-4gpu reads 3,560 tok/s, and 3,380 on the P1 text (one run). **Only P5 passes it.** So P5 is the step that decides whether two XTX can take the place on prompts, and it comes as soon as RUM73 is in, before P4 if need be.

Dropped as a prompt step for now: whole experts on each XTX. The pair's experts take 2.6 ms and finish while the helpers still work, so a faster form gains nothing before P5.

### Decode, cache and the rest

| # | Step | Expected gain | Needs | Owner |
|---|---|---|---|---|
| 1 | Baseline: three layouts, two starts each | - | Done, 25 December; evidence to be written | bigcherry-4 |
| 2 | Hand-off at 4 and 8 clients: pre-queue 16 and 32 rows | Largest for decode | A lane setting now, then one new config key and RSC54's delay fix | bigcherry-4 |
| 3 | Expert ranking recorded for this layout | Decode, and the input for P2 and P7 | Recording | bigcherry-4 |
| 4 | Wider prompt steps | Small: fixed costs only, about 3 %. flashnext-4gpu gained nothing from 4,096 | Settings only | bigcherry-4, last |
| 7 | Drafting: adaptive depth, depth 4, block verification | 0 to 10 % tok/s, by load | Settings; ENG22's rules | bigcherry-4 |
| 8 | RAM cache: prove a conversation returns from RAM | A returning chat in about a second in place of a full re-read | One run | bigcherry-4 |
| 9 | Prompt steps between decode steps (`prefill-interleave`) | Shorter pauses for running replies; no speed gain | Settings | with step 7 |
| 10 | 16/8 cache | Owner's default format; costs some speed at most | RSC46 step 3: two rows to merge, three to write | codex-nck13, proposed |
| 11 | Final comparison and the owner's decision | - | Steps kept from above | bigcherry-4, bigcherry-1 |

Two small steps for every layout with helpers, from the survey of 27 December. Neither is measured. Any repeatable gain ships.

| # | Step | Expected gain | First test | Owner |
|---|---|---|---|---|
| 12 | Hand-off kernel: read routes and owner map before, or beside, the copy of the activation to host memory. Today the copy comes first, and reads of host memory queue behind it | At most the shorter of the two, about 0.3 ms a decode step over 40 layers | Saved requests of 8 and 16 rows on the engine card: today's order, routes first, half the waves each. Same routes, bytes and heat counts, and the helper sees the request earlier | codex-nck13, after GLM15 step 6c2 |
| 13 | Check the helpers' completion words side by side instead of one after another | Up to two checks a layer with three helpers; unknown | Three finished requests: does the wait kernel get shorter? Then a late first, a late last, a stale ticket and a failed status | codex-nck13, with step 12 |

Not taken from the survey: combining a 256-row part of a prompt before all helpers are done. It helps only when a helper has no route in that part. With ten routes a row, a helper with 1 % of the routes has one in practically every part.

**When to stop.** There is no speed at which prompt work stops. A step is dropped when its own bound fails. After P5 the owner sees the figures again, next to flashnext-4gpu with the gains that also apply there.

## Detailed Solution & Technical Design

### 1. Baseline, the run to do first

Three arms, order A B C C B A, one start each, same day, same release, stock power:

- A `flashnext-4gpu`
- B `flashnext-tp2xtx`
- C `flashnext-tp2xtx-r9700`

All at 524,288 shared tokens, `yarn:2`, 8/8 cache, three drafts, and `prefill-interleave: 0` in all three (4gpu states 0; the others would take `auto:0.25`). Each start:

1. 1, 4 and 8 clients, 256 tokens in and out, three repeats: with the usual generated text, and with text from the repository's code and documents.
2. Cold prompts of 32K and 128K tokens, alone.
3. The routing histogram, kept after the stop. Today only the ones of the measuring start remain in the run folder.
4. From each helper log: requests and routes by lane. From the engine: experts moved, experts read from host memory. Free memory of every card.
5. In one more start of B: an op profile of a 32K prompt and of 8 clients, for steps 3, 4 and 6. Profiling slows the run, so it is not used for speed.

What it settles: whether the RX 6900 XT helps this layout at all. It takes the experts the pair has no room for, but every step waits for the slowest card, and its fixed cost a request was about 190 us in November against 105 on an XTX. If C beats B, the 6900 XT stays idle until step 10 needs its memory. The owner is told so.

The two layouts use different model files (experts in the same format, trunk in 8-bit integer for the XTX). Speed can be compared; quality needs step 11.

### 2. Hand-off at 4 and 8 clients

The helper has up to four small lane classes. bc-serve sets one: drafts + 1 = 4 rows. A lane always runs its full row count, so one 32-row lane would slow a single client.

a. *Settings, same day as step 1.* On the better of B and C: `handoff.small-rows: 16` at 4 clients and `32` at 8. This gives the upper limit of the gain. If neither beats today's setting beyond the spread, drop b and look at c alone.

b. *Config key* `x-bigcherry.handoff.small-lanes`, a rising list of at most four. Default derived: drafts + 1 times 1, 2, 4 and 8 sessions, up to max-num-seqs, so 4, 8, 16, 32 here. The derivation must use the largest draft depth in use. The planner already counts lane memory from this list. More pre-queued chains may bring back the delay in c, so b ships only with c.

c. *RSC54's open point.* While small lanes are armed, a large-lane call started about 250 us late in the Qwen4 trace. RSC54 owns the fix; with b fewer steps use the large lane at all.

Also check, from the helper log, which kernel serves 5 to 32 rows. flashnext-4gpu took 39 to 40 ms at 4 clients in November and 50.5 now. Prompts and drafting texts differ between those runs, so it may be nothing; run November's prompts once on the current release to find out.

### 3. Which card holds which experts

The engine keeps the hottest experts that fit, the R9700 takes the next ones up to its budget, the 6900 XT the coldest. At 524,288 tokens: about 10,340 on the pair (each expert split over both cards), 11,706 on the R9700, 2,966 on the 6900 XT, none left in host memory. The planner counts bytes and heat. It has no notion of how fast a card is.

a. *Recording.* Record heat on this layout with code, documents and chat text, and keep a held-out part. Report the share of routes each card gets on the held-out part under the old and new ranking. Use the new file if the pair plus R9700 predictions come within 5 points of the logs. Otherwise the ranking is not the cause and step b must not rely on it.

b. *Split by time.* The helper receives a row once, whatever the number of its experts, so giving the R9700 hotter experts adds no link traffic. It does add kernel time there. Choose the split that lets each layer finish soonest:

- From the profile of step 1 fit, for each card, a fixed cost a request, a cost for each expert touched and a cost for each row.
- Simulate prefill (2,048 rows) and decode (4, 16, 32 rows) from the held-out routes.
- Start from today's plan and swap experts between the pair and the R9700, within the same bytes, while the finishing time falls. Weight prefill and decode by the measured share of time.
- Go on if the simulation gives a gain on one phase and costs none on the other. RHP17 was given up partly because no such bound existed.

The Qwen4 sweep of 24 December is the warning: a helper given nearly all experts made one client take 19.0 ms in place of 10.4. Flash-Next differs, since its experts do not fit on the pair, but more on the helper is not better by itself.

c. *Live moves* stay off. The policy refuses two engine cards (RHP20). It becomes worth building only if a and b show that a good static split goes stale between workloads.

**Memory order.** Experts come before cache (RSC53). The pair needs its own room for: static weights 4.2 GiB, work memory 1.7, cache 4.5 at 524,288 tokens, experts 12.3. The 6900 XT still has about 6.9 GiB of its budget free, room for about 2,900 more experts.

### 4. Wider prompt steps

`prefill-span` lets a prompt alone in its step carry several checkpoint intervals. On two cards the engine then reads each expert once for the whole step (`prefill-span-pass: step`, its default). No config of ours uses it.

- Setting: `max-num-batched-tokens: 4096`, `checkpoint-interval: 2048`, `prefill-span: 2`. Not wider: a helper lane takes 4,096 rows.
- Control: 4,096 rows with today's interval of 4,096 and no span. If it does as well, take the simpler one.
- Cost: more work memory, about 1.7 GiB a card at the measured rate. While steps are small the engine lends it to the experts. Record experts moved and decode after a long prompt; no decode loss is allowed.
- First check that the helper path accepts a 4,096-row step on two engine cards. A start and one 32K prompt show it.

### 5. Exchange

Two cards exchange through host memory; there is no direct path. A 2,048-row exchange took about 1.7 ms in November, and a prompt step has 97. Run the engine's own tuning for two XTX with four to eight pieces, single issue and both directions at once, the settings that saved NemoChonk 15.6 % on three cards. They tune the separate exchange, `all_reduce`. On two cards most exchanges here run inside the fused write, so first list which op serves each exchange, and tune that one. `tp-wire: exact` stays: no lossy wire.

### 6. Pipelined prompt reading on two cards

**Why it never happens today.** The model code pipelines a step only if the step spans more than one interval, there is more than one engine card, and the blocks do their own exchange at wide steps. On two cards the exchange is fused into the write of the hidden state for every step size, so the third condition never holds.

**One part is already separate.** On layers with a helper, the expert block already does its own exchange, since the helper's rows must be added first. Only the attention half of those layers, and the few layers without helper experts, are fused.

**The change** (one patch, rows in Code Samples):

1. On two cards, with `pipelined-prefill: on` and a span above 1, declare the fused write and the fused gather only up to decode and verify rows, as four cards already do. Decode keeps its path and its speed.
2. The existing pipelined step then runs: two pieces of 2,048 rows, each piece's exchange beside the other piece's compute.
3. The fused forms are asked for in several places (write, gather, the embedding, the block before). All must use the same limit, or an exchange is done twice or not at all. The test in Validation counts them.
4. Helper: a piece is published and merged on its own, so one step sends two requests a layer. The mailbox allows it, since passes already work that way, but this has not run on two cards.
5. `auto` stays off, so no other layout changes.

**It excludes step 4's gain.** A pipelined step runs the experts a piece at a time. The engine turns the whole-step pass off by itself. So step 6 must beat the best of step 4, not today's setting.

**Computed gain.** A 2,048-row step took 1,263 ms in December. At 22.5 % exchange, 284 ms can overlap.

| Share of the exchange hidden | 30K prompt | tok/s |
|---|---|---|
| none (today) | 18.6 s | 1,620 |
| 70 % | 15.7 s | 1,920 |
| all | 14.4 s | 2,090 |

The fused write saves one pass over the hidden state, well under 1 % of the step by size, so giving it up is not the risk. The exchange running beside compute slows both, which is why 70 % is assumed. Glimmer on the same two cards went from 21.8 to 15.6 s, more than this, but its exchange share was larger.

**Qwen4 on two XTX has the same limit.** `qwen4-tp2-xtx-iq8r` never pipelines a prompt for the reason above, and it sets no span. The patch would reach it through its layout. First test, no code: the exchange's share of a cold 32K prompt there, from one step trace. Then off, on, on, off with the patch. It has no helper, so it can be tried before the helper queues exist, and it is the simpler first user of the patch. Not measured; Flash-Next's share would give 8 to 16 %.

**Bound before any code:** from step 1's profile take exchange time and compute time of a step as they are now. Build it only if 70 % of the exchange is at least 10 % of the best prompt time after steps 3 to 5.

### 7. Drafting

Flash-Next drafts with a serial head, fixed at three. Order, each against fixed three:

1. `draft-depth: adaptive` with `draft-depth-load`. It needs row-by-row or path verification and cannot be combined with block verification.
2. Fixed depth 4. The pre-queued lane must follow to 5 rows, or one client falls back to the slow path.
3. `draft-verify: block` with fixed depth. Its gain shows only at temperature above 0 (Glimmer: 5 to 9 %), greedy speed is unchanged. The engine code accepts it for a serial head with coupled drafting, which it switches on; no run has shown it on this model.

The best of 1 and 3 is kept, by load. Report accepted tokens a step beside ms a step. bigcherry-4's ENG22 run on flashnext-4gpu can answer 1 and 2 for both layouts, except the lane width.

### 8. RAM cache

The tier starts with 12 GiB on both layouts and says it copies finished conversations. No run shows one coming back. Test in Validation. Snapshots limit it as well: 72 slots at one each 4,096 tokens; RSC44 replaces that count.

### 9. Interleave

`0` reads a new prompt without pause and running replies stop meanwhile. `auto:0.25` gives them a quarter of the time. At about 1.2 s a prompt step this layout pauses longer than flashnext-4gpu, so it needs it more. Measure the longest gap in seven running replies while a 32K prompt arrives, and that prompt's first token, at 0, auto:0.25 and auto:1. RUM66 sets the choice.

### 10. 16/8

Missing: five cache rows for the XTX, 12 queries a cache head, page size 4 (prefill, decode, gated decode, two stores). The two store rows are shared with Qwen4's work. Then `flashnext-tp2xtx-bf16i8`. flashnext-4gpu grew from 8.68 to 12.08 GiB of cache for this. In proportion each XTX needs about 1.8 GiB more, so about 1,500 experts move, and the 6900 XT has room for them. flashnext-4gpu at 16/8 has no such room beyond 862,444 tokens. This is the one clear use of the 6900 XT here.

### 11. Decision

Final A B B A of the best form against flashnext-4gpu with every setting that helped it too (steps 2, 3a and 7). Quality: replay one recorded expert route in both, as plain scores cannot rank cache formats on this model. RSC50 decides the place: at least as fast at 1, 4 and 8 clients and for a cold prompt. If it wins on decode only, the owner chooses with the figures.

### 12. Prompt speed: the arithmetic and the structural steps

This section replaces the figures in sections 4 and 6, which start from a step of 1,263 ms. A step now takes about 730 ms. The change described in section 6 still stands.

tok/s = 2,048 rows / (48 layers x ms a layer).

**Rates used**

| Quantity | Value | Source |
|---|---|---|
| Expert work of an XTX as helper, 2,048 rows | 0.56 ms + 0.24 us a route | fit over 572 calls, 2026-12-16 |
| Expert work of the 6900 XT | 1.70 ms + 1.91 us a route | same |
| Expert work of the R9700 as helper | not measured; the XTX rate is assumed | P1 measures it |
| Routes in a layer | 20,480: pair 13,100, R9700 7,050, 6900 XT 340 | helper logs of the new run |
| Host link | XTX 13.3 GB/s each way, R9700 6.9, 6900 XT 3.5 | earlier link measurements |
| Rows to a helper, rows back | 5.4 MB, 10.5 MB | 8-bit in, bf16 out |

**The expert part, as it should be.** The pair holds each expert in two halves, so each XTX does half the work of 13,100 routes: 0.56 + 0.24 x 6,550 = 2.1 ms. The R9700 needs 0.56 + 0.24 x 7,050 = 2.3 ms, the 6900 XT about 2.4 ms. The cards are therefore already balanced on paper, and a new split alone would gain little today. What takes 7 ms must be one of these:

| Suspect | Size if true | How P1 shows it | Answer |
|---|---|---|---|
| The pair's half-width expert kernel is slower than the helper's. In November it took about 9.6 ms a layer for about half the routes | up to 5 ms | expert kernel time on the pair | a |
| The R9700 sends, computes and returns one after the other: 0.8 + 2.3 + 1.5 ms, and its link halves while the first XTX reads host memory (3.4 GB/s measured) | 2 to 4 ms | helper stage times against the engine's wait | b |
| The large lane starts late: 0.25 ms seen in RSC54 | 0.25 ms | request time against helper start | c |

**a. Whole experts on the pair.** Today both XTX touch all of the pair's routes at half width. Every route's sorting, scale handling and input read is then done twice. With whole experts each card serves about 6,550 routes at full width, as a helper does. The mode exists (`expert-split`) and qwen4-tp2-xtx-iq8r uses it with the same model code. Open points: whether it accepts Flash-Next's W4 experts together with helpers, and decode. With few rows one card may get more routes than the other: about 26 local routes at four rows split 13 and 13 on average, but often 16 and 10. Decode may not lose, so if it does, the split form stays for small batches only where both forms fit in memory, or the kernel is improved instead.

Smallest test, one XTX, no server: the shipped expert kernel on recorded routes, 13,100 at half width against 6,550 at full width. If half width is within 15 %, drop a and look at the kernel itself with its trace.

**b. The R9700's transfers beside its compute.** The return path already works in pieces: rows are published as they finish and added by the CPU. The way in does not: the helper starts when all 2,048 rows are there. Change: the engine publishes the request in four pieces of 512 rows, the helper sorts and computes a piece while the next one arrives. Its window falls from about 4.6 ms to the longest single stage plus one piece, about 3 ms. Expert kernels work better on many rows of one expert, and four pieces lose part of that, so test 512 against 2,048 rows on the R9700 first. This helps flashnext-4gpu too.

**c. Pre-queue for the large lane.** Pre-queued steps have a fixed row count, and a prompt step is nearly always exactly 2,048 rows. One pre-queued entry at that size saves the start delay: 0.25 ms of 15.2, about 1.6 %. Do it with step 2's lane list, not before a and b.

**d. Helper wait beside the exchange.** After the expert part the pair first adds the helper rows and then exchanges. The pair could exchange its own part while the helper still works, and each card could then add all helper rows itself. That hides up to 1.7 ms of exchange behind the wait and costs 0.4 ms of extra reading. It changes the order of the additions, so results differ in the last bit; by the owner's rule on lossy speedups it needs the quality check of section 11. P4 hides the same wait without changing any result. So d is only a fallback if P4 fails.

**P4, two pieces at once.** With P2 and P3 done a layer has about 6.2 ms of work on the pair, 1.9 ms of exchange and 1 to 2 ms of waiting. Two pieces in turn let the pair compute one while the other is exchanged or at the helpers. Exchange beside compute slows the XTX by 13 to 19 % (NCK24). So 6.2 becomes 7.0 to 7.4 ms, and with some of the wait left 7.5 to 9 ms is expected. On Glimmer with the same two cards the same method cut a 32K prompt by 28 %. The helper lane must take the second piece's request while the first is running; today it handles one large request at a time.

**P5, split by time.** Once the pair computes without pause, it is the busiest card, and moving expert work to the R9700 shortens the step. Both finish together when the pair keeps about 28 % of the routes: 4.1 + 0.56 + 0.12 x 5,700 = 5.3 ms, and 0.56 + 0.24 x 14,700 = 4.1 ms on the R9700. That needs the hottest experts on the R9700, which slows decode at one client (Qwen4: 19.0 in place of 10.4 ms). So P5 needs its own bound on decode, and may end between 5.3 and 6.2 ms.

**flashnext-4gpu gains as well.** It has no exchange. With b its 11.9 ms a layer could fall to about 8 ms (5,400 tok/s), and with the same two-piece method further. The two XTX therefore win on prompts only with P4, or if P1 finds a fault of their own. The owner should see both layouts after P3.


### 13. What P1 showed, and the steps that follow from it

Source: op profile and helper trace of one prompt of 32,815 tokens, 25 December, two starts (13.69 and 13.49 s). The op times of a rank add up to 13.8 s, so nothing is missing. The figures include about 2 % decode.

**How waiting was separated from exchange.** Layers alternate: the publishing rank waits in `moe_mailbox_add`, then both meet in `all_reduce`, where the other rank has been waiting. So the sum of both ops was taken for each layer and set against the helper trace of the same layer:

| Layers | Count | Sum of both ops, ms |
|---|---:|---:|
| No helper experts | 4 | 2.2 |
| RX 6900 XT done no later than the R9700 | 16 | 3.8 |
| RX 6900 XT later | 28 | 7.6 |

If the 28 layers behaved like the 16, the mean would fall from 5.9 to 3.7 ms. The trace field `wait_us` (5 to 9 us) does not show this wait and must not be used for it; the trace's `local_us` (6.2 ms from publish to wait) contains it.

**Helper rates, fitted over 704 calls each.** RX 6900 XT: 2.0 ms + 3.6 us a route for the whole request, of which compute 1.4 ms + 2.6 us a route. R9700: compute 1.3 ms + 0.1 us a route, plus 0.7 ms copy in and 1.4 ms write back that hardly depend on routes. So a route costs almost nothing on the R9700 and a great deal on the RX 6900 XT.

**P2, the RX 6900 XT.** Today it owns the 2,966 experts at the cold end of one recorded ranking. Which experts are cold depends on the text. Rule for the planner:

- Input: routes for each expert and layer from at least four kinds of text (code, documents, chat, random words), one kind kept back for the test.
- For each layer, the RX 6900 XT may own experts only while 2.0 ms + 3.6 us x routes stays below the R9700's 4.3 ms on every kind of text: about 640 routes in 2,048 rows, 3 % of a layer. Experts are ranked by their worst share over the texts, not by the mean.
- Layers may give it different numbers of experts. The total must still leave no expert in host memory.
- Test: the kept-back text must stay below the limit in at least 44 of 48 layers. On cards: this prompt and the comparison prompt within 5 % of each other; decode no slower.
- If no such split exists, the choice is the R9700-only form with fewer experts in host memory, or a smaller cache; say so with figures.

flashnext-4gpu uses the same card as a helper and may have the same weakness on such text. Run this prompt there too; the 3,560 tok/s comes from one kind of text.

**P3, the R9700 in pieces** (section 12 b). It is the pace of 16 layers today and of all after P2. Its window is 4.3 ms: 0.7 in, 2.2 compute, 1.4 out. With pieces about 3 ms. The wait that can go is the 1.6 ms between 3.8 and 2.2.

**P5, two pieces at once.** Compute of the pair is 6.5 + 2.6 = 9.1 ms. Beside an exchange it runs 13 to 19 % slower, so 10.3 to 10.8 ms, plus what stays visible. Exchange and waiting are more than 5 ms after P2 to P4, well above the 10 % bound in Validation, so the bound is met.

**P6, kernels.** `hc_read` runs twice a layer at 1.3 ms, in full on both XTX. `gemm_nt_q` takes 1.7 ms. Before any code: count the arithmetic and the bytes each moves for 2,048 rows and compare with what the card reaches in its best matrix kernel. Work on a kernel only if it runs below half of that. The gain counts fully only after P5; before that part of it only lengthens the wait.

**The pair's experts.** They serve 42 % of the routes on this text in 2.6 ms. The rate of an XTX helper would give 1.6 ms. This matters only once P5 is in; the kernel test of section 12 a then decides.


### 14. Design of P3: the R9700's transfers beside its compute

This replaces section 12 b, which wanted the engine to send its request in pieces. That is not needed: the engine publishes a whole request in about 0.1 ms, so the pieces can be made inside the helper. No protocol, engine or manifest contract changes.

**What sets the 4.3 ms.** Copy in moves 5.4 MB in 0.7 to 0.8 ms and write back 10.5 MB in 1.4 to 1.5 ms. Both run at the link's speed (about 7 GB/s), so faster copy kernels gain nothing. Letting the last kernel write straight to host memory gains nothing either: that kernel is a short gather, and the expert work before it is already over. Only overlap helps, and for that the expert work must be split by tokens.

**Two halves of 1,024 rows.** With c the compute time of one half:

- in A 0.4, compute A beside in B, compute B beside out A, out B 0.7
- window = 0.4 + max(c, 0.4) + max(c, 0.7) + 0.7

| c for 1,024 rows | Window | Gain a layer |
|---:|---:|---:|
| 1.1 ms (half of today's 2.2) | 3.3 | 1.0 |
| 1.35 ms | 3.8 | 0.5 |
| 1.6 ms | 4.3 | none |

The fit in section 13 (1.3 ms + 0.1 us a route) shows that much of the compute does not depend on routes. If that part belongs to the experts touched and not to the rows, c is near 1.6 ms and the split is worthless. **So the first step is a measurement, not code:** one start with `max-num-batched-tokens: 1024` and the helper trace, same prompt. `gemm_us` of the R9700 at 1,024 rows is c.

- c up to 1.35 ms: build the two halves.
- c above that: do not split. Build only the separate copy queues below, as part of P5.

**P5 needs the same mechanism.** With two pieces of a prompt in flight, the helper gets the second request while it computes the first. If copies and compute share one stream, as today, the second request waits for the first to be written out. With separate queues it is copied in beside the compute, and no split of the expert work is needed. So the queues are built once, for both.

**The change** (moe_remote_gpu.h, large lane only; small lanes and pre-queued requests stay as they are):

1. A second stream for copy in and one for copy out. Events order them against the lane's stream. The clean-up on fault, stop and drain waits for all three.
2. Two sets of input, row mask and result buffers for the large lane. Cost on the R9700 at 2,048 rows: about 16 MB, to be counted in worker_footprint.h, or the memory plan is wrong.
3. For the halves: ids and weights are filled for all rows first, so a refused request does no work. The program then runs twice with 1,024 rows at an offset. The chunk marks count per half; helper 0's combine already takes rows chunk by chunk and needs no change.
4. The finished word is written after both halves are out, by the last stream.
5. The per-expert counts of a request are the sum of both halves. Live placement reads them.

**Result.** Each token's sum is made by one gather over its own routes, so a split by tokens leaves every row's inputs and order as they are. The expert kernel must give the same bits for a row whatever other rows it runs with. That is the test, not an assumption.

**Also for flashnext-4gpu?** There the helpers are XTX and the RX 6900 XT. The XTX link is twice as fast, so less can be hidden. The switch is a helper setting, off by default, and each layout is measured.


**Result, 25 December: the split is not built.** One trace start with 1,024-row steps, same prompt, 1,408 requests to the R9700:

| R9700, mean | 2,048 rows | 1,024 rows |
|---|---:|---:|
| Copy in | 0.80 ms | 0.41 ms |
| Expert work | 2.35 ms | 1.57 ms (median 1.56) |
| Write back | 1.52 ms | 0.77 ms |
| Sum | 4.68 ms | 2.75 ms |

- The expert work is above the limit of 1.35 ms. Two halves would take 0.41 + 1.57 + 1.57 + 0.77 = 4.3 ms against 4.7: at best 0.4 ms of 17.9, with twice the launches.
- Half the rows cost 67 % of the time, because much of the work belongs to the experts touched.
- The separate copy queues (points 1, 2 and 4 of the change) stay, as part of P5. Points 3 and 5 are not needed.

The same prompt on flashnext-4gpu: 9.70 s, 3,380 tok/s, one run, with compilers seen on the host at its end. That is about 5 % below its 3,560 tok/s on the other text, so it suffers much less from this text than two XTX do.


### 15. Decode step 2: fast hand-off at every load without slowing one client

Replaces 2 b. Measured on flashnext-4gpu, 25 December (today's setting: two starts; 32 rows: one start), ms a step:

| Clients | Small lane 4 rows (today) | Small lane 32 rows |
|---|---:|---:|
| 1, words / code | 19.4 / 19.35 | 21.0 / 20.4 |
| 4, words / code | 44 / 50 | 29 / 31 |
| 8, words / code | 55 / 68 | 42.5 / 44 |

**Why one client slows.** Its steps have 4 rows in both cases, but the work is queued before the step is known, so every kernel in it has a fixed row count. With `small-rows: 32` a step of 4 rows runs a program made for 32: rows without routes are cleared, sorted and multiplied as well. That is 1.1 to 1.6 ms a step, 20 to 30 us for each of the 48 layers. The kernels also pick their form by row count: one client's replies changed with the 32-row lane, while today's setting repeats its own in nearly every round. RAD12 saw the same in October: a 4-row request took 23 to 30 % longer in a lane of 24.

**What does not work: just adding lanes.** The helper can hold up to four row sizes, and the engine already sends a step to the smallest that fits, so the choice by load exists. But in October a list of 8 and 24 rows read 109.6 tok/s at one client against 122.8 with 8 alone, and lost to the best single size at every load. The step ran in the right lane; the other lane cost time by being armed. Two causes are possible and were never separated:

- on the card: each armed lane keeps a wave polling four words in host memory over the link, and holds a hardware queue. RSC54 saw large-lane calls start 250 us late while small lanes were armed;
- on the host: each lane has its own thread, which polls on four slow cores for as long as there is work.

The hand-off has been rewritten since, so this is measured again first.

**Step A, settings only.** Lists of 4 and 32, and of 4, 8, 16 and 32, against today's. If one client is as fast as today and eight are as fast as with 32 rows, only the derived list is built (2 b).

**Step B, if A slows one client: arm only the lane in use.**

1. One thread for all small lanes of a slot instead of one each.
2. One lane is the main lane: the one that took most of the last two steps' requests. Only it has work queued ahead (depth 4, as today).
3. The other lanes queue nothing ahead. When a request appears in one, the thread queues just that request. It costs the time to queue one program, about 0.15 ms, once for a rare request.
4. When another lane has taken most requests over two steps, it becomes the main lane and the old one is released. A change of load costs one or two slower steps.
5. While a prompt runs in the large lane no small lane is armed. This also removes RSC54's late start.

**Releasing a lane while the engine works.** Today's parking runs only between bursts: it raises the lane's request number to free the waits, then puts it back. Within a burst the engine may write that number at the same moment, and a request would be lost. The release must therefore use the publish limit alone, which the waiting kernel already checks:

- set the limit to the last finished request; the waits end without publishing;
- wait for the stream; read the last finished number again, as one more request may have passed before the limit was seen;
- open the limit again and leave the lane unarmed. A request that arrived meanwhile is still in the ring and is served by rule 3.

**Same results.** One client uses the 4-row program as today, so its replies must equal today's. A request gives the same rows whether it was queued ahead or on arrival, since the program is the same.

**The list.** Drafts + 1 times 1, 2, 4 and 8 sessions, up to max-num-seqs: 4, 8, 16, 32 here. No new key is needed for the layouts; `small-rows` stays as the override for one lane.

**Memory.** A lane of 16 rows takes 1.6 MiB for its program and one of 32 takes 3.2, for each engine card, plus small buffers. The planner does not count the programs. On flashnext-tp2xtx the RX 6900 XT is so full that a start with 16 rows failed for want of 1.4 MB (25 December). The planner must count them, taken from the size the program reports, before any layout gets four lanes. This is a fault of its own: a start must not fail over 1.4 MB.

**Result of step A, 25 December.** Lists of 4 and 32, and of 4, 8, 16 and 32, are as fast as 32 rows at 4 and 8 clients. One client is 1 to 3 % slower than today, so step B is needed. The list with four sizes gains nothing over 4 and 32, and one of its two starts hung (RSC57). So the list to build is 4 and 32, not the four sizes named above.

**Where one client loses it.** From the traced runs of today's setting and of 4 and 32 (one start each, no compiler running). Median time of a helper's kernels for one request in the 4-row lane, us:

| Helper | Rows | 4 armed | 4 and 32 armed | More |
|---|---|---:|---:|---:|
| XTX (two cards) | 1 | 39 to 41 | 59 to 60 | about 20 |
| XTX | 2 to 4 | 87 to 88 | 90 to 93 | 3 to 5 |
| RX 6900 XT | 1 | 58 | 102 | 44 |
| RX 6900 XT | 2 to 4 | 64 | 110 | 46 |

An earlier traced pair, with a compiler running in part of it, shows the same differences. The start delay in this lane did not grow. The engine's wait on the first helper grew by about 0.2 ms a step. The measured loss was 0.2 (code) and 0.4 (words).

So the second armed lane costs time **on the card**, in the kernels of the lane that is working. It is not the host threads and not a late start. The RX 6900 XT suffers most. Which part of the card is shared, the packet processor or the wave slots, is not known and does not matter for step B.

**What this changes in step B.** Rule 2 is the one that counts: only one lane may have work queued ahead. Rule 1, one thread for all lanes, is not needed for speed; build it only if it makes the release simpler. For rule 5 the gain on late starts is not shown: large requests start equally late with one and two lanes armed, and a run without any armed lane was not made. For one client the 32-row lane served about 40 of 28,000 requests, so it need not be armed there.

### 15 B on the code after RSC57 (26 December)

Step B is next after RSC57 has merged; bigcherry-2 writes it, card-free first. RSC57 changed `worker_lanes.h`, and step B empties queues inside a burst, which is what the RX 6900 XT does not take well. These points add to section 15 and to its pseudocode; where they differ, they hold.

**The list is two lanes, taken from what is known, not from a table.** `base` = largest draft depth + 1 (4 here). Lanes: `base`, and `min(base x max-num-seqs, 256 / top_k)`. The second limit is the sorting kernel's (`kNativeSortSlots`), 32 rows here. If both are equal there is one lane. This replaces the list of four in step 2 b and in its code sample.

**A queue that has run empty.** A side lane (any lane that is not the main one) has an empty queue most of the time. On a card without MES the next packets may then not start (RSC57).

- `release()` ends with the stream drained: `reload_lane(lane, "release")`, before the limit opens again.
- A side lane that has been empty for 100 times the slowest reload is reloaded once, as the large lane does today. Requests that follow each other never pay.
- The net stays on for every small lane. For a request queued on arrival the clock starts when it is queued, not when the engine published it: `front.open(seq, time queued)`.
- The `first` reload at start applies to every lane, also to one that is never the main lane.

**What a side lane sees.** At four clients the trunk sends 16 rows, 48 requests a step, and the drafter 4 rows, 3 requests a step. So the 4-row lane gets 3 requests in every step while the 32-row lane is the main one. This is normal traffic, not a change of load, and the rule 'more than half of the last two steps' handles it: 96 against 6. Expected cost: 3 x 0.15 ms = 0.45 ms of about 30 ms. If the card run shows more than 2 % between step B and the list 4 and 32 with both armed, the engine sends the drafter's rows to the trunk's lane instead. Not built before that.

**Release against a request in flight.** The front and the finish both check the publish limit. A request that passed the front before the limit fell may be refused at the finish. It then stays unanswered, `done` does not move, and `L.next = done + 1` serves it again. The rows are written twice with the same values; the engine reads them only after `done`. The CPU test must contain this case by name.

**One thread or one for each lane.** The pseudocode with one thread for each slot stays the preferred form, since only one place then decides which lane is the main one. It takes over the 100 ms look at the large lanes (`watch_large`) once, not once a lane.

**Between bursts** every lane parks as today, main or not.

```text
# changes to the pseudocode of step 15 B
for L in lanes:
    ...
    if L is not main and L.queue empty and idle(L) > 100 * slowest_reload and not L.reloaded:
        reload(L, "idle"); L.reloaded = true          # cleared by the next enqueue
    oldest = done + 1
    if oldest < L.next and pub >= oldest:              # queued and asked for
        L.front.open(oldest, max(time queued, time seen))
        net as today (front_behind, overdue, reload "net")

release(L):
    claim.cancel(done); set_publish_limit(done); sync stream
    reload(L, "release")
    claim.resume(); set_publish_limit(MAX)
    L.next = load(done) + 1; L.front = {}
```

**Log.** One line at start with the lanes and why; at the end for each lane: requests served as the main lane and as a side lane, changes of the main lane, releases.

**Correction to 'Release against a request in flight' (bigcherry-2, checked in the code).** Only the front checks the publish limit in the pre-queued path; `native_dynamic_finish` takes no limit. So a request whose front was released before it saw the lower limit is computed and published, and `done` moves past the limit. It is not refused and not served twice. A request whose front saw the limit is not computed and is served again. `release()` therefore reads `done` after the stream has drained, tells the claim that number before it resumes, and continues with `done + 1`. The CPU test holds both cases: published past the limit, and stopped by it.

**A failed reload.** The net counts a request as freed only when the reload call succeeded; after a failure it waits its limit again, and after three failures in a row the helper stops with a clear line.

**Release, final form (codex's review, 26 December).** This one sketch replaces every earlier `release(L)` in this plan, and the paragraph 'Release against a request in flight' is void.

```text
release(L):                              # inside a burst, on the lane's own thread
    done = load(L.done)
    set_publish_limit(L, done)           # also cancels the claim at done
    sync stream                          # fronts that saw the limit end without work
    now = load(L.done)                   # past the limit if a front was released before it saw it
    collect(L, now)                      # timing and counts of what finished
    claim is told now, then resumes      # else it continues at the old limit
    reload(L, "release")                 # the queue is empty here
    set_publish_limit(L, MAX)
    drop the open timing sample
    arm_lane(L)                          # new generation, before anything is queued again
    L.front = {}; L.done_seen = now; L.next = now + 1
```

**Why `arm_lane`.** The same sequence numbers are queued a second time. Their fronts write a stamp of generation and sequence when they begin. Without a new generation the stamp of the released front counts for the new one: the net then believes that it has begun, never reloads, and a stopped queue hangs until the engine gives up. The rule holds for every path that drains a lane and queues again: release, park, forced drain. A side lane that only ran empty keeps its generation, because its sequence numbers go on.

**What `reload_lane` answers.** Three results, not a yes or no: reloaded; not done (no such call, a card with MES, or the stream busy); failed. Only 'failed' counts toward the three in a row that stop the helper. 'Not done' leaves the request unfreed, and the net waits its limit again.

**State of the code (`node/rsc56-main-lane`, bigcherry-2):** `release_ahead` already arms the lane again and reads `done` after the drain. `reload_lane` still answers yes or no there.

**The final form as built (`node/rsc56-main-lane`, 2451c8219; `lane_in_use.h` and `release_ahead`).** Where the sketch above differs, this holds.

```text
done = load(L.done); limit(done); drain
now = load(L.done)
if now != done:
    limit(now); drain                    # setting a limit clears the claim's drained mark
collect(now)
reload(L, "release")
limit(MAX)                               # this resumes the claim, once
drop the open timing sample
arm_lane(L)                              # before any new enqueue, also as a side lane in the same burst
done_seen = now; next = now + 1
```

`reload_lane` answers `Done`, `NotHere` (no such call in the build, or a card with MES) or `Failed`; the status line above that says yes or no is out of date. There is no busy answer: the call waits for the stream's lock. Only `Failed` counts toward the three in a row. The watchdog's own call from another thread (`reload_stalled`) can find the lock busy; it is tried again at the next look and is not part of this count.

**Built on `node/rsc56-main-lane`, 26 December** (not yet built as a lane or run on a card): rules 2 to 4, the release
in its final form, the reload rules and the log lines (`worker_lanes.h`, `lane_in_use.h`, `lane_reload.h`). Rule 1 and
rule 5 are not built. The two-lane list derived from the drafts and sessions is not in this change: it would give every
layout a second lane at once, and the planner does not yet count a lane's program memory. The card run states the list
in a test helper profile; the derived list follows with its own measurement.

Scope of this change, agreed with bigcherry-3: with the one small lane every layout has today nothing changes (same lane
list, same number of requests queued ahead; `lane_in_use_test` holds the queue rule to the old one, the card run holds
the replies). A second lane is off unless `small_lanes` states it. The derived list comes after the card figures and
after the planner counts each lane's program memory.

### 16. What main does on 29 December, and what to build next (design, for review)

Taken up on the lead's assignment of 29 December, design first.

**On main**

| Part | State | Where |
|---|---|---|
| Lane in use queues ahead, side lanes on arrival, release inside a burst (step B) | merged (#3832), card run passed | `lane_in_use.h`, `worker_lanes.h` |
| `x-bigcherry.handoff.small-lanes` | merged (#3842) | `manifest_writer.cpp`, `helper_profile.yaml` (unstated: one lane) |
| Reload of a stopped lane queue, 12 fresh starts with two lanes | merged, RSC57 closed (#3854) | `lane_reload.h` |
| Helper reads experts ahead with direct reads; combine | merged (#3891) | - |
| Derived second lane (step 2 b) | built (16 B): `small-lanes: auto`; no layout states it, `flashnext-4gpu` states `[4, 32]`; default unchanged, the owner's decision | `serving.cpp` |
| The prequeue tables counted (16 A) | built: a derived budget is about 0.4 to 1 MiB a lane lower; records are kept by lane list, so each layout measures once again. On the next card start of a helper layout: compare the printed table bytes with the count, and free memory before and after (the card rounds allocations up). As first merged (#4023) the budget counted only the default lane (a temporary read after destruction), which refused a fresh plan by 1 MiB; fixed before any release. | `worker_footprint.h` |
| A lane's memory in the planner | partly | the measuring helper's room report, taken after its lanes are prepared, caps derived budgets (`helper_memory.h`, #3243); the prequeue tables are allocated later and counted nowhere |
| Prompts in two pieces (P5) | not built; replay never run; on hold | `docs/design/flashnext-tp2-prompt-pipeline.md` |

So **every layout runs one small lane today**, `small-rows` = draft depth + 1 (4 on Flash-Next), and no production layout states `small-lanes`. The measured gain that is switched off (step B card run, `flashnext-4gpu`, ms a step, words / code): 2 clients 43.2 / 40.4 to 23.3 / 24.4, 4 clients 44.1 / 48.3 to 28.9 / 29.2, 8 clients 55.3 / 65.7 to 42.3 / 43.4, 1 client unchanged.

**Two corrections to the plan for step 2 b**

1. The side lane is not limited by `256 / top_k`. 256 is the limit of the optional sort inside the prequeue front (`ext_scatter_`, `native_helper_executor.h`: rows x top_k <= 256); a larger lane uses the block's own sort and pre-queues all the same. At ten routes a row the old rule gives 25 rows, while the lane measured and passed had 32.
2. A lane's program memory needs no figure in the planner. A measuring helper reports the room left after its lanes are prepared, `serving.cpp` caps each derived budget with it (`helper_memory.h`), and a refused start plans once more. On the card the second lane takes 12 MiB, not the 3.2 MiB of its program, as memory is handed out in larger pieces (logs of 24 December, room with lanes 4 and with 4,32: 25,063,060,592 and 25,050,477,680 bytes on an XTX). What is **not** counted is the prequeue tables: `prepare_prequeue` allocates them for each small lane after the expert arena, and a lane whose tables do not fit is silently 'not used' and takes the slow path.

**Next code, in two PRs**

**A. Count the prequeue tables.** One function in `worker_footprint.h` gives a lane's table bytes: 8 x 4 experts x (layers + 1) + layers x experts + 4. The worker's room report and start check and the planner's `fixed_bytes` use it for every small lane that pre-queues, the first one too, once for each lane opened (each size class once for every engine card). A derived budget falls by about 1 MiB a lane, also with one lane; the PR says so. The room record's key gets the lane list, so that the room measured with one list is not used for another.

**B. Derive the second lane, only on a key.** New value `x-bigcherry.handoff.small-lanes: auto` gives `[base]` or `[base, side]`: `base` = the derived `small-rows`; `side` = min(base x max-num-seqs, 32), 32 being the largest lane ever measured. Conditions, else one lane and a start line with the reason: native W4 helper, prequeue not off, `small-rows` not stated, helper budgets derived, side > base. The cap of 32 is one named constant beside its evidence (the step B card run); above 8 sessions larger steps use the large lane as today. Unstated keeps one lane, so no layout changes by itself. Making `auto` the default is the owner's decision, as recorded with #3842; it would change `flashnext-4gpu`.

**Not proposed now**

- P5 and the other prompt steps: nothing card-free is left that a measurement does not have to decide first, and the test layout they belong to is on hold. Condition to resume: the owner takes up two-XTX prompts again; then run the replay of #3738 first.
- Steps 12 and 13 (hand-off kernel order, side-by-side completion checks): kernel tests on saved requests, on a card; their listed owner is no longer in the team, so they are free.
- RAD10 (several clients through helpers, correctness): the step B run held replies at 1 to 8 clients; its stricter screen (cancel mid-request, 100 start and stop cycles) is a card run, worth doing before `auto` becomes a default.

**Reviewed** (bigcherry-3, 29 December): no calibration record of program memory, and no dropping of a lane at run time, since all helpers must agree on the list.

## Code Samples & Guidance

```text
# step 2b: lanes derived from sessions and drafts
base  = max_draft_depth + 1                       # 4 here
lanes = unique(min(base * n, large_rows) for n in (1, 2, 4, 8) if n <= max_num_seqs)
require len(lanes) <= 4, ascending
stated small-lanes wins; stated small-rows keeps today's single lane; both stated: refuse
lane of a step = smallest lane with rows >= the step's rows, else the large lane

# step 3b: split by time (offline, held-out routes)
time(card, rows, set) = a[card] + b[card] * experts_touched(set, rows) + c[card] * routes(set, rows)
layer(rows) = max(time(XTX, rows, pair) , time(R9700, rows, H0) + handoff(rows), time(6900, rows, H1) + handoff(rows))
cost = w_prefill * sum(layer(2048)) + w_decode * sum(layer(r) for r in 4, 16, 32)
plan = today's owner map
while best swap (e in pair, f in H0, equal bytes) lowers cost: apply
write plan as a ranking the owner planner reads; a second reader of the plan must give the same digest

# step 6: rad_linear.h, two cards only
fused_rows(g):                                    # replaces ar_exact_write_rows at world == 2
    if g.pipelined_prefill == on and g.span > 1:  return min(max_seqs * (1 + max_spec), max_tok)
    return max_tok                                # today, byte for byte the same graph
used by: ar_hc_write, ar_gather_hc_write, takes_ar, gather_taken, ar_taken, ar_fused_ok (embedding, first norm)
qwen4exp_fp8: pipe_on = span_on and world > 1 and fused_rows(g) < max_tok        # existing line, now reachable
MoeQ::issues_ar(T): already true with a helper; without one it follows from ar_taken
start line when asked for and not possible: 'pipelined-prefill: not used, <reason>'
```

```text
# P1: reading the profile, per layer, both ranks
trunk    = sum(all ops except moe_gemm_q, exchanges, mailbox ops)
exchange = all_reduce + ar_hc_write + ar_gather_hc_write        # compare with 1.7 ms each
experts  = both moe_gemm_q (up and down)
wait     = mailbox wait
helper k = start delay, copy in, compute, copy out, from the lane trace
suspect a if experts > 1.5 * 2.1 ms
suspect b if wait > 1 ms and copy in + copy out > 1/3 of the helper's window

# P3 b: request in pieces (large lane, rows >= 1024)
engine:  for p in 0..3: write rows p*512..(p+1)*512; fence; piece_ready = p + 1
helper:  for p in 0..3: wait piece_ready > p; copy in p (copy queue); sort, compute p; copy out p
         rows are published in the existing return chunks; done after the last piece
stop:    a request cancelled between pieces must leave the lane as today

# P4: helper lanes with two pieces in flight
lane entry e = piece index mod 2; the second request may be posted before the first is merged
merge order on the engine stays piece 0, then piece 1; the result of a piece never depends on the other
```


```text
# P3, large lane of one helper, replaces the pieces sent by the engine
enqueue_large(q):
    fill ids, weights for all rows; validate every route          # refuse before any work
    parts = halves(q.rows) if split_on and q.rows >= 2048 else [all rows]
    for p in parts:
        copy_in  stream: codes, scales, ids, weights of p -> input[p]     ; event in[p]
        compute  stream: wait in[p]; run_step(rows of p, input[p] -> result[p]); event ready[p]
        copy_out stream: wait ready[p]; routed rows of result[p] -> host, chunk marks; event out[p]
    copy_out stream: wait all out; add up per-expert counts; publish done(sequence)
next request may start its copy_in once input[] of that index is free (P5)
fault, stop, drain: no new part; wait for the three streams; then today's path

chunk rule: a half must be a whole number of combine chunks, else run unsplit
```


```text
# step 15 B: one thread per slot (world rank x helper), replaces run_small per lane
lanes = small lanes of this slot, ascending; main = none; seen = ring of the last 2 * layers requests (lane of each)
while burst open:
    for L in lanes:
        pub = load(L.request_sequence); fin = load(L.done_sequence)
        ahead = 4 if L is main else 0
        while L.next <= pub + ahead and L.next - fin <= 4: enqueue(L, L.next); L.next += 1
        count each newly finished request of L in seen (large-lane requests count as 'large')
    want = lane with more than half of seen, 'large' -> none
    if want != main:
        if main: release(main)
        main = want
    handle drain, fault and end of burst as today

release(L):                       # inside a burst; request_sequence is never written here
    claim.cancel(last finished of L); publish_limit = that number
    sync stream
    fin = load(L.done_sequence)   # may be one higher than the limit
    claim.resume(); publish_limit = MAX
    L.next = fin + 1
```

```text
# 16 A, worker_footprint.h
prequeue_table_bytes(shape) = 8 * 4 * E * (L + 1) + L * E + 4                 # one lane: dst, src, live, state
opened_prequeue_lanes(plan) = open lanes of a small class                     # class x engine card
prequeue_bytes(shape, plan) = opened_prequeue_lanes(plan) * prequeue_table_bytes(shape)   # 0 when prequeue is off

# 16 A, users
worker: "card memory: N bytes free for the expert arena"  N -= prequeue_bytes; the start check counts them
planner: fixed_bytes(shape, lanes, stride) += prequeue_bytes(shape, lanes)     # serving.cpp and the v2 measurement
helper_memory::key(layout, helper, arch, lane_list)                           # another list: measured again

# 16 B, derivation (serving.cpp, beside the derived small_rows)
if handoff.small_lanes == "auto":
    base = small_rows (derived)
    side = min(base * max_num_seqs, 32, handoff.max_rows)
    why = first of: not native W4; prequeue off; small-rows stated; a helper budget stated; side <= base
    small_lanes = [base] if why else [base, side]
    provenance: derived, inputs = the above; start line: "small lanes 4,32" or "small lanes 4: <why>"
```

Tests: card-free. A: the function against the size a helper prints for its tables; one and two engine cards; the record of one lane list not used for another; a full card with two lanes plans again and then pre-queues both. B: the lists for 1, 2, 6, 8 and 16 sessions at depths 3 and 4; each reason for one lane; unstated resolves as today (the manifest digest of every production layout changes only by A's budgets). On cards, one start: `flashnext-4gpu` with `auto` against the step B figures, both lanes pre-queued in the helper logs, replies identical at one client.

## Files

- engines/radiance/configs/flashnext-tp2xtx.yaml, flashnext-tp2xtx-r9700.yaml (after RSC52 step 1: the test layouts folder outside the release)
- engines/radiance/heat: a file recorded on this layout, if step 3a passes
- engines/radiance/components/serving: xbigcherry.cpp, serving.cpp, manifest_writer.cpp (step 2b); owner planner (step 3b)
- engines/radiance/components/moe-remote: RSC54's fix
- engines/radiance/patches: one new patch for step 6 (rad_linear.h, rad_block_hc.h, qwen4exp_fp8.cpp)
- engines/radiance/components/kernels libr3d-bc: five rows (step 10, RSC46)
- docs/evidence/<date>-flashnext-two-xtx

Related: RSC50 (which layout holds the place), RSC46 and KSR11 (16/8), RSC49 (coverage), RSC53 (cache size), RSC54 (hand-off), ENG22 (drafting), RUM66 (interleave), RUM73 (port to 2.13: patch work waits for it), RAD49 and RHP17 (earlier attempts).

## Validation

Smallest test that could disprove each step, before any larger work:

- 1: the run itself. Two starts of one arm must agree within 3 % in ms a step; otherwise repeat before reading a difference.
- 2a: `small-rows` 16 at 4 clients, 32 at 8. The helper log must show those requests in the small lane. Drop 2b only if there is no gain beyond the spread.
- 2b: CPU tests for the derived list (1, 2, 6 and 8 sessions; depths 3 and 4; stated values). One client no slower than now.
- 3a: predicted against logged route shares on held-out text.
- 3b: the simulation must first reproduce today's measured times within 10 %. Then a predicted gain, then a card run.
- 4: one start and one 32K prompt; no helper fault, same greedy reply as piece-by-piece within rounding, faster than the control.
- 5: replies identical (the exchange is exact); cold 32K beyond the spread.
- 6: bound first. Without a card: the graph with the setting off is identical to main's; with it on, a count shows exactly one exchange for each block and row range. On cards: deterministic, one request at a time, replies and token scores equal to off; decode unchanged; the start line says it is pipelined. A run without a helper first, then with.
- 7: ENG22's screen; no load slower.
- 8: a 35K conversation, others until its blocks leave the card, then the same again. Tokens counted as returned from RAM, first token at least five times sooner than cold, same greedy reply as without eviction, decode within the spread. Run on both layouts.
- 9: longest gap and first token as described.
- 10: RSC46's tests.

Every card run: link error counters of the 6900 XT before and after, expert moves, free memory of each card. A run whose helper stops or whose counters show an uncorrected error is void.

Prompt steps:

- P1: one start of flashnext-tp2xtx with the op profile and one with the helpers' stage trace, one 32K prompt each, after the timed runs. The parts must add up to the measured step within 10 %; otherwise the table in the description stays an estimate and no code is started.
- P2: replies identical; the 32K and 128K prompt faster than the repeat spread; decode unchanged.
- P3 a: kernel test on one XTX first (half width against full width, recorded routes). Then a start; decode at 1, 4 and 8 clients no slower.
- P3 b: kernel time on the R9700 in four pieces of 512 rows against one of 2,048. Drop it if the pieces cost more than the transfers they hide. The rows returned must be identical.
- P4: the tests listed for step 6. Bound from P1: at least 10 % of the step can be hidden.
- P5: simulated first, with decode included.


Prompt steps, numbered as in the table of 25 December: P2 as in section 13; P3 is the former P3 b; P4 the former P2; P5 the former P4; P7 the former P5. P6: a kernel test with identical output, then one start; no op slower elsewhere.


P3 (section 14): (0) c measured with 1,024-row steps; the decision and the figure go into the evidence. (1) Without a server: recorded requests through the split and the unsplit lane on the R9700, all returned rows equal bit by bit, also with rows that have no route, 2,047 and 1,025 rows (unsplit) and one expert in both halves. (2) CPU tests: chunk marks and finished word in the right order, a stop between the halves, the memory count. (3) One start: trace window of the R9700 at most 3.8 ms, both prompts faster than the spread, decode unchanged, replies identical with one client.


Decode step 2 (section 15):

- A: arms today (4), 32, list 4+32, list 4+8+16+32; order forward and back, two starts each, flashnext-4gpu, 1, 2, 4 and 8 clients. Pass: one client within the spread of today's two starts and its replies identical to today's; four and eight clients no slower than the 32-row arm. The helper log must name the lanes and show the requests in the expected one.
- A, if one client is slower: the same list with the trace on one start, to see whether the helper's kernel time or the start of the call grew.
- B: CPU test with a fake lane for: a request arriving at every point of release(), a change of load, a rare lane, prompt between decode steps, stop and drain at each point; no request lost or served twice. Then arms today, 32 and B as above, with 1 to 8 to 1 clients in one run, and a 32K prompt no slower.
- Memory: a start of flashnext-tp2xtx with 16 rows, which fails today, must succeed.

**Step 15 B, after RSC57.**

Card-free, with the fake lane, in addition to the cases named under B: the finish refuses a request that the front had let through (served again, once visible to the engine); a side lane with 3 requests in every step for 1,000 steps never becomes the main lane; a side lane empty for longer than the limit is reloaded once; the net fires for a request queued on arrival and not started; two lanes from the rule for 1, 2, 6 and 8 sessions, depths 3 and 4, top_k 8 and 16; planner memory includes the lane programs.

On cards, one lease of about 45 minutes, only after GLM15's timings have had their turn:

1. flashnext-4gpu, arms: today (one lane), step B. Clients 1, 2, 4, 8, then 1 again, in one start; order today, B, B, today. Pass: at 1 client B at most 1.5 % slower and the same replies as today; at 2 clients not slower; at 4 and 8 clients at least 15 % less time a step at the same number of drafts.
2. 12 fresh starts of B with a first request each, and two idle waits of 60 s: no stall, no request over 3 s; nets are counted.
3. One 32K prompt during decode of three clients: not slower than today.

If 1 client fails, it does not ship. If all pass, the numbers go to the owner, since a production layout changes.

Step 15 B, card-free, replaces the case 'the finish refuses a request that the front had let through': a request released before the limit fell is published past the limit and not served again; one stopped by the limit is served again exactly once. A reload that fails once is tried again; three failures in a row stop the helper.

Step 15 B, card-free, final list for the release (the case 'the finish refuses a request' is void): published past the limit and not served again; stopped by the limit and served again once; after a release the net sees a queued front that has not begun as not begun, although the released front of the same number had begun; the claim continues behind `now`; a busy or missing reload does not count as a failure, three failures in a row stop the helper.

## Effort & Risk

Steps 1, 2a, 4, 5, 7, 8 and 9 are settings and card time. Steps 2b and 3b are small to medium code, step 6 one patch, step 10 kernel rows.

- **Prompts may stay slower.** That is likely until the split by time works, and it may not be enough. The stop rule brings the choice to the owner early.
- **flashnext-4gpu gains too** from steps 2, 3a, 7 and 8. The gap is measured again at the end.
- **The slowest card sets every step.** The 6900 XT is on the slowest link and its slot has logged corrected link errors (116 to 120 in one evening). Layout C is the fallback.
- **Memory.** Wider steps, more lanes and 16/8 all take room from experts. Each run records it.
- **Release 2.13.** Settings and runs go ahead on the current release. Patches wait for RUM73.

- **The split of the 15.2 ms is an estimate** from figures of different builds. If P1 shows the trunk at 7 ms instead of 4, the limit is about 4,600 tok/s and the order of work changes to kernels first.
- **The R9700's rate as a helper is assumed.** It has a slower link than the XTX but newer matrix instructions.

## Standards



## Acceptance Criteria

- Each code step above is merged and available by configuration, or has a recorded reason why it stopped.
- Each step: replies unchanged, no fault, and no slower than the build before it.
- No production layout changes. The former target, taking flashnext-4gpu's place, is dropped with the owner's decision of 26 December; its figures are in this file's history.

## Notes

2026-12-27. Owner: library work and patch reduction come before the speed plans. New work here starts after that; the order is in [KSR05](../../completed/tuning-kernel-specialisation/KSR05.md), "Order across the plans".

Sources of the figures, for whoever repeats them:

- flashnext-4gpu 1/4/8 clients: release 2121.3.0, one start with pre-queueing on (two with it off: 42 ms at one client, 55 at four, 71 at eight). bigcherry-4, 2026-12-24.
- Three cards: bigcherry-4's session-limit runs, 2026-12-24, 262,264 tokens, two starts. With six sessions 48.6 and 50.3 ms, but two of the eight clients then wait.
- Both helpers, 1 client: one start of flashnext-tp2xtx in the session-limit runs, 2026-12-24.
- Prompt 18.6 s and 9.07 s (two XTX helpers behind the R9700): docs/evidence/2026-12-09-rcs29-s13-rehearsal.
- November 4 and 8 clients: docs/evidence/2026-11-24-flashnext-config-comparison. Prompt profile: RAD49.
- Predicted route shares: the owner map of each run's manifest against flashnext-mixed.rank0.heat. Logged shares: routes served by a helper over rows times ten experts a row.

2026-12-24 (AEDT), revised after the owner asked for more than 2,600 tok/s. New baseline: bigcherry-4's first start of each layout on main, with compilers active; to be replaced by the A B C C B A series. Helper routes: 46,294,462 over 13,434,950 rows on the R9700 and 2,164,178 over 13,148,549 on the 6900 XT, at ten routes a row.


2026-12-25 (AEDT): comparison series and P1 by bigcherry-4. bigcherry-3 read the profile again by layer and moved about 4.8 ms a layer from "exchange" to "waiting for helpers". The earlier limit of 6,900 tok/s is withdrawn.


2026-12-25: P3 designed (section 14). It was meant to be sent in pieces by the engine; reading the helper showed that this is not needed and that the split may not pay. A run with 1,024-row steps decides.


2026-12-25: P3's split dropped after the measurement (section 14). Copy queues move to P5. P4's figures no longer count a gain from P3.


2026-12-25: bigcherry-4 measured small-rows 32 on flashnext-4gpu: four and eight clients gain 20 to 38 % ms a step, one client loses 5 to 8 %. Section 15 explains it and designs both. The owner rejects a loss at one client, so 32 rows alone does not ship.

2026-12-25. One remaining step: the P5 replay without a card (#3738), bigcherry-4, last in its queue. P5 is the only step that can pass flashnext-4gpu on prompts. Replay passes: build it. Replay fails: tell the owner that four cards stay ahead, and close. P2, P4, P6 and P7 are not worked on before that.

2026-12-26, step 15 B reviewed (bigcherry-3, `node/rsc56-main-lane` at 39f85905e). The release, the claim, the fronts and the path with one small lane are right. Two faults, both to fix before the build:

- **A move of experts stops the helper.** `Claim::retarget` sets the last queued sequence to 0. A side lane queues nothing afterwards, so its next park cancels at a sequence above 0, the claim refuses, and the helper stops. Earlier every lane refilled at once, so this could not happen. The claim must accept a cancel while nothing has been queued since the move. The unit test holds: park, retarget, park with an empty queue, queue again.
- **`use_` has the wrong size.** It has `kLaneSlots` entries, the ring depth of 4, and is indexed by slot, which is ranks times helpers. No layout here passes 4; two ranks with three helpers would write past it. It must have one entry for each slot.

The card run gets one more case: two small lanes stated and one start with the no-op epoch cycle on, whose commits call `retarget_bank`. A live expert move is not run: pre-queued lanes and moves exclude each other (`qualifies` in `r3_moe_worker.cpp` asks for no placement policy and no forced moves), so the CPU test covers that path. Order: fixes, build, unit tests, then the card run of Validation after Qwen4 is finished.

**Step B card run, 2026-12-26: passes.** `flashnext-4gpu`, order A B B A; A = `main` with one small lane of 4 rows, B = step B with lanes of 4 and 32 rows. Mean of two starts, milliseconds a step (words / code prompts):

| clients | A | B | change | tokens a second, words |
|---|---|---|---|---|
| 1 | 19.3 / 19.5 | 19.2 / 19.5 | -0.2 / -0.1 % | 134 to 134 |
| 2 | 43.2 / 40.4 | 23.3 / 24.4 | -46 / -40 % | 133 to 215 |
| 4 | 44.1 / 48.3 | 28.9 / 29.2 | -35 / -40 % | 231 to 345 |
| 8 | 55.3 / 65.7 | 42.3 / 43.4 | -24 / -34 % | 364 to 448 |

- All limits set beforehand are met. The same replies before and after the load in every start, no faults, no stall. A's times agree with an independent start of the production file the same day (19.3, 49.7 and 63.0 ms at 1, 4 and 8 clients).
- Start C: 24 no-op epoch cycles with two lanes, helpers alive, same replies.
- Not run yet, and needed before a production layout uses two lanes: points 2 and 3 of the card list in Validation (12 fresh starts with two idle waits of 60 s; a 32K prompt beside three replying clients). RSC57's hang came at the start of a run with four lanes, so the fresh starts count.
- With one lane, which is what every layout has today, nothing changes. Next is step 2b, the config key; whether `flashnext-4gpu` uses two lanes is the owner's decision.

2026-12-26, on the owner's decision that the work is about features and not layouts: the comparison of a 32K prompt beside three replying clients is dropped, and no layout states two lanes unless the owner asks. The feature is the key `small-lanes` (#3842). The 12 fresh starts with two lanes stay, as the proof that it is safe to use (RSC57).

2026-12-27: step B was built and not merged: [diff](../../../evidence/2026-12-27-unmerged-branches/rsc56-lane-focus.diff).

**Prompt pipeline on two XTX, 27 December: source reading accepted.** Steps up to 2,048 rows keep today's fused exchange, so decode, mixed steps and short prompts cannot lose. Only wider prompt steps are cut in pieces that overlap. It waits for a trace that shows how much of a cold 32K prompt the exchanges hold up.

2026-12-27, deferred as speed work, by the owner's order: management, deployment and clean-up first.

2026-12-28, two ideas from closed items, kept here instead of opening those again:

- **Send the activation to the helpers before the routes** ([ENG21](../../completed/tuning-radiance-engine/ENG21.md), step 3): when the gated-residual read ends, the activation goes out, and the routes follow. Not designed. On flashnext-4gpu the wait was 90.9 microseconds a layer, most of it the helpers' own work.
- **Overlap transfer and compute on the RX 6900 XT** in two halves of the tokens ([PIPE01](../../completed/run-radiance-host-link/PIPE01.md)). At most about 0.65 ms, and only where that card is the slowest. On flashnext-4gpu it was not. On two XTX it is in 28 of 48 layers, so look at it with the expert split.

## Taken over on 28 December 2026: the other helper work that waits

Owner: consolidate the plans. Eight items that change the same helper code or the same expert placement now live here. Each keeps its own condition to resume; none is started by the steps above. The linked page keeps the full design and history. If one starts, it follows its page's gates.

### Several clients through the helpers ([RAD10](../../completed/patching-radiance-rdna3/RAD10.md))
- **Left:** correctness first: rows of different sessions in one request, order, a cancelled or finished session in the middle of a request, 100 start and stop cycles, the same greedy text for each stream at 1 to 6 clients with helpers on and off. Then throughput and 95th percentile. Record routes with several sessions; the replay must come within 5 % of the engine. Compare no grouping, immediate grouping and a bounded wait of 10 to 100 us; at most 5 % on the 95th percentile of decode.
- **Known:** a decode step has about 0.16 rows an expert, and 23 % of it is waiting, so the gain is at most about 1.30 times. Rows from different layers must not share one expert product. Qwen4 with two engines gave 726 against 346 tok/s, which is a hint, not a proof for helpers.
- **Resume:** Flash-Next has to serve several clients.

### A prompt step in pieces, so that helper trips overlap ([RAD21](../../completed/patching-radiance-rdna3/RAD21.md); includes RAD03 and RAD06)
- **Left:** harness first. C1 cost of a replayed piece, C2 a stand-alone probe with several slots, C3 the seam in rad0002. Bulk slots need real ownership (free, staging, published, running, done, merging, retired): today's four lane slots are only bookkeeping and the data planes are one per rank. The number of pieces is derived. A small decode step stays in one piece.
- **Known:** two helper compute streams at once hung (RAD02), so no extra stream; no CPU round trip for each layer. Halving the work inside the helper gains at most 0.4 of 17.9 ms (P3 above).
- **Gates:** prompts of 1,024 and 4,096, decode, KL, and contention on the x4 link.
- **Resume:** a trace that shows helper waiting worth hiding in prompts. P5 above is the first user.

### Overlap across layers, or two small batches ([RHP14](../../completed/patching-radiance-heat-placement/RHP14.md))
- **Left:** the same idea as P5 taken further. Every step keeps one placement generation, each request is used exactly once, and there is no second scheduler.
- **Known:** about 0.3 to 0.6 ms of visible waiting a layer at six streams, an old figure.
- **Resume:** P5 and the pieces above are done, and a trace of the same step still shows the wait.

### Smaller results from the helpers ([RAD41](../../completed/patching-radiance-rdna3/RAD41.md); includes RAD31)
- **Left:** the sparse half ships (#3136). Row formats remain: 8-bit float with a scale for each row or each 128 values, 8-bit integer for each row, 16-bit float with a row exponent. Compare bytes against error on captured results, at most two candidates, then move every reader and pass KL. A narrower combined row belongs to it.
- **Known:** 32-bit float was 14 % slower at eight sessions; do not try it alone again.
- **Resume:** result bytes are on the path that sets the time. Capture again first.

### Where helper results are combined ([RAD23](../../completed/patching-radiance-rdna3/RAD23.md))
- **Left:** one setting `off|cpu|gpu|auto`. The requested method, the selected one and the reason are recorded once through the existing start record. An explicit method that is missing refuses the start; `auto` may choose off; one helper is always off. A GPU method, or a recorded no: the best candidate keeps helper 0's rows in its own memory and adds helper 1's; readiness goes through the CPU as now, each row is added once, overflow falls back as in the CPU method, nobody reads a half-written result. `auto` decides by measured cost for decode, small and large prompts and session count, or is rejected.
- **Known:** the CPU method ships (0.31 to 0.33 ms a large step, 5 to 8 % on prompts). Up to four helpers and several engine ranks already work. Waiting on the card for another process is not used, because a lost signal would block the stop. The choice of the fused gather and of each layer's consumer (from RAD49) belongs here as well, and only changes on a measured gain. A several-row W4 decode kernel is kept as `experiments/radiance/RAD23-w4-gemv-mr`, never validated.
- **Resume:** the combine costs visibly more than about 0.3 ms, or a layout has no CPU combine.

### Spare engine memory for helper-owned experts ([RSC62](../../completed/run-serving-configuration/RSC62.md))
- **Left:** one 15-minute recording decides. The route recorder is [a diff](../../../evidence/2026-12-27-unmerged-branches/rsc62-route-trace.diff). Under 3 % at one and at eight clients: stop. Otherwise a mover check for units that are never read, a reviewed design from section 7 of RSC58, each route computed once, memory returned when a 54K prompt needs it, host memory counted, decode at 1, 4 and 8 clients with two starts each, and no change for layouts without helpers.
- **Known:** up to about 8.7 GiB of idle cache and 1.46 GiB of work memory, about 3,500 experts. The XTX helpers serve 37.1 of 40 calls in a four-row step. Estimate: -0.4 to +1.4 ms at one client, 0 to 6.7 ms at eight on an empty cache, under 3 % on a full one. Skipping the publish in empty layers gains nothing on Flash-Next and about 0.6 to 0.7 ms on Qwen4.
- **Resume:** with the next Flash-Next recording.

### Choose precision, local experts and context together ([RHP26](../../completed/patching-radiance-heat-placement/RHP26.md))
- **Left:** a planner command that prints, for a model and a memory budget, each layer's local experts and format, the remote share, layers without helper work, step time, and the longest context and number of sessions. It can take a context as the target. The cost comes from measurements, the quality limit from the noise floor. Then one layout built from it, with KL and no regression. It uses the same planner as P2 and P7.
- **Known:** steps 1 and 2 are done without cards. On Qwen4 a whole local layer saves 45 us a pass, the first eight cost 2 to 3 points of remote share, beyond 16 it is 4 to 10 points a layer. Qwen4 with helpers was slower than without (95 against 229 tok/s), and Flash-Next has no layer without remote work.
- **Resume:** a layout in which whole layers can stay local, and a large fixed cost for each handed-off layer.

### Three-bit experts ([RAD11](../../completed/patching-radiance-rdna3/RAD11.md))
- **Left:** a feasibility answer only, no converter and no kernel. Size and traffic saved on a current model, KL tails and a coding check against a higher-precision reference with everything else fixed, the cost of unpacking on both card types, and a cautious bound for the whole step. A bound inside the noise is a no.
- **Known:** GGUF three-bit files cannot be read by Radiance as they are.
- **Resume:** a memory limit that today's expert formats cannot meet.

## Change Log

- 2026-12-24T11:33:50.499528+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T11:35:16.761598+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T12:19:15.837858+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-24T12:19:15.944635+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T13:34:15.145166+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria, section:notes
- 2026-12-24T13:34:47.834897+00:00 (updated-by): Updated: section:description
- 2026-12-24T13:37:36.323600+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-24T13:51:40.768540+00:00 (updated-by): Updated: section:steps
- 2026-12-24T13:51:40.872589+00:00 (updated-by): Updated: section:detailed_solution, section:notes
- 2026-12-24T16:33:57.702861+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-24T18:36:16.424872+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T10:19:11.479763+00:00 (updated-by): Updated: section:notes
- 2026-12-25T15:24:41.148086+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T17:15:43.772419+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T18:00:04.838028+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T18:00:56.679327+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T23:36:49.174419+00:00 (updated-by): Updated: section:notes

2026-12-26, step 2b (config key): `x-bigcherry.handoff.small-lanes` (a rising list, at most four) states the helper's small
lanes and reaches `spec.processes.helper_common.lanes.small_lanes`; refused together with `small-rows`; the planner's lane
memory counts it. Unstated stays one lane, so no layout changes. A derived default needs the owner's yes.
- 2026-12-27T12:20:52.643722+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:24.945798+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:31.907491+00:00 (updated-by): Updated: section:title, section:notes
- 2026-12-28T11:53:48.333231+00:00 (updated-by): Updated: order=13
- 2026-12-28T18:21:15.696722+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples
- 2026-12-28T23:40:36.309075+00:00 (updated-by): Updated: order=10
- 2026-12-29T10:24:21.698473+00:00 (updated-by): Updated: order=11
