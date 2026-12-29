---
id: GLM15
order: 0
plan: run-glimmer-tp3
state: completed
created-at: '2026-12-23T22:59:13.722499+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Glimmer: finish the 16/8 cache on two cards, start it on three

## Description

The owner put Glimmer next on 26 December 2026: features and speed, no layout tuning.

The production layout runs on two XTX with the 16/8 cache. A start log of 2130.1.0 shows that it lost four things int8 has: one launch for norm, rotary and cache write, chained attention launches, the split of long prompt steps, and native attention code. Three cards cannot use 16/8 at all. The first steps close both gaps with one set of rows.

Gate E on 2130.1.0:

| | Two XTX, 16/8 | Two XTX and R9700, 8/8 |
|---|---:|---:|
| One client, real prompts, tok/s | 117 | 127 |
| Eight clients, real prompts, tok/s | 370 | 326 |
| Prefill of about 1,000 tokens, tok/s | 2,717 | 2,279 |
| Shared cache, tokens | 1,567,472 | 3,695,424 |

## Steps

Design of steps 1 to 3: [native rows for two and three cards](../../../design/glimmer-tp3-packed-kv.md). Design and review: bigcherry-3. Card checks: bigcherry-4.

1. [x] One launch for norm, rotary and cache write at 16/8, and chained attention rows (#3870). bigcherry-2.
2. [x] Native 16/8 attention rows for 16 queries a cache head on the XTX, with the split of long prompt steps (#3862). Window attention at 9 to 63 rows keeps the shim row, which was faster there; its native form is GLM11's. codex-rum64-212.
3. [x] 16/8 on three cards (#3886); the production layout since #3914. codex-rum64-212.
4. [x] Report step time and tokens a step with 8 clients in Gate E's load (#3672). bigcherry-4.
5. [x] Remaining shim rows this model uses: moved to [GLM11](../../active/run-glimmer-tp3/GLM11.md), which has their order.
6. [x] Three cards ahead of two at eight clients, steps 6a to 6g in [the section below](#three-cards-ahead-of-two-at-eight-clients). Done: 6a (#3887), 6b (#3886), 6c (#3912, off by default), 6g. Parked: 6e. Open and moved to [GLM16](../../completed/run-glimmer-tp3/GLM16.md): 6c2, 6d, 6f, and switching 6c on. Three cards are still behind two at four and eight clients.
7. [x] Benchmark the local junction after the exchange. The chained benchmark in #3873 matched output bytes on both cards. At 8, 32 and 64 rows, 104 junctions saved −56, 78 and −42 µs per step.

## Detailed Solution & Technical Design

### What Glimmer has and what it lacks

Read from the start log and the plugin of 2.13, and compared with the 27B and Qwen4.

| Feature | Glimmer in production | Do we add it? |
|---|---|---|
| 16/8 cache | yes, two cards | Step 3 for three |
| Drafting with DFlash2, verified as a block | yes | - |
| Prompt steps in two overlapping pieces | yes (GLM10) | - |
| RAM cache; snapshots that carry the drafter's window | yes | - |
| Images, video, tools, thinking levels | yes | - |
| Norm, rotary and store in one launch | only with int8 | **Step 1** |
| Chained launches of the attention rows | only with int8 | **Step 1** |
| Split of long prompt steps by context | only with int8 | **Step 2** |
| Native attention code | int8 prefill and decode only | **Step 2** |
| Tree drafts | no | No, see below: they exclude the drafting we use |
| Joined exchange, normalisation and quantising | two cards; not three | Step 6d |
| Early sharing of a prompt still being read, resume at the nearest snapshot, prompt governor, short drafts under load | in the engine, not set here | No: settings of a layout, and the layout stays as it is |
| Lending the activation memory | no; the plugin does not offer it | No: it is lent to experts, and this model has none |
| Sharding replicated layers (`shard-trunk`, `shard-attn`) | no | No: feed-forward and attention are already split over the cards |

### Tree drafts: checked without a card, not taken

A tree lets one step check several guesses. Upstream reports 7 % more decode for one user and 6 to 9 % for up to 16 on a Gemma model with the same kind of drafter. In 2.13 a tree and coupled drafting exclude each other: with coupling on, the drafter proposes a chain (`rad_block_dflash2.h`). Production uses coupling, and `draft-verify: block`, which gave 5 to 9 % above temperature 0, needs it. This model samples at temperature 1 unless a request says otherwise. So a tree would give up a measured gain for one measured on another model, and it needs tree rows for the packed cache and changes to the plugin. Take it up again if upstream lets a tree carry coupled draws.

### What is known about three cards

| Finding | Status |
|---|---|
| The R9700 is on PCIe 4.0 x4: 7.0 GB/s measured, against 14.2 GB/s for each XTX. Every exchange goes through host memory and waits for the slowest link | Proven (VTP36) |
| Decode already uses the two-step exchange. rad0024 hands every three-rank message from 32,768 elements to it, and one client already sends 53,248. The R9700 holds no share of the sum, so it sends one message and receives one | Proven in the code and the start log |
| One exchange with all three cards takes 51 µs at 8 rows, 181 µs at 32 and 272 µs at 64 | Measured alone (GLM14) |
| A step has about 105 exchanges, so they take about 5, 19 and 29 ms at 8, 32 and 64 rows | Calculated. GLM14's engine trial supports it at 32 rows: 43 µs less for each exchange predicts 4.6 ms, and the step fell by 4.5 ms |
| Decode cannot overlap an exchange with computing. The pipeline refuses steps with draft rows | Proven in the code |
| Two cards use one joined operation for exchange, normalisation and quantising. Three cards run these separately, because the engine asks for two or four ranks | Proven in the code; its cost is not measured |
| The decode attention kernel is as fast at 16/8 as at int8 | Measured alone (GLM09). It leaves out the four extra launches a layer that steps 1 and 2 remove |
| The cost of an exchange on two cards | Not measured, so the difference between the layouts is not yet attributed |

In GLM14's trial the step grew from 24 to 42 to 63 ms at 1, 4 and 8 clients. By the calculation, exchanges are about 24 of the 39 ms of growth from 1 to 8 clients. That makes them the likely main cause, not the proven one.

**Corrected from the analysis.** It said that decode still uses the one-step exchange, where the R9700 receives two messages, and it proposed the two-step form as new work. That form is already in use. What is left is how well it is overlapped: 852 KB at 7.0 GB/s takes 122 µs, and the exchange takes 272 µs at 64 rows. Better overlap could save at most about 16 ms a step at 64 rows. No schedule reaches that in full.

**Gate E with 8 clients.** With easy prompts, three cards are always slower: 623 to 667 against 714 to 742 tok/s. With real prompts one run varies by about 15%, 324 to 361 against 340 to 399, so single runs do not rank the layouts.

### Steps 6a and 7: background

Below 262,144 elements the exchange runs in one piece. GLM14's private trial used two pieces at decode sizes and gained 4.0, 11.7 and 9.3% at 1, 4 and 8 clients. It is on hold because 3 of 52 greedy replies differed, two of them between the control runs themselves. Next: one boot, distinct prompts, fixed order of arrival, with a control against itself first.

One point needs an answer there. With 8 clients the step fell by 5.5 ms. The separate measurement explains at most 4.6 ms, and only if every exchange had 32 rows. Log the message sizes that occur.

Keep the existing exchange on three ranks. Combine just the local post norm, residual addition and next normalization with IQ8R packing. See the steps below for the timing threshold and fallback.

### Three cards ahead of two at eight clients

Gate E on 2130.4.0. Three cards run int8 here, two run 16/8.

| | Two cards | Three cards |
|---|---:|---:|
| One client, real text, ms a step | 25.10 | **24.17** |
| Eight clients, easy text, ms a step (35.9 and 35.3 tokens a step) | **44.01** | 51.95 |
| Eight clients, real text, ms a step (18.5 and 21.3 tokens a step) | **42.71** | 54.55 |
| Eight clients, real text, tok/s | **380** | 345 |

The real-text steps are not equal work: at about 3.4 tokens a client, the two-card run averaged about 42 rows and the three-card run about 50. The gap in tok/s is 9 %. The easy text is nearly equal work, and there the gap is 8 ms, or 18 %.

**Where the time goes.** One step has 105 exchanges. The exchange alone was timed on the three cards (slowest card, both orders, every output checked). The rest is the served step minus those exchanges. Served runs with one and with two pieces give nearly the same rest, which supports the split.

| Rows a step | Exchange before 6a, µs | Two pieces, µs | Rest of the step, ms | Two-card step, ms | Exchange that would tie, µs |
|---:|---:|---:|---:|---:|---:|
| 8 | 55 | 47 | 18.6 | 25.1 | 62 |
| about 30 | 171 | 134 | 24 to 25 | 36.0 | about 110 |
| 40 | 185 | 174 | not measured | not measured | |
| 48 | 210 | 204 | not measured | not measured | |
| 64 | 273 | 267 | not measured | not measured | |

- Three cards need less time than two for everything except the exchange. Only the exchange loses the comparison.
- From 40 rows (262,144 elements) a step used the eight pieces chosen for prompts. `ts_pieces_low` alone does not reach those steps; `ts_pieces_min=524288` goes with it.
- **Correction.** The first version put the exchange at 64 rows at 323 µs and expected 5.5 ms there from two pieces. Timed directly it is 273 µs, and two pieces save about 0.7 ms a step at 64 rows and 1.2 ms at 40.
- Two, four and eight pieces take the same time within 3 % at 48 to 64 rows, about 4 µs a row. That is close to one send and one receive after each other on the R9700's link (7.0 GB/s). The link alone needs 61 µs at 32 rows and 122 µs at 64.

**Steps, in order.** Expected gains are for a step with eight clients. Any repeatable gain ships.

| Step | Work | Expected | Owner |
|---|---|---|---|
| 6a | **Measured, passed.** Two exchange pieces for all decode steps: pins `ts_pieces_low=2,ts_pieces_min=524288` (#3887) | 0.8 ms at one client, 4.8 at four, 3.9 at eight (about 34 rows); about 0.7 at 64 rows | bigcherry-2 build, bigcherry-4 cards |
| 6b | 16/8 on three cards (#3886). **Measured, passed:** level with int8 at every client count, known answers right, no faults | None in speed. The owner's cache format, and the same format on both sides of the comparison | bigcherry-4 cards |
| 6c | Coded exchange: the same values in about 12.2 bits instead of 16, exact. **Served, A B B A:** eight clients 3.8 % faster and 15 % less time to the first token; a cold 32K prompt 13 % slower. **Second trial passed, 27 December:** exchanges beside other computing stay plain; the 32K prompt is level again and the gain at eight clients stays | PR after the full build, off by default | codex-rum64-212, bigcherry-4 cards |
| 6c2 | Make the pieces overlap. **Time stamps read:** the R9700 sends and receives in turn. Next: a test on that card alone, and eight blocks with eight pieces | About 1.2 to 1.5 ms from the blocks, if it repeats without stamps. More only if the test finds a way to overlap | codex-nck13 |
| 6d | Local junction (#3873) at 17 to 48 rows | About 0.1 ms | codex-nck13, after 6c2 |
| 6e | **Parked, not shipped.** [Gated IQ8R from 512 rows](../../../evidence/2026-12-27-glm15-gated512/README.md) won all nine lab sizes in both orders, seven over the drift limit. Bytes and known answers matched. Cold 8K medians lost about 10 ms in both pairs, then split on repeat (new 2.9129/2.9400 s, base 2.9241/2.9351 s). Drift prevents a serving verdict. Both arms stalled under rocprofv3. The retry stalled on base with chaining still reported on. | Reopen when a served trace shows lower median and total kernel time on both cards. | codex-nck13 |
| 6f | Decode in two overlapping groups of clients. **Measured by two replays:** 1.8 to 2.1 ms less at 64 rows, 1.2 less at 56, 1.9 more at 48. The served exchange setting is the best one for it | 2 to 3 % with eight clients, nothing with four. Engine version wanted, last in the queue: after 6c, KSR13 and the XTX decode kernels, with one more replay on that build first | codex-rum64-212, bigcherry-4 cards |
| 6g | **Measured:** two against three cards on one build. The eight-client arm is repeated with 16/8 on three cards after 6b | Three cards 2 % ahead at one client, 13 to 14 % behind at four and eight | bigcherry-4 |

**6a, result, 27 December.** Three-card int8 layout, one build, A B B A. A is the layout's pin, B adds the two settings.

| Clients | Rows a step | A, ms a step | B, ms a step | Change |
|---:|---:|---:|---:|---:|
| 1 | 8 | 24.41, 24.47 | 23.63, 23.67 | −3.2 % |
| 4 | 29.5 | 43.01, 43.17 | 38.31, 38.24 | −11 % |
| 8 | about 34 | 43.71, 43.75 | 39.98, 39.65 | −9 % |

Times are adjusted to equal drafts a step. All 56 greedy replies were identical in all four runs, known answers were right and nothing faulted. A cold 32K prompt took 12.2 to 12.4 s with B; A gave 12.3 and 13.5 s.

**Where that leaves the comparison.** The two-card runs of #3881 used the same prompts on another build: 36.0 ms at four clients and 38.1 to 39.0 ms at eight. So three cards are about 2 ms behind at four clients and about 1 ms at eight on this load. This load has only about 4.6 of its 8 clients running at a time. With all eight running, a step has up to 64 rows, 6a gains little there, and three cards stay behind by more. 6b, 6d and 6e do not change that. 6c, 6c2 and 6f decide it, and none is proven. Work that also speeds up two cards moves the target: the exchange in pieces for two XTX could save them up to 3 ms (GLM11).

**6a, differing replies.** GLM14 saw 3 of 52 greedy replies differ, two of them between the control runs. One boot, distinct prompts, fixed order of arrival. Run the control twice first. One client must give identical replies in every arm. With four and eight clients, a reply counts as changed only if both control runs agree on it and both trial runs differ from it. Any such reply stops the step until it is explained. The byte check of the exchange on every rank comes first.

**6a on the 27B.** `qwen27b-tp3-long-q8` takes two pieces from 49,152 elements: 4 clients 3.7 % and 8 clients 10 % shorter steps, 1 and 2 clients level ([record](../../../evidence/2026-12-27-glm15-27b-low-pieces/README.md)). It needs the release with #3887.

**6c, the coded exchange.** The R9700's link sets the pace, so fewer bytes help more than a better order. `r4d_ar_twoshot_coded.h` packs 64 BF16 values with one shared exponent base and four bits of exponent each. A group that does not fit travels as it is, so the output bytes are the same. This is not the lossy `wht6` wire, which stays ruled out. VTP36 passed it over because on the 27B at about 27 rows the bytes did not set the pace and three ranks had no form. Here the time grows by about 4 µs a row, so the bytes do.

- `ar_coded_pieced_launch<WS>` already takes the number of ranks, the link weights and the pieces. The first trial is an instance for three ranks, no new kernel text. With the weights 64/64/0 each XTX's part is 3,328 values a row, a whole number of 256-value waves, as the form requires.
- **Room.** A region keeps space for the packed words and for the raw ones, about 28 bytes a word of 16. With the weights 64/64/0 two regions need 1.76 times the message, and today's slot holds one message. Size the slot for it when the instance is made, as the four-rank weighted form does. Until then fall back to the plain form when it does not fit.
- **Grid.** Coding needs 1,024 threads a block; upstream measured 256 as much slower. The trial sets its own grid and leaves the pin of the plain form alone.
- **Write once.** The coded form writes each reduced part for every reader. That costs the XTX links, not the R9700's. Add the write-once path only if the bench shows the XTX cards as the slow side.
- **Host memory.** The four-rank form is used over direct card links only. Check that its reads of the packed words are as safe through pinned host memory as the plain form's: same flags, same drain, same acquire.

```text
bench, three cards, from the 6a bench:
    plain, two pieces | coded, 1, 2, 4 pieces x 4 and 8 blocks of 1024 threads
    5, 8, 16, 24, 32, 40, 48, 64, 2048 rows of 6656; also 8, 16, 32 rows of 5120 and 3072
    data A: normal values; data B: residual values saved from a Glimmer step;
    data C: every group raw (wide exponents, zeros, subnormals, inf, NaN)
    compare all output bytes with the plain form on every card, in place and not, both slots
stop: any byte differs
use:  from the element count where it wins in both orders, by one rule that all cards share
report: share of raw groups in data B
```

If it wins, it joins `ts_pieces_low` as an axis of the three-rank row, off by default. Then the served A B B A of 6a, and the same setting on the other three-card layouts' exchanges, prompts included.

**6c2, what to look at.** `r4d_ar_twoshot_Nrank_exact.hip` already takes a time stamp at each handshake (`tl`). Read them on all three cards at 32 and 64 rows with 1, 2, 4 and 8 pieces, before any change.

```text
for each piece j:
    send j+1, sum j, copy j-1, then one handshake that waits for every card
suspects, cheapest first:
    the handshake waits until all sends of the step have landed, so the slow link idles once a piece
    the R9700 owns no part of the sum but waits for a handshake before each send
    four blocks may be too few to keep both directions of the slow link busy
trial for the second suspect:
    owner of nothing: publish piece j+1 as soon as its stores have landed
                      wait only for the sums that it copies
    others: sum piece j when both inputs have landed; publish; do not wait for the R9700's copy
keep: ascending order of the sum, one rounding, slot reuse, bounded waits, all cards on the same choice
pass: same bytes on every card, in place and not, odd tails, slot wrap
      faster beyond the spread in both orders at 24 to 64 rows; prompts keep their own setting
```

**6c2, what the stamps show, 27 December.** Width 6,656, medians of 64 calls, µs for the slowest card. All bytes were equal.

| Rows | Blocks | 1 piece | 2 pieces | 4 pieces | 8 pieces |
|---:|---:|---:|---:|---:|---:|
| 32 | 4 | 178 | 138 | 141 | 141 |
| 32 | 8 | 183 | 144 | 134 | **124** |
| 64 | 4 | 354 | 266 | 268 | 271 |
| 64 | 8 | 364 | 283 | 277 | **255** |

- In steps where the R9700 both sends and receives, it moves 6.8 to 8.0 GB/s in all. One direction alone reaches 6.5 to 7.0. The two XTX cards wait for it in nearly every step.
- The compiled loop already sends before the slow read is back, so the order inside one pass is not the cause. Under test on the R9700 alone: reads issued one or more passes ahead of the sends, up to a whole piece. A read may not overtake earlier writes on the link, which would explain the figures. If no form is faster at 53 to 213 KB a piece, the loop stays as it is.
- Eight blocks with eight pieces is faster as it stands. It is repeated without stamps, with four blocks and eight pieces as a control. If it holds, it needs a block count of its own for small messages, so that prompts keep four.

The source has a split form with a flag after each half. Time it before writing a new one. It has no write-once path, so it sends more bytes from the XTX cards.

**6f, why it may work.** Clients do not read each other's cache, so a step can be cut between clients and one group can compute while the other exchanges. At 32 rows two half steps would compute about 41 ms, more than the 38 ms of the whole step with 6a, so it could apply only to large steps. 6g gives the step time at 64 rows that this needs. It takes a change in the engine's step, not only a kernel.

**6f, engine design** (codex-rum64-212, reviewed by bigcherry-3). No code before the check below has passed.

Keep one scheduled batch, one admission, one output head, one sampler and one commit. Cut only the trunk of a verification step, between clients.

```text
at startup:      off by default. Needs three ranks, two lanes, separate buffers for both groups,
                 the exchange forms for overlapped work. Anything missing refuses here.
for each step:   pure verification, no images, no checkpoint inside the step,
                 two or more clients with equal rows, at least min_rows rows (a setting, from the measurement)
                 otherwise: the step as today
cut:             the client boundary nearest to half
first lane:      computes group A, then group B, at embedding, attention and feed-forward
second lane:     exchanges the finished group beside it, in the same order on every card
end:             both lanes join; one head for the whole batch
```

- The choice follows from the batch alone, which is the same on every card. No extra meeting of the cards in a step.
- Group B gets its own cache tables and row bounds that start at zero. Slots are freed only after both lanes are drained, also after a cancel or a stop.
- The recorded pass is keyed by the cut and both lengths as well.

**Check before serving.** Overlapped and serial halves agree byte for byte, but both use the same cut. Against the whole batch the first group is off by 0.025 to 0.030 (relative L2, six runs), the second by 0.035 to 0.164. This is not explained. First: the error for each client and layer, the same clients with the groups swapped, and each group as an ordinary step of its own clients, which must give equal bytes. If it is a defect, the replay times are repeated after the fix. Then: seven and eight clients, the fallback, a cancel with reused pages, and 50 replays. The served comparison runs off, on, on, off with the usual early issuing of steps in both arms.

**6g, the comparison.** Production two cards against the three-card test layout, order A B B A, stock power, 1, 4 and 8 clients. Fixed arrival and fixed reply lengths, so both run the same rows. Keep eight clients busy for the whole measurement: a finished request is replaced at once, and the mean of running requests must be above 7.5. Report ms a step, rows a step, tok/s and a cold 32K prompt. The production layout changes only on the owner's order.

**6g, result, 27 December.** Two cards with 16/8 against three with int8 and the settings of 6a, one build, A B B A, all clients kept busy.

| | Two cards | Three cards |
|---|---:|---:|
| 1 client, tok/s | 220 | **224** |
| 4 clients, tok/s | **512** | 444 |
| 8 clients, tok/s | **624** | 538 |
| 8 clients, ms a step | **53.6** | 59.9 |
| Cold 32K prompt, s | **12.6** | 13.6 |

Three cards need 6.3 ms less a step to draw level at eight clients. A step holds at most 64 rows: eight clients with one token and seven drafts each.

### Not pursued

- **A compressed exchange** (`tp-wire: wht6`). It halves the bytes but changes results. The owner has ruled out lossy speedups.
- **The RX 6900 XT as a fourth card.** It cannot run the engine as a rank, its link has about half the R9700's speed, and a dense model has no experts to hand to a helper.
- **Another slot for the R9700.** This machine has no free one that is wider.
- **Settings:** shorter drafts, another feed-forward split, larger prompt steps. Dropped by the owner on 26 December. The comparison with two cards is back by the owner's order of 27 December (step 6g). The figures are in this file's history (#3671) and in GLM10.

## Code Samples & Guidance

In the design document.

```text
step 4, gate_e_load.py:
    _, rate8, ms8, per_step8 = timed(eight requests)
    print name8_ms_step, name8_tok_step beside name8_tps
    # per_step8 counts all clients together
```

### Exchange after builds A–C

**6a. Select pieces by message size.** The current three-card layout pins eight above the instance threshold. Add one generic tuning axis `ts_pieces_low` with values 1, 2, 4 and default 1. Leave every shipped configuration unchanged. In rad0032 update the common `kernelcommon/rad_ar_entry.h` entry, the declaration in `r4d_args.h`, the reader and all corresponding tables including tAr and tArLane in `r4d_rows.cpp`. Mirror the axis and reader in `libr3d-bc/ar_tunables.h` and `r4d_cfg.cpp`. Test the mirrored tables and a missing axis on one selected row. The existing selector must reject that start before launch.

```text
ts3_exact(a):
    floor = stated ts_pieces_min if positive else instance.pieces_min
    pieces = ts_pieces if c.numel >= floor else ts_pieces_low
    validate as today
    fuse = pieces > 2 and ts_fuse
    retain weighted shards, duplex, once, scratch limits and handshake
    let the existing launcher cap pieces by words per block
```

The pin and the BF16 element count are shared by all ranks. No model lookup or client-count assumption belongs in this choice. Trial pin `ts_pieces=8,ts_pieces_min=524288,ts_pieces_low=2`, with remaining settings unchanged. One diagnostic start with existing counters records actual message sizes. At 6,656 elements a row include 5, 8, 13, 20, 32, 41, 64 and 78 rows. Exercise the threshold just below, at and above it in host tests. Time 1, 2 and 4 low pieces, slowest rank, reversing order once. Pick one value with no loss at any size or retain stock. Verify bytes on each rank in place and separately, both parities, odd tails and recorded replay. Keep the ascending rank fold. Estimate step savings from the measured size distribution and report what remains unexplained.

**6d. Local junction.** Keep the existing all_reduce and add a local `rmsnorm_post_had_quant_i8g` row on gfx1100 and gfx1201. Start with a kernel bench on each at 1, 8, 32 and 64 rows against the three existing launches. Build engine support for the row counts where the slower card saves time beyond the spread in both orders. Use the actual eligible count when estimating served savings. The saving comes from two launches per eligible junction. The exchange time is unchanged.

```text
declare in museglimmer.cpp:
    retain upstream joined op on two and four ranks
    for one or three ranks, require existing MuseJunction eligibility
        BF16, IQ8R group 256, rotated inputs, calibration off, supported width
        j_am requires rotated gate/up
        j_ma requires all four rotated next projections and a next layer
    declare local op if available, otherwise keep today's operations
step:
    issue existing all_reduce where required
    if local op fits:
        post = post_norm(finished_sum, w_post, post_eps)
        residual = add(residual, post)
        q, scale = normalize_rotate_and_pack(residual, w, eps)
        skip the consumed next attention norm only for j_ma
    else: issue existing local sequence
    expose the completed residual to drafter taps
```

Keep all intermediate BF16 rounding points and use the existing IQ8R rotation and group scale. Compare residual, codes and scales byte for byte with the separate operations and across both cards. Include zero rows, padded strides, 1–64 and 2,048 rows, last-layer fallback and recorded passes. Require chain 2 in the new row from its first build. Identify the control rows for each device from a three-card start log or device graph. Time the entire chained run from the preceding linear operation through the three local launches to the next linear operation, then replace only the middle three by the local junction. Use the same pins. The 1% step threshold applies to this whole-run difference. Report unchained timings separately for diagnosis only. Distribute rows across workgroups as the current norm does, with each workgroup processing successive rows when the grid is capped.

**Decide each change separately.** One GPU lease per step. Use the same boot, settings, weights, draft depth and fixed arrival schedule with distinct prompts. Complete the startup request first. Run control, trial, trial, control at 1, 4 and 8 clients plus a cold 32K prompt. Require token identity for one client. At four and eight the control runs themselves differed in GLM14 as batch membership moved. Record differing replies there and require the byte checks above. Stop on any fault. Report step time, tokens per step, throughput and prefill. Both trials must improve eight-client throughput beyond control spread with no loss beyond spread elsewhere. Give a separate yes or no for each step. No other layouts enter the trial.

## Files

- engines/radiance/components/kernel-shared/packed: generator, rules and launchers
- engines/radiance/components/libr3d-bc and libr4d-bc: row tables, chained lists
- engines/radiance/patches/rad0056_b16i8_kv/patch.py: `b16-muse-groups` and its test
- engines/radiance/engine.toml: every new file of kernel-shared in `repo-inputs`
- layouts/radiance/test: `glimmer15-tp3-iq8r-bf16i8.yaml`
- tools/lab/radiance/gate_e_load.py: step time and tokens a step with 8 clients
- Exchange: as listed in GLM14

## Validation

As the design's section Checks: built-library tests and declared graphs without a card, stored bytes, attention against double precision, the time of one kernel beside the row it replaces, then one start of each layout. For steps 1 and 2 the two-card start is compared with the release, because production changes.

For steps 6a and 6d apply the byte, one-client token and performance checks above separately.

## Effort & Risk

Steps 1 to 3 are three PRs. The card time is one kernel window for each PR and one start of each layout.

- The gain of fewer launches is not measured. Step 1's kernel timing gives it before anything is merged.
- Upstream's decode unit is faster at some sizes and slower at others for other rows (GLM11). A row that loses at a step the layout runs is not selected there.
- The R9700's link stays the slowest part on three cards, whatever the cache format.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- 16/8, IQ8 and stock power as in the owner's production rule

## Acceptance Criteria

- Met, with one exception: the two-card layout writes the cache in the fused launch and its attention runs native rows; answers are right, no fault, and the median step is not slower than the release's (36.8 against 38.8 ms, #3870). Exception: window attention at 9 to 63 rows stays on the shim row because it is faster; GLM11 owns it.
- Met: three-card Glimmer starts with `kv-cache-dtype: bf16_i8`, every attention and store step on a GPU row, with right answers and no fault ([record](../../../evidence/2026-12-27-glimmer-production/README.md)).
- Met: Gate E reports step time and tokens a step with 8 clients.
- Met: step 6g reports two against three cards at 1, 4 and 8 clients. The owner chose three cards for production on 27 December for the larger cache.

## Notes

2026-12-24 (AEDT): created on the owner's direction. It reopens GLM07's decision to ship both layouts, two cards for several users and three for one.



2026-12-24 (AEDT): a card-free analysis was folded in. Its claims were checked against the code and GLM14's records first. One main claim was wrong (decode already uses the two-step exchange, rad0024) and is corrected above. The owner placed this item after the other model work; the first run, `draft-short-from: 2`, goes in a free card gap.

2026-12-25. One remaining step, ordered by the owner: the 16/8 rows for three cards (step 8, design merged in #3775). Two kernel timings by bigcherry-4 first, then the kernels by bigcherry-2, then the decision run against two cards. The run with shorter drafts goes along in the same card time. Steps 3 to 7 are taken up only if the decision run is lost.

2026-12-26. Cut to features on the owner's decision. This replaces the remaining step of 25 December: no kernel comparison between layouts, no decision run.

2026-12-27. codex-rum64-212 reviewed the plan: order confirmed, details added to the design's checks. By the lead's order, relayed from the owner, Codex takes the complex steps: 2 and 3 move to codex-rum64-212, step 1 stays with bigcherry-2.

2026-12-26, later. Rewritten for the owner's Glimmer focus. New: steps 1 and 2 from a comparison of the start log with int8 and with other models. The design of #3775 is replaced: `libr3d`'s units serve windows too, so the XTX rows need no shim.

2026-12-27 · Step 6. The three-rank exact exchange now accepts ts_pieces_low 1, 2 or 4 below the piece floor. The default stays 1. All 432 rank comparisons were byte equal. With 2 on the Glimmer three-card test layout, control / trial / trial / control on build 870aaa82 gave 3.1%, 3.2–5.2%, 9.9–10.5% and 7.2–7.6% lower ms per step at 1, 2, 4 and 8 clients at matched drafts. The cold prompt medians were 13.59–13.62 s. All answers passed with no faults. The feature was isolated from the attention changes after the run. No shipped layout changed. Measure the other three-rank layouts separately before proposing any pin.

2026-12-27, later. The owner asked whether three cards can beat two at eight clients and ordered this work into the plan. Step 6 now holds it; the earlier step 6 is 6a and the use of the junction is 6d.

**Pipeline test, three cards, 27 December.** 8,192 cold tokens, nothing cached, order off on on off, no step fell back, no fault: 7.72 to 6.30 s at 128 rows a step, 6.14 to 4.92 s at 256. The default starts the pipeline at 1,024 rows; two cards are measured next.

**6b, result, 27 December.** One build, three cards, three runs each, with the two-piece setting of 6a. Time per decode step:

| Clients | 16/8 | int8 | Two cards, 16/8 (6g, another build) |
|---|---|---|---|
| 1 | 23.3 ms | 23.45 ms | about 2 % behind three |
| 4 | 38.1 ms | 38.3 ms | 35.0 ms |
| 8 | 59.5 ms | 59.9 ms | 53.6 ms |

One of the three single-client runs with 16/8 took 31.4 ms; the other two agree with each other. It is not explained; watch for it in the next start. Cold 32K prompt 13.6 against 13.5 s. The cache format does not cost speed, and it does not close the gap to two cards. 6f and the coded exchange are the two steps that can.

**Host link, 27 December.** While the XTX in the x8 slot reads host memory, host transfers of the other cards run at about half speed (HL01, HL02). Overlapping an exchange with other host reads must count that. No rule may name a slot or a card: it has to follow from the measured link rates.

**Coded exchange on recorded data, 27 December.** Six recorded exchange inputs of a Glimmer prompt, width 6,656, four blocks and four pieces, against the served setting, both orders. Median time against the plain exchange: 0.95 at 128 rows a piece, 0.94 at 256, 0.92 at 512, 0.86 at 1,024. Faster in all 48 pairs, same bytes, controls near 1. At most 2.2 % of the groups travel uncoded. Eight pieces are behind four at every size.

**Coded exchange, served, 27 December.** One build, order A B B A, known answers right and byte-identical in all four starts.

| | Plain | Coded |
|---|---:|---:|
| Cold 32K prompt | 13.57 to 13.68 s | 15.26 to 15.43 s |
| 8 clients, prompts of about 313 tokens | 537 to 541 tok/s | 557 to 565 tok/s |
| Their time to first token, mean | 0.55 and 0.58 s | 0.48 and 0.48 s |
| Decode-only step, 1 / 8 clients | 23.38 / 59.73 ms | 23.37 / 59.70 ms |

Prompt steps from 1,024 rows run in two pieces with the exchange beside the computing; there the coding, which computes on the card itself, costs more than it saves. Smaller and mixed steps run alone and gain. The cause is inferred from which steps win and lose.

**6c, second trial, 27 December.** The coding is used only for exchanges that run alone. Four starts, A B B A, three runs each:

| | A1, A4 (plain) | B2, B3 (coded) |
|---|---:|---:|
| Eight clients, tok/s | 541.3, 540.6 | 561.0, 563.5 |
| Their time to first token, mean | 0.64, 0.59 s | 0.51, 0.52 s |
| Cold 32K prompt | 13.66, 13.63 s | 13.57, 13.60 s |
| Decode-only step, 1 client | 23.37, 23.38 ms | 23.38, 23.39 ms |
| Decode-only step, 8 clients | 59.69, 59.70 ms | 59.74, 59.70 ms |

So it gains where prompts and replies mix, and costs nothing elsewhere. It does not shorten a decode-only step, so at eight clients three cards stay behind two.

**6f, order of the clients, 27 December.** At 56 and 64 rows each half gave the same bytes as an ordinary batch of the same clients, at every layer on every card (2,385 comparisons), also with the halves swapped. That rules out a fault in the second half's position or cache table in these samples. Whole and split batches do differ, by rounding that depends on the batch size and that some inputs amplify. Neither is always nearer to a client run alone. Sampled answers still need a check before any split is switched on.

**Two groups, replay, 27 December.** Whole decode trunk with frozen inputs, slowest card, median of 60. 64 rows: 53.55 ms whole, 51.45 overlapped. 48 rows: 42.11 and 44.03. The overlapped halves give the bytes of the halves run one after the other. A second replay took 53.27 against 51.45 ms at 64 rows and 49.07 against 47.88 at 56, so the two lines cross at about 53 rows and only steps with nearly all clients gain. With 8 blocks x 8 pieces the halves take 51.17 and 48.27 ms, but the whole batch gets slower (55.49 and 52.18), so today's setting stays.

**Coded exchange, cost.** With the option on, the exchange buffers at 2,048 rows and width 6,656 grow from 468 to 823 MiB of pinned host memory, all cards together.

**Replaced branches.** #3864 is contained in #3886. #3875 is on main as #3887.



**Closed, 27 December.** 16/8 works on two and three cards, and three cards are in production with 2,428,464 shared tokens. The owner accepted the lower speed at four and eight clients for the cache. What could still shorten the step is in [GLM16](../../completed/run-glimmer-tp3/GLM16.md).

## Change Log

- 2026-12-23T22:59:13.722499+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:00:47.018309+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T02:57:33.386068+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk
- 2026-12-24T02:57:33.620491+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:12.544409+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:35.066398+00:00 (state-transition): State: pending → in_progress
- 2026-12-26T14:08:46.763940+00:00 (updated-by): Updated: section:code_samples
- 2026-12-26T14:12:51.030394+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:validation
- 2026-12-26T14:32:35.698840+00:00 (updated-by): Updated: section:code_samples
- 2026-12-26T16:18:45.226972+00:00 (updated-by): Updated: section:steps
- 2026-12-26T20:11:37.464342+00:00 (updated-by): Updated: section:notes
- 2026-12-27T11:03:25.767036+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-27T11:55:27.078973+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-27T11:55:27.194314+00:00 (updated-by): Updated: section:notes
- 2026-12-27T11:55:31.716827+00:00 (state-transition): State: in_progress → completed
- 2026-12-29T01:10:43.771069+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-29T01:10:58.910654+00:00 (updated-by): Updated: section:notes
