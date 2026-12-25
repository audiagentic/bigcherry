---
id: GLM15
order: 0
plan: run-glimmer-tp3
state: in_progress
created-at: '2026-12-23T22:59:13.722499+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Glimmer on three cards must beat two cards at every load

## Description

The owner wants the production layout of each model on all useful cards, and three cards must then beat two. Glimmer comes first. Today three cards win for one user and lose for many.

Gate E on release 2121.1.1, two cards at 16/8 and three at 8/8:

| | Two XTX | Two XTX and R9700 | Three cards |
|---|---:|---:|---|
| One client, tok/s | 119 | 129 | 8% faster |
| Eight clients, tok/s | 397 | 327 | 18% slower |
| Prefill of about 1,000 tokens, tok/s | 2,690 | 2,280 | 15% slower |
| Shared cache, tokens | 1,567,472 | 3,695,424 | 2.4 times, partly from 8/8 |

Older lab runs show the same turn: 24 to 26 ms a step against 27 with one stream, 35 to 36 against 33 with four. On longer prompts three cards win once the prompt step is larger: 2,880 to 2,960 tok/s at 33.7K with steps of 8,192 on Radiance 2.12, against 2,640 on two cards on the version before ([runs](../../../evidence/2026-12-22-glimmer-tp3-exchange/README.md)).

The loss with several clients has not been traced. A larger batch gives each card more rows, makes each exchange between the cards larger, and lengthens the wait for the slowest card. Which of these dominates decides the work.

## Steps

Design and review: bigcherry-3. This work comes after the other model work. The card runs use free gaps.

1. **Report step time and tokens a step with 8 clients** in Gate E's load. The tool measures both and drops them. bigcherry-4. S, no card.
2. **First card run: shorter drafts from two clients on** (`draft-short-from: 2`), two and three cards, A B B A. bigcherry-4. S, settings only.
3. **Trace** two and three cards at 1, 4 and 8 clients, and one 1,000-token prompt. Per card: attention, feed-forward, exchange and waiting. bigcherry-4. S.
4. **Feed-forward split** with less on the R9700, if the trace shows the XTX waiting for it. bigcherry-4. S.
5. **Prompt step of 8,192** with the exchange kept short for running replies. bigcherry-4. Settings only. S.
6. **Exchange:** finish GLM14's choice of pieces by message size. codex-rum64-212. M.
7. **Joined exchange and normalisation for three ranks.** bigcherry-2, only if the trace shows it is worth it. M.
8. **16/8 rows for three cards.** bigcherry-2, as GLM09 and RSC50 plan. L.
9. **Decision run** against the two-card layout, both at 16/8 and each with its best settings. bigcherry-4.

Steps 1 to 6 come before the rows of step 8. They show whether three cards can win at all.

## Detailed Solution & Technical Design

### What is known

A card-free analysis on 2026-12-24 (AEDT) read the code, the Gate E records and earlier runs. The table holds what survived a second check.

| Finding | Status |
|---|---|
| The R9700 is on PCIe 4.0 x4: 7.0 GB/s measured, against 14.2 GB/s for each XTX. Every exchange goes through host memory and waits for the slowest link | Proven (VTP36) |
| Decode already uses the two-step exchange. rad0024 hands every three-rank message from 32,768 elements to it, and one client already sends 53,248. The R9700 holds no share of the sum, so it sends one message and receives one | Proven in the code and the start log |
| One exchange with all three cards takes 51 µs at 8 rows, 181 µs at 32 and 272 µs at 64 | Measured alone (GLM14) |
| A step has about 105 exchanges, so they take about 5, 19 and 29 ms at 8, 32 and 64 rows | Calculated. GLM14's engine trial supports it at 32 rows: 43 µs less for each exchange predicts 4.6 ms, and the step fell by 4.5 ms |
| Decode cannot overlap an exchange with computing. The pipeline refuses steps with draft rows | Proven in the code |
| Two cards use one joined operation for exchange, normalisation and quantising. Three cards run these separately, because the engine asks for two or four ranks | Proven in the code; its cost is not measured |
| The cache format does not explain the speed. 16/8 decode is as fast as int8 | Measured on two cards (GLM09) |
| The cost of an exchange on two cards | Not measured, so the difference between the layouts is not yet attributed |

In GLM14's trial the step grew from 24 to 42 to 63 ms at 1, 4 and 8 clients. By the calculation, exchanges are about 24 of the 39 ms of growth from 1 to 8 clients. That makes them the likely main cause, not the proven one.

**Corrected from the analysis.** It said that decode still uses the one-step exchange, where the R9700 receives two messages, and it proposed the two-step form as new work. That form is already in use. What is left is how well it is overlapped: 852 KB at 7.0 GB/s takes 122 µs, and the exchange takes 272 µs at 64 rows. Better overlap could save at most about 16 ms a step at 64 rows. No schedule reaches that in full.

**Gate E with 8 clients.** With easy prompts, three cards are always slower: 623 to 667 against 714 to 742 tok/s. With real prompts one run varies by about 15%, 324 to 361 against 340 to 399, so single runs do not rank the layouts.

### Step 2: shorter drafts

Today each client sends 8 rows for checking a draft, also with 8 clients. With `draft-short-from: 2` it sends 4 from two clients on. The 27B already ships this. The Glimmer plugin supports the short block, and a chain drafter uses it only when the setting is given.

Prediction for three cards with 8 clients: about 9.5 ms less exchange in each step (272 to 181 µs), and fewer accepted tokens. Easy prompts accept nearly all 7 drafts, so they may lose. Report easy and real prompts apart.

| Result | Then |
|---|---|
| Three cards gain more tok/s than two | The exchange explanation holds. Keep the setting where it wins |
| Both gain equally | Take it for both layouts; it does not decide this item |
| The step falls by much less than 9 ms | The exchange model is wrong. The trace of step 3 decides |
| Any loss at one client | Look for a fault: one client must not use the short block |

### Step 3: what the trace must answer

| Finding | Then |
|---|---|
| Exchanges take the extra time, all cards busy equally | GLM14 (step 6), then the joined operation (step 7) |
| One card computes longer than the others | Change the split (step 4). If the longest part is one kernel, fix that kernel |
| Normalisation and quantising after the exchange are a visible share | The joined operation (step 7) |
| Cards wait for the drafter or for the host | The drafter's own step on three cards; overlap is GLM13's subject |
| The step is as fast as on two cards, but fewer tokens are accepted | Compare tokens a step; the cache format or the draft verification differs, not the cards |

Measure two cards at 8/8 once. Gate E compares two cards at 16/8 with three at 8/8.

### Step 4: the split

Today the feed-forward rows are 7,424, 7,424 and 5,120. More on the R9700 (6,144, 6,144, 7,680) was slower: 30.5 against 25.7 ms with one stream and 41.7 against 35.6 with four. The other direction has never run: 7,936, 7,936, 4,096 and 7,680, 7,680, 4,608. The R9700 already does half of the attention, so it may be the card the others wait for with many rows. The XTX need room for the extra weights; the cache is large enough to give it.

Take the split from the trace: the rows that make both card types finish together at 8 clients, checked at 1.

### Step 5: prompts

Steps of 8,192 tokens with a snapshot every 8,192 gave 2,880 to 2,960 tok/s at 33.7K, against 2,010 to 2,450 with 2,048. With the busy step held at 2,048, the pause of running replies stayed at 1.27 s. Check in this order:

- the snapshot distance: a returning conversation re-reads up to 8,192 tokens instead of 2,048. If that costs more than it gains, keep snapshots at 2,048 and find out what the engine needs to pipeline across one;
- the memory of the larger step;
- a prompt of 1,000 tokens. It fits in one step of either size, so this setting cannot help there. Gate E's figure for it falls into two groups on three cards, about 2,280 and 2,570 tok/s, from one request a run. Repeat it five times before drawing a conclusion.

### Step 6: the exchange

Below 262,144 elements the exchange runs in one piece. GLM14's private trial used two pieces at decode sizes and gained 4.0, 11.7 and 9.3% at 1, 4 and 8 clients. It is on hold because 3 of 52 greedy replies differed, two of them between the control runs themselves. Next: one boot, distinct prompts, fixed order of arrival, with a control against itself first.

One point needs an answer there. With 8 clients the step fell by 5.5 ms. The separate measurement explains at most 4.6 ms, and only if every exchange had 32 rows. Log the message sizes that occur.

### Step 7: the joined operation

Upstream has exchange, normalisation and quantising as one operation for two and four ranks. Three ranks need a row in libr3d-bc and one in libr4d-bc with the same result bits, and the engine's rank check extended. First read REMOVED_KERNELS.md and upstream's three-rank rows. The trace decides if it is built.

### Step 8: 16/8

The XTX ranks need prefill, decode and window rows for 8 query heads on one cache head. The R9700 needs prefill, decode, window and store rows for 16. GLM09 has the details. The engine refuses the packed cache until each rank has such rows, so no 16/8 run on three cards is possible before. At 16/8 the three-card cache is about 2.45 million tokens, still more than the 1.57 million on two cards.

The R9700 rows must use its own matrix instructions, and the XTX rows the native form. On two cards the first 16/8 prefill took twice as long as int8 because it used the translated form.

### Not pursued

- **A compressed exchange** (`tp-wire: wht6`). It halves the bytes but changes results. The owner has ruled out lossy speedups.
- **The RX 6900 XT as a fourth card.** It cannot run the engine as a rank, its link has about half the R9700's speed, and a dense model has no experts to hand to a helper.
- **Another slot for the R9700.** This machine has no free one that is wider.

### If three cards still lose

Then the two-card layout stays in production and the figures go to the owner. A setting that uses two cards for many clients and three for one is not planned: weights are split differently, so it would need a restart.

### Other models

| Model | Three cards against two | Next step |
|---|---|---|
| 27B | Three are in use; a comparison on the current release is missing | One Gate E load run of qwen27b-2xtx |
| NemoChonk | Three are faster: 11.2 against 18.5 ms with two cards and a helper | None |
| Qwen4 IQ8R | Three were slower in December: 14.35 against 13.65 ms, and 110 against 141 tok/s | Same trace method, after Glimmer's result. See the target table in RSC50 |
| Flash-Next | Uses all four | Compare its two four-card layouts (RSC50) |

## Code Samples & Guidance

Candidate layouts are the shipped file plus these lines. All passed the engine's config check and `bc-serve explain`. They belong in layouts/radiance/test once RSC50 creates it, and not in a release.

| Candidate | Base | Change |
|---|---|---|
| tp3-short2 | glimmer15-tp3-iq8r | `draft-short-from: 2` |
| tp2-short2 | glimmer15-tp2-xtx-iq8r | `draft-short-from: 2` |
| tp3-ffn-7936 | glimmer15-tp3-iq8r | `ffn=7936,7936,4096` in `tp-ownership` |
| tp3-ffn-7680 | glimmer15-tp3-iq8r | `ffn=7680,7680,4608` in `tp-ownership` |
| tp3-prefill8k | glimmer15-tp3-iq8r | `max-num-batched-tokens: 8192`, `checkpoint-interval: 8192`, `busy-prefill-chunk: 2048` |

The decision layout combines the winners with `kv-cache-dtype: bf16_i8` after step 8.

```text
step 1, gate_e_load.py:
    _, rate8, ms8, per_step8 = timed(eight requests)
    print name8_ms_step, name8_tok_step beside name8_tps
    # per_step8 counts all clients together

step 2, one card session, same release and power:
    for cards in (3, 2):
        for arm in (shipped, short2, short2, shipped):
            start; warm; load at 1, 4 and 8 clients, easy and real
            keep tok/s, ms a step, tokens a step, draft acceptance
    exchange_saved = 105 * (272 - 181) us      # 9.6 ms predicted on three cards with 8 clients
    compare with ms8(shipped) - ms8(short2)

step 4, split:
    choose ffn_xtx, ffn_r9700 so that
        attn_xtx(64) + ffn_xtx * cost_xtx(64) == attn_r9700(64) + ffn_r9700 * cost_r9700(64)
        ffn values are multiples of 256 and sum to 19,968
```

## Files

- tools/lab/radiance/gate_e_load.py: step time and tokens a step with 8 clients
- layouts/radiance/test: the candidates above
- docs/evidence: the short-draft run, the trace and the decision run
- Exchange: as listed in GLM14. Handover to the two-step form: engines/radiance/patches/rad0024_ts3_decode
- Joined operation, if built: libr3d-bc, libr4d-bc and the museglimmer rank check
- Rows for 16/8: as listed in GLM09

## Validation

Smallest disproving test: step 2, one card session with settings only. If half the rows do not shorten the three-card step by most of the predicted 9.6 ms, the exchange is not the main cause.

Then the trace. If the extra time with 8 clients is mostly exchange, no split can remove it. Only fewer rows, GLM14's schedule and the joined operation are left.

Every comparison: same release, stock power, A B B A, and tok/s, step time and tokens a step at 1, 4 and 8 clients.

Decision run: two-card and three-card layout, both at 16/8, each with its best settings, Gate E's load with 1, 2, 4 and 8 clients, prompts of 1K, 8K, 33K and 132K tokens. Quality against a bf16 cache, as in the bring-up. Record the longest pause of running replies.

## Effort & Risk

Steps 1 to 5 need about two card sessions and one small tool change. Step 8 is the largest part and is needed for the owner's 16/8 rule in any case.

Risks:
- The R9700's link is a property of this machine. Three cards may stay slower with many clients whatever is done.
- Shorter drafts lower the accepted tokens a step. They can win on real prompts and lose on easy ones.
- They may help two cards as well. The comparison must use the best settings of both.
- A split that is best at 8 clients may slow down one client, where three cards win today.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- No split or piece count without a measurement on this layout
- 16/8, IQ8 and stock power as in the owner's production rule

## Acceptance Criteria

- The extra time of three cards with 8 clients is attributed to named parts.
- Three cards at 16/8 are at least as fast as two at 1, 2, 4 and 8 clients and at all four prompt lengths, and faster in at least one. Then the layout is eligible for production.
- Or the figures and the remaining cause are with the owner, and two cards keep the place.

## Notes

2026-12-24 (AEDT): created on the owner's direction. It reopens GLM07's decision to ship both layouts, two cards for several users and three for one.



2026-12-24 (AEDT): a card-free analysis was folded in. Its claims were checked against the code and GLM14's records first. One main claim was wrong (decode already uses the two-step exchange, rad0024) and is corrected above. The owner placed this item after the other model work; the first run, `draft-short-from: 2`, goes in a free card gap.

2026-12-25. One remaining step, ordered by the owner: the 16/8 rows for three cards (step 8, design merged in #3775). Two kernel timings by bigcherry-4 first, then the kernels by bigcherry-2, then the decision run against two cards. The run with shorter drafts goes along in the same card time. Steps 3 to 7 are taken up only if the decision run is lost.

## Change Log

- 2026-12-23T22:59:13.722499+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:00:47.018309+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T02:57:33.386068+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk
- 2026-12-24T02:57:33.620491+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:12.544409+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:35.066398+00:00 (state-transition): State: pending → in_progress
