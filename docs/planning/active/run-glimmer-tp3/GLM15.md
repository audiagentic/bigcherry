---
id: GLM15
order: 0
plan: run-glimmer-tp3
state: pending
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

Design and review: bigcherry-3. Owners are proposals.

1. **Trace the turn.** bigcherry-4. Two and three cards at 1, 4 and 8 clients, and one 1,000-token prompt. Per card: attention, feed-forward, exchange and waiting. S.
2. **Feed-forward split.** bigcherry-4, in the same card session, if the trace shows one card waiting for another. S.
3. **Prompt step of 8,192** with the exchange kept short for running replies. bigcherry-4. Settings only. S.
4. **16/8 rows for three cards.** bigcherry-2, as GLM09 and RSC50 plan. L.
5. **Exchange or kernel work** that the trace points to. Exchange: codex-rum64-212, under GLM14. Kernels on the slowest card: bigcherry-2. Size known after step 1.
6. **Decision run** against the two-card layout, both at 16/8. bigcherry-4.

Steps 1 to 3 come before the rows of step 4. They show whether three cards can win at all.

## Detailed Solution & Technical Design

### Step 1: what the trace must answer

Split the step of the three-card layout at 1, 4 and 8 clients. At 8 clients a decode step has up to 64 rows.

| Finding | Then |
|---|---|
| One card computes longer than the others | Change the split (step 2). If the longest part is one kernel, fix that kernel |
| Exchanges take the extra time, all cards busy equally | Compare message size and number of pieces at 32 and 64 rows with GLM14's method. Today's setting, eight pieces, was chosen from prefill runs |
| Cards wait for the drafter or for the host | The drafter's own step on three cards; overlap is GLM13's subject |
| The step is as fast as on two cards, but fewer tokens are accepted | Compare tokens a step; the cache format or the draft verification differs, not the cards |

Also measure two cards at 8/8 once. Gate E compares two cards at 16/8 with three at 8/8, so part of the difference may come from the format.

### Step 2: the split

Today the feed-forward rows are 7,424, 7,424 and 5,120. Only one other split was tried, with more on the R9700 (6,144, 6,144, 7,680), and it was slower. The other direction is open: 7,936, 7,936, 4,096 and one step between. The R9700 already does half of the attention, so it may be the card the others wait for with many rows. Each value is a multiple of the kernel's block. The XTX need room for the extra weights; the cache is large enough to give it.

Take the split from the trace: the rows that make both card types finish together at 8 clients, checked at 1.

### Step 3: prompts

Steps of 8,192 tokens with a snapshot every 8,192 gave 2,880 to 2,960 tok/s at 33.7K, against 2,010 to 2,450 with 2,048. With the busy step held at 2,048, the pause of running replies stayed at 1.27 s. Check in this order:

- the snapshot distance: a returning conversation re-reads up to 8,192 tokens instead of 2,048. If that costs more than it gains, keep snapshots at 2,048 and find out what the engine needs to pipeline across one;
- the memory of the larger step;
- a prompt of 1,000 tokens. It fits in one step of either size, so this setting cannot help there. The trace of step 1 covers it.

### Step 4: 16/8

The XTX ranks need prefill, decode and window rows for 8 query heads on one cache head. The R9700 needs prefill, decode, window and store rows for 16. GLM09 has the details. At 16/8 the three-card cache is about 2.45 million tokens, still more than the 1.57 million on two cards.

The R9700 rows must use its own matrix instructions, and the XTX rows the native form. On two cards the first 16/8 prefill took twice as long as int8 because it used the translated form.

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

```text
for cards in (2, 3):
    for clients in (1, 4, 8):
        per step and card: attention, feed-forward, exchange, wait, draft
extra(8) = step3(8) - step2(8)            # what has to go away
attribute extra to the part that grew most from 1 to 8 clients

split: choose ffn_xtx, ffn_r9700 so that
    attn_xtx(64) + ffn_xtx * cost_xtx(64) == attn_r9700(64) + ffn_r9700 * cost_r9700(64)
    ffn values are whole kernel blocks and sum to 19,968
```

## Files

- layouts/radiance/test: the three-card arms
- docs/evidence: the trace and the decision run
- Rows for 16/8: as listed in GLM09
- tools/lab/radiance/gate_e_load.py: the load used by Gate E

## Validation

Smallest disproving test: the trace of step 1, one card session. If the extra time with 8 clients is mostly exchange that cannot overlap with computing, no split or kernel can remove it. Then only GLM14's transfer schedule is left, and its bound decides.

Decision run: two-card and three-card layout, both at 16/8, same release, A B B A, Gate E's load with 1, 2, 4 and 8 clients, prompts of 1K, 8K, 33K and 132K tokens. Quality against a bf16 cache, as in the bring-up. Record the longest pause of running replies.

## Effort & Risk

Steps 1 to 3 need about two card sessions and no code. Step 4 is the largest part and is needed for the owner's 16/8 rule in any case.

Risks:
- Three cards exchange through host memory, and the links differ between the cards. The waiting may be a property of this machine.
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

## Change Log

- 2026-12-23T22:59:13.722499+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:00:47.018309+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
