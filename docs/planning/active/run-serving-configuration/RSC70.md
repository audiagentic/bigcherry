---
id: RSC70
order: 17
plan: run-serving-configuration
state: pending
created-at: '2026-12-29T18:17:47.150924+00:00'
breadth: ''
skill: ''
created-by: bigcherry-3
work: S
priority: P1
---

# Flash-Next: a cache of 1,048,576 tokens, and a full-length session with the 16/8 cache

## Description

**First, by the owner's wish of 30 December 2026: an INT8 cache of 1,048,576 tokens, and what it costs in speed.** As few experts as possible leave the R9700; they go to the RX 6900 XT first and to host memory last. That is room for two full sessions; one session stays limited to 524,288 tokens.

By arithmetic it fits without host memory for experts: the image encoder moves to host memory and about 1,850 of the R9700's 5,690 experts to the RX 6900 XT.

**Second: the 16/8 cache at one full session.**

Production (`flashnext-4gpu`) uses the INT8 cache and holds 656,400 tokens. The 16/8 cache (BF16 keys, INT8 values) holds 440,816, less than one full session of 524,288. The RX 6900 XT has about 11.6 GiB free. Can that room give 16/8 a full session, and at what speed?

**In short.** Yes by arithmetic: 16/8 lacks about 1.65 GiB on the R9700. Half of it needs no experts moved: the image encoder (857 MiB) still sits on the R9700 here, while the Glimmer and NemoChonk layouts keep it in host memory. The rest is about 350 rarely used experts moved from the R9700 to the RX 6900 XT.

Why 16/8: in an earlier test over 11 documents it was closer to the BF16 reference than the FP8 cache in every document ([record](../../../evidence/2026-11-16-vtp44-generic-kv-layouts/FLASHNEXT-REPLAY-11DOCS.md)). It has not been compared with today's INT8 cache.

Test layouts only. Production is the owner's decision.

## Steps

0. [x] Done on 30 December, see "Cost of 1,048,576 tokens". **First (owner): arm E**, ahead of the other arms and of RSC69's next card work. One start for the size. If it holds 1,048,576 tokens with no expert in host memory: speed as A, E, E, A. Reported; the owner keeps the automatic size in production and 1,048,576 as a test layout.
0b. [ ] **Then arm F**: production without the RX 6900 XT. One start for the size, then speed as A, F, F, A.
1. [ ] Size, starts only: arm B, then D. Stop if B does not reach 524,288 tokens with every expert on a card.
2. [ ] Speed: A, B, B, A.
3. [ ] Only if B is slower: arm D tells whether the moved parts or the cache type cost the time.
4. [ ] Only if B is not slower: 16/8 against INT8 with the expert choices replayed, as in the earlier record.
5. [ ] One recommendation to the owner.
6. [ ] **Above 1,048,576 tokens** (owner, 30 December; plan only, nothing queued): the largest cache and its speed, see "How far the cache can go". After the repair for the 32 spare places (follow-up of RSC72).
   - G1, start only: 1,300,000 tokens, the encoder on the R9700.
   - G2, start only: 1,360,000 tokens, the encoder in host memory.
   - Speed of G1 as A, G1, G1, A. G2 only if the owner wants the last 60,000 tokens at the price of slower images.
7. [ ] **Attention over three cards** (owner, 30 December; plan only, nothing queued): see "Attention over three cards". Starts with a card-free check, which the arithmetic says it will not pass.

## Detailed Solution & Technical Design

### The room on the R9700

From the starts of 30 December on 2140.0.0 without `kv-cache-tokens` (one start each, no timing):

| | INT8 | 16/8 |
|---|---:|---:|
| Cache memory | 10.44 GiB | 10.44 GiB |
| of which fixed, for 8 sessions | 1.73 GiB | 1.73 GiB |
| per token | 13.9 KiB | 20.7 KiB |
| Tokens | 656,400 | 440,816 |
| Needed for 524,288 tokens | 8.69 GiB | 12.09 GiB |

Experts now: 9,722 on each RX 7900 XTX (22.95 GiB, full), 5,690 on the R9700, 1,582 on the RX 6900 XT (3.73 GiB). One expert is 2.42 MiB.

### The arms

| Arm | Cache | Image encoder | RX 6900 XT `budget-mib` | Expected tokens |
|---|---|---|---:|---:|
| A | INT8 | R9700 | not set (3.74 GiB) | 656,400 |
| **E, first** | INT8 | host memory | 8,340 | about 1,051,000 |
| F | INT8 | R9700 | card not used | about 650,000 |
| B | 16/8 | host memory | 4,700 | 525,000 |
| D | INT8 | host memory | 4,700 | about 780,000 |

**E** needs 16,018 MiB of cache and has 10,689. The encoder gives 857 of the missing 5,329 MiB, so 4,472 MiB or about 1,850 experts remain. The RX 6900 XT then holds between 1,800 and 3,450 experts, depending on whether the planner sets the engine's experts aside first (RSC72, "Room that stays empty today"); it held 4,941 in December.

**Second start, 30 December, with 1,048,576 stated: the size is met, the experts are not.** 1,048,588 tokens, but 4.15 GiB of experts in RAM while the RX 6900 XT had 3.25 GiB of its budget unused. The cause is a planner fault, described in [RSC72](RSC72.md). At the lead's order the speed runs A, E, E, A take place in this state, labelled as such. They show an upper limit of the cost. **Arms B, D and F wait for RSC72 step 0; E is then repeated.**

**Speed A, E, E, A, 30 December.** One start each. A is production (656,400 tokens, no expert in RAM). E has 1,048,588 tokens and 4.15 GiB of experts in RAM. Its image encoder is also in RAM.

| ms a step (tokens a step) | A, first | A, last | E, first | E, second |
|---|---:|---:|---:|---:|
| 1 client, easy | 18.78 (2.88) | 18.77 (2.88) | 20.88 (4.27) | 20.87 (4.27) |
| 4 clients, easy | 31.63 (10.67) | 31.64 (10.67) | 28.76 (10.24) | 28.71 (10.24) |
| 8 clients, easy | 49.06 (19.88) | 49.06 (19.88) | 42.28 (21.56) | 42.27 (21.56) |
| 1 client, real | 19.03 (2.75) | 19.03 (2.78) | 18.45 (2.51) | 18.42 (2.51) |
| 4 clients, real | 30.49 (9.66) | 31.96 (10.56) | 27.06 (9.57) | 27.04 (9.57) |
| 8 clients, real | 47.36 (19.14) | 47.24 (19.88) | 42.90 (19.69) | 43.47 (18.96) |
| Cold prompt, 24,338 tokens | 6.65 s | 6.64 s | 6.40 s | 6.39 s |
| First token with an image | 0.52 s | 0.51 s | 1.17 s | 1.17 s |

Steps at 4 and 8 clients are 9 to 14 % shorter in E although experts lie in RAM. The replies differ between A and E, so tokens/s are not comparable by themselves, above all at one client. An image costs 0.65 s more with the encoder in RAM.

The busiest experts are a possible explanation. In A the plan that reserves them for the R9700 is given up ("helper_would_be_empty"), and the R9700 gets what the helpers leave. By the heat file it holds 207 of the 2,500 busiest experts in A and all 2,500 in E. So in A nearly every busy expert crosses a card link. E also differs in cache size and encoder placement. The RSC72 test holds them constant.

First start, 30 December, without `kv-cache-tokens`: 703,576 tokens, all 5,779 experts still on the R9700, and only 3.73 GiB of the RX 6900 XT's 8.14 GiB used. Without a stated size the cache gets only what the experts leave, so a larger helper budget changes nothing. E therefore states `kv-cache-tokens: 1048576`. The start must show: more than 1,000,000 tokens, no lowered setting, no expert in host memory, and the four cards' counts add up to 25,078.

**F** asks whether the slowest card is needed. After the repair of RSC72 step 0, the R9700 (5,690) and the XTX pair (2 x 9,722) have room for 25,134 experts, and the model has 25,078. In December a layout without this card was slower (8.0 against 7.1 s for a prompt of 27,000 tokens), but then the missing experts were in host memory. With a tenth or a quarter of its old share the time hardly differed, so expect little for prompts. A result as good as A would free the card and its power. It cannot be combined with E.

16/8 at 1,048,576 tokens is not an arm. It lacks 12,295 MiB, more than the encoder and the RX 6900 XT can take, so about 1,400 experts would be read from host memory.

**B** needs 1,689 MiB. The encoder gives 857, so 832 MiB or 344 experts remain. 4,700 MiB leaves a small margin.

The RX 6900 XT takes the experts used least, so B gives it the next least used ones. If the R9700 keeps them all the same, the explicit budget does not do what this plan assumes: stop and report.

### Cost of 1,048,576 tokens

30 December, release 2140.0.0 with the repaired planner (RSC72), order A E E A, means of two starts. A is production, 941,800 tokens. E is 1,048,588 tokens with the image encoder on the R9700; 77 MiB of experts were still in host memory.

| | A | E | |
|---|---:|---:|---:|
| Prompt of 24,338 tokens | 6.41 s | 6.51 s | +1.5 % |
| 1 client, easy / real, ms a step | 18.66 / 18.04 | 19.04 / 18.19 | +2 / +1 % |
| 4 clients | 29.61 / 29.96 | 29.26 / 29.30 | -1 / -2 % |
| 8 clients | 46.56 / 40.38 | 50.54 / 41.47 | +9 / +3 % |
| 8 clients, tokens/s | 435 / 439 | 429 / 421 | -1 / -4 % |
| First token with an image | 0.526 s | 0.549 s | +4 % |

**So 107,000 more tokens cost about 1 to 2 % for one client and 1 to 4 % of the tokens at eight.** The two E starts differ by 7 % in the step at eight clients on easy text, so that value is uncertain. The follow-up of RSC72 brings the last experts back onto the card; after it one start shows whether the cost gets smaller.

**Decision of the owner, 30 December:** production `flashnext-4gpu` keeps the automatic size (no `kv-cache-tokens`; the experts load first and the cache takes the rest). 1,048,576 tokens stays available as the test layout `flashnext-4gpu-1m-cache`: arm E's settings, image encoder on the card, release 2140.2.0 or newer. Arm E stated 8,340 MiB for the RX 6900 XT; the layout states none, because the limit on that card is recorded for `flashnext-4gpu` only. On the repaired planner it started with every expert on a card and 1,048,588 tokens.

### How far the cache can go

The owner asked for about 2 million tokens. **That does not fit on the cards. About 1.3 million does, with every expert on a card.**

From the start of 30 December with 1,048,576 tokens stated, on the R9700:

| | GiB |
|---|---:|
| For experts and cache together, encoder on the card | 23.96 |
| The same, encoder in host memory | 24.79 |
| Cache: fixed part for 8 sessions | 1.73 |
| Cache: 2,097,152 tokens at 13.9 KiB | 27.83 |

So two million tokens need 29.6 GiB, 4.8 GiB more than the card has left **with no expert on it at all**.

What must stay on the R9700: the 2,038 experts of the four layers that the engine keeps (RSC72), and 34 places for moving experts. Together 4.89 GiB. The rest is for the cache:

| Encoder | Cache | Full sessions of 524,288 |
|---|---:|---:|
| on the R9700 | about 1,305,000 tokens | 2.5 |
| in host memory | about 1,365,000 tokens | 2.6 |

The other 3,596 experts then go to the RX 6900 XT: 8.5 GiB, of 15.3 GiB free. The two RX 7900 XTX stay full. `budget-mib: 8900` for the RX 6900 XT leaves a little room.

**More than that** would need the four layers' ordinary experts on helpers as well, which is engine work. By the same arithmetic it ends at about 1.7 million, with nearly every expert behind a card link. Not proposed.

**Two million tokens kept, not all on the cards.** Production also keeps up to 10.5 GiB of conversations in RAM, about 790,000 tokens at the same size a token. With 1.3 million on the cards that is about 2.1 million together, less what is held twice. A conversation that comes back from RAM costs a short wait instead of a new prompt.

**What to expect.** The December table had this share on the RX 6900 XT: 8.74 GiB made a 27,000-token prompt about 19 % slower than 2.92 GiB, and eight clients 9 % slower. The ranking and the release have changed since, so measure.

**Measure.** The size start must show the stated tokens, no lowered setting, no expert in host memory and 25,078 experts over the four cards. If it has experts in host memory, lower the tokens by what the log names and start once more; no search beyond that. Speed: the same runs as for E, plus two full sessions and a third of 250,000 tokens at once, then a return to the first, answered from the cards. With today's 941,800 tokens (RSC72) and E, this gives three points: what each step in size costs.

### Attention over three cards

The owner asked for a test: the two RX 7900 XTX and the R9700 share the model's layers, and the experts lie on all four cards. **By the arithmetic it holds fewer tokens than today's layout, about 0.93 million at most, and not more than 1.3 million.** The first step checks this without cards and stops the test if it is right.

**Does the model allow it?** Yes. The source of 2.14.0 has rules for it (`docs/TP3.md` there):

- The model has two cache heads, so attention runs on two cards. The third computes none and keeps only a small index of the cache (0.8 KiB a token instead of 7.4).
- The 16 delta-net heads divide 6, 5, 5. The third card takes the 6.
- An expert has five blocks. Radiance's own split gives the three cards 3, 4 and 3 of every ten blocks. Every card then needs a part of every expert that is not on a helper.
- Whole experts in uneven numbers (`expert-split`) work at three cards, but **not together with a helper**: our patch rad0101 refuses that at any number of engine cards but two. So the RX 6900 XT cannot help until that is written and tested.

**Memory.** Room for experts and cache, from the two-card start of 24 December (2.12.1) and the R9700's own start. The fixed weights at three cards are taken from two cards; the check replaces that.

| | Each RX 7900 XTX | R9700 |
|---|---:|---:|
| Room for experts and cache | 17.4 GiB | 25.2 GiB |
| Running state of 8 sessions | 0.54 GiB | 0.65 GiB |
| Cache, per million tokens | 7.0 GiB | 0.8 GiB |

All experts take 59.2 GiB. The rest, over all cards, is left for the cache, 15.5 KiB a token:

| Experts on the RX 6900 XT | Largest cache with no expert in RAM |
|---|---:|
| 15.0 GiB (full) | about 930,000 tokens |
| 8.5 GiB (as G1) | about 490,000 |
| 5.8 GiB | about 310,000 |

That is with whole experts, which needs the code above. With Radiance's own split it is about 515,000 at best, with the R9700 as the second card and the RX 6900 XT full.

**Why it is less, although the RX 7900 XTX share the cache.** Today they hold nothing but experts, about 23 GiB each. As engine cards each also needs its own fixed weights (4.2 GiB) and work memory (1.7 GiB). That costs more than the R9700 gains.

**Speed to expect.** From the two-card test ([evidence](../../../evidence/2026-12-25-flashnext-two-xtx/README.md)), against today's layout: one client 2 to 10 % slower, eight clients 1 to 14 % faster, long prompts 22 to 28 % slower. Both layouts have been improved since. A third card adds one more exchange through host memory per layer; on Qwen4 it made prompts about a third slower. Upstream measured three R9700 with a direct link against two: 8 % faster at one client, 6 % slower at eight. This host has no direct link.

**Steps.**

- T0, card-free: declare the model at three cards with the arch test, for both card orders and both ways to split experts. Read the fixed weights, the work memory and the cache per token for each card, and put them into the table. **Go on only if the cache passes 1,305,000 tokens with no expert in RAM, or 941,800 with at most 8.5 GiB of experts on the RX 6900 XT.** The first needs 19.3 GiB for the cache; the table has 13.7.
- T1, code, only after T0: whole experts at three cards together with a helper. Tests: every expert has exactly one owner, and the sum over three cards and the helper equals one card's result.
- T2, one start for size: the stated tokens, no lowered setting, no expert in RAM, 25,078 experts over the four cards.
- T3, speed against today's layout after the planner repair (RSC72), same release, same tokens: 1, 4 and 8 clients on easy and real text, prompts of 27,000 and 128,000 tokens. One start each; in reverse order again only on a signal.

**Pass.** More cache than today's layout can reach at the same speed, or the same cache and faster at some number of clients with no loss elsewhere. Then answers in long prompts are checked, and one recommendation goes to the owner.

**Recommendation.** Do T0 only. For a larger cache G1 is the better way: no new code and about 1.3 million tokens.

### What it may cost

- **Prompts.** This card is the slowest helper. In [December](../../../evidence/2026-12-16-flashnext-tail-share/README.md), doubling its share from 2.92 to 5.83 GiB made a 27,000-token prompt 8 % slower and eight clients 6 % slower. B goes from 3.73 to about 4.6 GiB, so expect 2 to 3 %. E goes to about 8.1 GiB: by the same table about 15 % slower prompts, 7 % less at eight clients and little change at one. The ranking and the release have changed since.
- **Decode.** 16/8 reads about half as much again per token on long sessions. No current figure on this layout.
- **Images.** The first token of a request with an image is slower, as the encoder is read over the link.

## Code Samples & Guidance

Changes of arm B against a private copy of the production file:

```yaml
models:
  flashnext:
    kv-cache-dtype: bf16_i8
    vision-tower-placement: ram
x-bigcherry:
  helpers:
    - {arch: "gfx1100", count: "all", placement: "head"}
    - {arch: "gfx1030", count: 1, placement: "tail", budget-mib: 4700}
```

Take the copy from the current production file and compare the two before the start. Run `explain` first.

## Files

Private copies in the task folder. A test layout under `layouts/radiance/test/` only for a winner. Result under `docs/evidence/`.

## Validation

Size: tokens, experts per card, free memory per card and host memory, from the start log and `status`. Memory of the RX 6900 XT stays inside the card at 2,048-token chunks.

Speed, one build, stock power, A B B A: a cold prompt of 27,000 tokens, decode with 1, 4 and 8 clients, decode at about 400,000 tokens in one session, one request with an image. Report milliseconds per step beside tokens per second, as the drafts differ between runs.

One known answer from the start of a prompt of about 500,000 tokens in B. In E two such sessions one after the other, then a return to the first: it must be answered from the cards, with no tokens restored from RAM.

## Effort & Risk

Small: configuration only (F is about 40 minutes of cards), one start for the size and four for the speed of E, about an hour and a half of cards; B and D as much again. Risks: the RX 6900 XT slows prompts more than expected on text that uses rare experts; the plan is measured anew for each arm.

## Standards



## Acceptance Criteria

- It is known whether 16/8 holds 524,288 tokens with every expert on a card.
- Speed of B against A is recorded for prompts, 1, 4 and 8 clients and a long session.
- The owner knows whether 1,048,576 tokens fit and what they cost at prompts, 1, 4 and 8 clients.
- The owner has one recommendation. A loss that repeats is named with its size.

## Notes

30 December 2026: asked for by the lead after the sizing starts of RUM82. Runs after RSC69 step 1, in the same kind of window.

**Results of 30 December so far.** E with the repaired planner of RSC72 and the encoder on the R9700: 1,048,588 tokens, 3,488 of 3,520 experts on the R9700, 77 MiB in host memory. The missing 32 are places for moving experts that the planner does not count yet. F: 660,300 tokens without the RX 6900 XT, all 5,668 experts on the R9700, none in host memory; no speed measured. Production with the repaired planner: 941,800 tokens.

## Change Log

- 2026-12-29T18:17:47.150924+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T19:38:01.358470+00:00 (updated-by): Updated: section:detailed_solution
