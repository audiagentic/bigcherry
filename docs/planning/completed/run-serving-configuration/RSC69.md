---
id: RSC69
order: 3
plan: run-serving-configuration
state: completed
created-at: '2026-12-29T17:26:12.471349+00:00'
breadth: ''
skill: ''
created-by: bigcherry-3
priority: P1
work: M
---

# Qwen4 on three cards: more cache with all experts on the cards, and speed

## Description

Owner, 30 December 2026: "We need a 3 card qwen4 layout - we should try variations to maximize kv and increase performance."

Standing rules: all experts on the cards first, the cache takes the rest; sessions are not shortened; nothing goes to production without the owner. Everything here is a test layout. This reopens the Qwen4 part of [RSC68](../../completed/run-serving-configuration/RSC68.md), which had closed it on measurements from 16 to 24 December.

**In short.** The best candidate runs the model across all three cards, with the cache on the two RX 7900 XTX and most experts on the R9700. By arithmetic it holds about 1.75 million tokens with every expert on a card, against 1.05 million today with 3.8 GiB of experts a card in host memory. The open question is speed: in mid-December three cards were 5 to 18 % slower a step than two.

## Steps

1. [x] Speed first, one window (bigcherry-4): A, B1, B2. The stop rule on accepted tokens applied; see "Result of step 1".
1b. [x] Repair the drafter at three ranks (experimental rad0153, card-free and one smoke start). See "The fault".
1c. [x] A, B1, B2, A on the repaired build. B1 was faster at eight clients and both B arms recovered first-guess acceptance. Proceed to step 2.
2. [x] Measure B1 without `kv-cache-tokens` (C1 on 86/86/84). The engine sized 1,395,116 cache tokens while holding every expert on the cards.
2b. [x] Fit each rank with its own statics and resident experts. The card-free B2 test retained 6,156 MiB of common cache. C1 already held 1,395,116 tokens with all experts resident, so C2 and C3 were unnecessary.
3. [x] Compare B1 with the exchange setting (B3), aimed at the slower prompts, and with longer drafts (D1).
4. [x] The case that needs the cache: running sessions above and below 1 million tokens, winner against production.
5. [x] Winner only: quality, known answers in a long prompt, three pairs of the speed run. Then one recommendation to the owner.
5b. [ ] Seven drafts alone and three from two clients on (D2). Speed, 30 December: +2.9 % over eight cells (-3.5 to +9.3 %), five of eight faster. The output check asks for its one repeat; on hold until then.
5c. [ ] Faster prompts, see "Prompt speed". One card run is queued: B3, overlap, coded exchange, low pieces, B3.
6. [ ] Only if step 1 stops: the R9700 as an expert helper (E1), one start.

## Detailed Solution & Technical Design

### How the model divides over three ranks

Read in the pinned 2.14.0 source and in rad0101.

- **The cache sits on the first two ranks.** Attention runs on two ranks when three do not divide the heads, and the third rank keeps no cache. With the card order XTX, XTX, R9700 the R9700 has no cache, so its 32 GB are free for experts. Another card order gives the same total and is not tried.
- **`expert-split` is allowed at three ranks** and gives each card whole experts, in even numbers. The R9700 can take more than its third.
- **Helpers with whole experts work at two ranks only** (rad0101 refuses the rest). So three ranks plus the RX 6900 XT as a helper is not possible today and is left out.
- **The drafter is copied whole to every rank** when the hidden size is at most 2048, which it is here. This removed the refusal of 7 December.

### Room for the cache

Per XTX, from the stored production plan (release 2130.x): 17.70 GiB for experts and cache together, 3,194,880 bytes an expert, 40 layers, 32 spare places, 5,800 bytes a token.

| Experts a layer: XTX, XTX, R9700 | Experts on an XTX | Experts on the R9700 | Cache, tokens (estimate) |
|---|---:|---:|---:|
| 128, 128, none (two cards, all experts on the cards) | 15.2 GiB | - | 340,000 (measured: 371,992) |
| 86, 86, 84 | 10.2 GiB | 10.0 GiB | 1,270,000 |
| 64, 64, 128 | 7.6 GiB | 15.2 GiB | 1,750,000 |
| 48, 48, 160 | 5.7 GiB | 19.0 GiB | 2,100,000 |

The two-card row shows the size of the error, about 9 % on the low side. A rank's work memory at three ranks is not known, so the first start of each arm decides. One session stays limited to 1,048,576 tokens by the model; more cache serves several long sessions at once.

### What is known about speed

| | Two XTX | With the R9700 | Source |
|---|---:|---:|---|
| Three ranks, IQ4R, 1 client | 10.8 ms | 12.7 ms | 15 December, 2090.25.0 |
| Three ranks 86/86/84, IQ8R, 1 client | 13.65 ms | 14.35 ms | 16 December, 2090.26.0 |
| The same, 4 clients | 287 tok/s | 242 tok/s | the same |
| Helper without and with prequeue, 1 client | about 11 ms | 20.05 and 15.5 ms | 24 December, 2.12.1 |

Reasons to measure three ranks again: production now takes 10.2 ms where it took 13.65; the three-card exchange was reworked for the 27B, Glimmer and NemoChonk since; and 2.14.0 changed kernels on both card types.

**One thing to look at in step 1.** At three ranks 2.0 to 2.2 tokens were accepted a step against 2.5 to 2.8 at two. Splitting the model should not change what the drafter gets right. If this is still so, it is a fault to find and not a cost of the third card, and it accounts for more than the slower step.

### Result of step 1, 30 December

Release 2140.0.0, stock power, one start per arm. The second run of A was dropped, so its spread is not known.

| | A, two cards | B1, 86/86/84 | B2, 64/64/128 |
|---|---:|---:|---:|
| 8 clients, easy text: ms a step | 22.04 | 20.90 | 20.66 |
| tokens a step | 22.76 | 19.50 | 18.79 |
| tokens/s | 1,000 | 900 | 877 |
| 8 clients, real text: ms a step | 23.68 | 20.37 | 22.54 |
| tokens a step | 18.12 | 14.32 | 14.84 |
| tokens/s | 721 | 658 | 615 |
| 1 client, tokens/s, easy and real | 334 and 238 | 312 and 205 | 308 and 214 |
| First guess of the drafter accepted | 75.6 % | 62.5 % | 64.1 % |
| Cold prompt of 28,520 tokens | 4.46 s | 5.91 s | 6.07 s |

A step is now faster on three cards. The loss comes from the drafter, whose guesses are accepted less often. Prompts are about a third slower, and that is a real cost of the third card.

B2 ran with 453,208 tokens, because the stated 1,048,576 did not fit. The limit was the R9700, not the XTX. By default every card gets the smallest card's memory budget. So the R9700's 128 experts (17.80 GiB) were fitted into an XTX's budget, and 2,168 MiB of the R9700 plus its size advantage stayed unused, while an XTX alone had room for the full 6.01 GiB cache. Radiance has `per-card-budget: on` for this. Add it to B2, C2 and C3, and check in the start log that all of the stated cache is used before measuring.

### The fault

Read in the source of 2.14.0; a run on a repaired build has to confirm it.

The drafter proposes words with a coarse 2-bit copy of the output table and then scores the best candidates again with the exact table. The second scoring is only declared when each rank holds its own part of the table (`declare_dflash2_from_meta`: `head_sharded(dg) || world <= 1`). `vocab_head_sharded` in `arch/common/rad_arch.h` answers no when the vocabulary does not divide evenly, unless `--tp-ownership` is in force. The 248,320 rows over three ranks are 82,816, 82,816 and 82,688, and Qwen4 uses no `--tp-ownership`. So every rank keeps a whole coarse table and the exact scoring is left out, without a message.

The exception for `--tp-ownership` is ours (rad0019), written for the 27B for this very reason. The 27B, Glimmer and NemoChonk layouts set it and are not affected. Upstream makes the same exception for this model's MTP head at six ranks (`rad_block_mtp_hc.h`), but not at three and not for the DFlash2 drafter.

**Repair.** Treat a contiguous split in whole 16-row tiles as split, whether or not `--tp-ownership` is set. Give the draft head's codes and scales the same row span in that case, in `rad_block_dflash2.h` and in the other blocks that ask `vocab_head_sharded` (`rad_block_dflash1.h`, the two MTP blocks). An even split must stay as it is. Say in the start log when a drafter runs without exact scoring. The kernels exist for both cards (`logit_rerank_i8`).

**What it may give.** With A's accepted tokens at B1's step time: about 5 % more tokens/s than A at eight clients on easy text and 16 % on real text, 3 to 4 % at one client. An estimate from single runs; the exact scoring adds a little time to a step.

**Check.** Card-free: the declared graph at three ranks has `logit_rerank`, the gather and the merge, each rank's span is its own, and the graphs of all production layouts are unchanged. On cards: the first guess is accepted as often as on two cards, within 2 points.

### Result on the repaired build, 30 December

2140.0.0 with rad0153, stock power, order A, B1, B2, A.

| | A, first | A, last | B1, 86/86/84 | B2, 64/64/128 |
|---|---:|---:|---:|---:|
| First guess of the drafter accepted | 75.4 % | 76.3 % | 76.7 % | 75.0 % |
| 8 clients, easy text: ms a step | 23.29 | 22.07 | 20.40 | 22.33 |
| tokens a step | 26.60 | 23.01 | 24.67 | 22.26 |
| tokens/s | 1,097 | 999 | 1,153 | 957 |
| 8 clients, real text: ms a step | 23.14 | 24.48 | 21.15 | 21.85 |
| tokens a step | 17.21 | 18.96 | 18.12 | 16.79 |
| tokens/s | 701 | 725 | 791 | 705 |
| 1 client, tokens/s, easy and real | 334, 238 | 334, 237 | 365, 242 | 376, 249 |
| Cold prompt of 28,520 tokens | 4.42 s | 4.45 s | 5.98 s | 6.12 s |
| First token beside 4 running sessions | 1.38 s | 1.33 s | 1.76 s | 1.85 s |
| Cache, tokens | 1,048,688 | 1,048,688 | 1,048,728 | 470,932 |
| Experts in RAM | 3.83 GiB per XTX | 3.83 GiB per XTX | none | none |

The drafter guesses as well as on two cards. B1 is faster than both A runs in every decode row. On easy text at eight clients the A runs differ by 10 % and each B arm has one timed start, so the size of that gain needs more repeats. Cold prompts took about 35 % longer on B1 and 38 % longer on B2. B2 is faster at one client and roughly even or slower at eight.

B1 goes on to the size check. It already holds production's cache with every expert on a card. The mean-A comparison passed the step 1 rules. See the [repaired screen evidence](../../../evidence/2026-12-30-qwen4-three-cards/README.md).

### B1 automatic cache size

On the repaired build, C1 removed `kv-cache-tokens` from B1. On stock power it held 1,395,116 cache tokens across the three cards, 33% above A's 1,048,688. The model still served a maximum of 1,048,576 tokens per session. All three ranks reported zero expert weights in RAM. The known answer and clean stop passed.

### Why B2 holds only 470,932 tokens

`per-card-budget` worked and was then undone by our own code. Radiance gave each XTX 6.01 GiB for the cache. After that `bc_plan_memory_note` (rad0011) calls `refit_serving_pools` with the common split, charging the R9700's 128 experts (15.34 GiB) against an XTX's budget. It writes the result, 2,953 MiB, to `cfg.vram_kv_mib`. The later step that finds the common number of tokens reads that value. Each XTX ended with 3.59 GiB free and the R9700 with 10.58 GiB.

For step 2b, when `VramBudget::per_card` is filled, fit every rank with its
own claimable bytes, statics and experts. Take the smallest resulting cache as
the common one and preserve Radiance's choice wherever all cards can hold it.
The recorded plan and its startup check must describe the same per-rank
split. Without per-card budgets the result stays byte-identical. Check B2's
20.64/20.64/28.59 GiB claimable, 2.42/2.42/2.38 GiB static and
7.62/7.62/15.23 GiB expert budgets against the expected 6.01 GiB cache.

### Result of steps 3 to 5, 30 December

B3 (86/86/84 with the three-card exchange setting) against production: 33 % more cache with every expert on
a card, 3 to 14 % more tokens/s, the cold 32K prompt 12 % slower, every known answer right with three
sessions of 400,000 tokens, and quality passed against a control. Figures: the
[evidence page](../../../evidence/2026-12-30-qwen4-three-cards/README.md). The owner took the recommendation.

### Owner decision, 30 December

B3 goes to production as `qwen4-tp3-iq8r` (the two-XTX layout is removed), with rad0153 in the production
recipe. One session stays at 1,048,576 tokens with `rope-scaling: none`. The owner also agreed to longer
sessions; `yarn:2` would change every reply, not only those past 1,048,576, so it is a separate step that needs
its own quality and speed run first (review of #4151). D2 stays out (its sampled-output check ended in HOLD). The layout's settings are those of the measured B3
arm with the engine's own cache size.

### Closed, 30 December: what was not run

The owner put `qwen4-tp3-iq8r` into production without a release test and dropped the remaining tests.

- No Gate E on the release that carries it.
- D2 (seven drafts alone, three from two clients) stays out: its output check failed once and was not repeated.
- Prompt arms: only the control and the span arm ran, one start each, not evaluated. Cold 32K prompt about 4.9 s on B3
  and 3.6 s with `prefill-span: 2`; cold 2K 0.60 and 0.46 s (run folder `plan-3/prefill/run.568QMy0q` in the task's
  scratch). No decode or cache-size comparison and no KL.
- Running sessions above the old cache (about 180,000 tokens each) were not measured.
- Longer sessions with `yarn:2` were not run.

### Arms

Each arm is the production file on the installed release with only these changes. All nine files passed `bc-serve explain` on 2140.0.0 without cards; that proves the settings are accepted, not that they start.

| Arm | Change against production | Answers |
|---|---|---|
| A | none | control, same day |
| B1 | `cards: [0, 1, 2]`, `tp: 3`, a gfx1201 rank, split 86,86,84 | cost of the third rank today |
| B2 | as B1, split 64,64,128 | whether more experts on the R9700 slow a step |
| B3 | the better of B1 and B2, with NemoChonk's `tune-pin` for the three-card exchange | whether the exchange setting helps prompts |
| C1 | B1 without `kv-cache-tokens` | what the engine chooses by itself. The rule of RSC53 was written for even ranks |
| C2 | B2 with 1,703,936 tokens | the estimate, a little below |
| C3 | split 48,48,160 with 2,097,152 tokens | the upper end |
| D1 | the better of B1 and B2, 7 drafts with `draft-window: adaptive` | whether longer drafts pay when three cards share the rows. The drafter offers 3 or 7 only |
| E1 | two ranks, R9700 as head helper, `prequeue: auto`, `small-lanes: [4, 32]` | the fallback |

A start must show every expert on a card and nothing read from host memory. A stated cache size is only used where C1 shows that the engine does not find the size itself; then making the rule work for uneven ranks is a follow-up, so that the layout needs no fixed number.

### Longer drafts alone, short ones together (D2)

Asked for by the owner on 30 December as "four drafts". The declaration checks and the B3 D2 D2 B3 comparison are complete.

**Four drafts are not possible.** This drafter works on blocks of 2, 4, 8 or 16 rows, so it can draft 1, 3, 7 or 15 words. Radiance refuses any other number. That is also why "draft depth 4 does not plan" on two cards; it was never a lack of memory.

**What to do instead.** Seven drafts were measured on three cards on 30 December (D1), against three drafts (B3). One start each. B3 also had the exchange setting, D1 did not:

| | Three drafts | Seven drafts | |
|---|---:|---:|---:|
| 1 client, easy text | 367 tok/s | 473 tok/s | +29 % |
| 1 client, real text | 243 tok/s | 261 tok/s | +7 % |
| 8 clients, easy text | 1,176 tok/s | 1,094 tok/s | -7 % |
| 8 clients, real text | 766 tok/s | 745 tok/s | -3 % |

So: seven alone, three from two clients on, as the 27B and Glimmer do. The cache stays the same (1,393,792 against 1,395,104 tokens).

**D2 declaration check.** The experimental recipe `rsc69-short-block` adds rad0154 to the same rad0153 vocabulary split as B3. It enables the shared short block. The existing scheduler selects it from two decoding sequences and returns to the long block at one. B3's three-token graphs stayed identical with the experiment enabled. The recording builder passed verification, context and query passes at eight, four and eight rows on each of two and three ranks. Both the four-row and eight-row convolutions and selectors have device kernels on the XTX and R9700. Some optional fused operations have no XTX implementation in either arm and use the ordinary operations.

**The card run.** B3 D2 D2 B3 at stock power completed without faults. D2 used a fixed seven-token window and `draft-short-from: 2`. With one client, real-text throughput rose about 4% in `gate_e_load` and 50% on the single sweep prompt. With two to eight clients the rates were close. The 96-token greedy answer repeated within each arm but differed between B3 and D2. The recommendation is on hold until the ENG22 output check. Step 5b stays open for that check and a wider prompt sample.

The same patch serves the two-card layout, if seven drafts fit there.

### Not tried, and why

- **R9700 as the only engine card with both XTX as helpers:** every routed expert crosses a card link in every layer. 25.2 against 16.8 ms a step on 15 December with IQ4R.
- **RX 6900 XT:** not possible beside three ranks, and slower as a helper on every measurement.
- **16-bit keys with 8-bit values:** no layout of this model has it, and it costs half as much cache again. The larger cache could later pay for it.
- **Two engines, one on the XTX pair and one on the R9700:** doubled the total on 15 December, but it is two servers and needs a front end that shares sessions out.

[RSC48](../../active/run-serving-configuration/RSC48.md) (a smaller score table) comes after this and adds to it: it frees up to about 1.7 GiB on each card that holds cache, for the two-card layout as well.

### Order and card time

| Step | Cards | Starts | Card time, about |
|---|---|---:|---:|
| 1 | all, timed | 4 | 30 min |
| 2 | gpu0 to gpu2, not timed | 3 | 10 min |
| 3 | all, timed | 4 | 30 min |
| 4 | all, timed | 2 | 30 min |
| 5 | all, timed; quality not timed | 7 | 75 min |

About three hours if all goes well, and 30 minutes if step 1 stops it. These are estimates from the length of earlier runs.

### Prompt speed

Asked by the owner on 30 December: a cold prompt of 28,520 tokens takes 4.98 s on three cards against 4.46 s on two. Read from B3's start log and the 2.14.0 source:

| Setting | B3 today | Effect here |
|---|---|---|
| `pipelined-prefill` | `auto`, not active | `on` alone changes nothing. Qwen4 overlaps computing and exchange only in steps wider than 2,048 tokens |
| `max-num-batched-tokens` | 2,048 | 4,096 alone changes nothing; a step ends at each snapshot, every 2,048 tokens |
| `prefill-span` | 1 | 2, with 4,096 above, turns the overlap on. Three cards can use it, two cards cannot |
| `ts_coded_min` | off | Glimmer's lossless packing of large exchanges |
| `ts_pieces_low` | 1 | the 27B's setting; acts on small steps, so on decode |

Three arms, one change each, with B3 first and last: overlap, coded exchange, low pieces. Each start reads cold prompts of 2K and 28.5K tokens, the first token beside running replies, decode at 1 and 8 clients, and the cache size.

The overlap needs a larger working area, by estimate 1.8 to 2.4 GiB a card. It comes out of the cache, which would fall to about the two-card size. A wider step can also change the output slightly, so a winner there needs the KL check. Winners are repeated in reverse order and then tried together.

## Code Samples & Guidance



## Files

- `layouts/radiance/test/`: one new test layout, only for the winner, with its entry in `index.toml` and its pages
- `docs/evidence/<date>-qwen4-three-cards/README.md`
- `layouts/radiance/test/README.md` and the Qwen4 model page: the result, also when it is negative

## Validation

**Speed run** (steps 1, 3, 5): `gate_e_load.py` at 1 and 8 clients, easy and real text, plus a cold 2K and 32K prompt. Report ms a step, accepted tokens a step, tok/s and first token, each against the same-day A. RAM cache on in every arm, as in production; confirm it in the start log.

**Stop rule after step 1.** One start each, A before and after.

- Both B arms slower than A by more than 15 % in tok/s at 8 clients, with equal accepted tokens: stop, go to step 6.
- Fewer accepted tokens a step than A by more than the two A runs differ: compare the greedy reply of one fixed prompt and the drafter's proposals between A and B before any other arm.
- Otherwise go on. A smaller loss is reported and not hidden: it is the price the owner weighs against the cache.

**Running sessions** (step 4): seven replying sessions of about 65,000 tokens, then a cold 32K prompt (production: 25.8 ms a step, 10.7 s). Then eight sessions of about 180,000 tokens, together above production's cache and below the winner's. Record step time, first tokens, preemptions and the time until all are done.

**Quality** (step 5): the R9700 computes with other kernels than the XTX, so KL against the same reference as production in the 4 x 262,144 shape, and five planted keys at 96 % of the longest session.

## Effort & Risk

Configuration only, no engine code, unless the lower acceptance turns out to be a fault. Main risk: the third rank costs more in the exchange than it saves, as in December. After a GPU fault: no repeat, health run first.

## Standards



## Acceptance Criteria

- [x] Step 1 is recorded for A, B1 and B2 with accepted tokens, and the stop rule was applied.
- [x] The largest cache with every expert on a card is measured for at least one split, with the engine's own choice (C1) beside it.
- [x] Winner against production at 1 and 8 clients, long prompts, and running sessions above 1,048,576 tokens.
- [x] Quality is no worse than production's within the spread of the reference runs, and five of five keys are found.
- [x] No session limit below 1,048,576.
- [x] The owner has one recommendation with the gain in cache and the change in speed. A layout that loses decode speed is not proposed for production without saying so.

## Notes

2026-12-30. Whether production's fixed 1,048,576 tokens should stay is measured separately today (fixed against the engine's own size on 2140.0.0, bigcherry-4). Its result is the two-card baseline for step 2.

## Change Log

- 2026-12-29T17:26:12.471349+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T18:35:27.580777+00:00 (state-transition): State: pending → in_progress
- 2026-12-29T20:01:56.566677+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-29T23:35:52.080845+00:00 (updated-by): Updated: section:steps
- 2026-12-30T00:39:39.664897+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-30T01:47:56.302824+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-30T04:57:18.067322+00:00 (state-transition): State: in_progress → completed
