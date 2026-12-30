---
id: ENG26
order: 7
plan: tuning-radiance-engine
state: completed
created-at: '2026-12-29T21:11:37.221143+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P2
---

# Block length chosen by measured speed, not by a fixed number of clients

## Description

Asked for by the owner on 30 December 2026 as a follow-up of [ENG22](../../completed/tuning-radiance-engine/ENG22.md). Plan only; no card work is queued.

The 27B and Glimmer draft seven tokens with one client and three from two clients on (`draft-short-from: 2`). The switch is a fixed number. It ignores the text: on text that is easy to predict, seven drafts can be the better choice with many clients too.

**Closed, 30 December 2026: not built.** The replay found no gain on any stored text at one, four or eight clients. The one reading left, two and three clients on copied text, was **not run**: the owner dropped tests that are not worth their time. The shipped rule stays: seven drafts alone, three from two clients on. Open it again if copied text with two or three clients turns out slow in real use.

**In short.** The engine should pick the length that gives the most tokens a millisecond, from what it measures while it runs. A third length is not worth building: only one, three and seven drafts are possible, and one loses by calculation.

## Steps

1. [x] **Replay, card-free**, 30 December, Glimmer: no gain on any stored text, see "What the stored rounds say". From stored runs of the 27B and Glimmer (acceptance at each position, step time by number of rows), work out what the rule below would have chosen and gained. Include predictable text: code, edits, tables. Stop here if the gain is inside the repeat spread for every kind of text.
2. [-] Not run, dropped by the owner on 30 December. Missing: two and three clients, and text that copies (code edits). Queued 30 December: two Glimmer starts, short drafts from two clients (shipped) against from four, with four clients as the control. **Steps 3 to 5 only if a cell shows a gain.** If only two clients gain, change `draft-short-from` to 3 and close this item.
3. [-] Not needed, step 1 showed no gain. The rule as an engine patch, off by default, with counters for the length chosen and the reason. Scheduler tests, no cards.
4. [-] Not needed, step 1 showed no gain. One start of Glimmer, then of the 27B: 1, 2, 4 and 8 clients, ordinary and predictable text, against the shipped setting. Repeat in reverse order only on a signal.
5. [-] Not needed, step 1 showed no gain. Output check as in ENG22 for a layout that gains, then one recommendation to the owner.

## Detailed Solution & Technical Design

### Which lengths exist

Read in the source of 2.14.0. The drafter's convolution finds a token's place in the block with a bit mask, so the block must have 2, 4, 8 or 16 rows. That is 1, 3, 7 or 15 drafts. Any other count is refused at the start (`rad_block_dflash2.h`). The drafter of these models was trained on 8 rows. A second block of 4 rows is declared for `draft-short-from`.

Five drafts would need changed kernels for both card types and a block the drafter was not trained on. By calculation it would not beat the better of three and seven at four or eight clients.

### What the stored figures say

Glimmer, ENG22, 29 December, eight clients, pattern text: 53.8 ms a step with seven drafts, 35.4 ms with three.

| Drafts | Rows | ms a step | Tokens a step | Tokens a ms |
|---:|---:|---:|---:|---:|
| 7 | 64 | 53.8 | 30.6 | 0.57 |
| 3 | 32 | 35.4 | 23.3 | 0.66 |
| 1 | 16 | about 26 (estimate) | about 14 (estimate) | about 0.55 |

The estimates draw a straight line through the two measured times and take about 79 % acceptance at every position. So a one-draft block loses about 17 % here. It would only pay with many more clients than eight.

**Where the gain is.** Seven drafts are better at eight clients as soon as about 85 % of the drafts are accepted at every position. At 95 % they would give about 19 % more. The fixed switch gives this away on code edits and repeated structures. This is an upper limit from a simple model; step 1 replaces it.

### What the stored rounds say

Glimmer, ENG22's four runs of 29 December: six texts and seeds at four clients and at eight, each twice for each length.

| Clients | Tokens a ms, three drafts against seven | Tokens a step, seven against three | Needed for seven to win |
|---:|---|---:|---:|
| 4 | +3 to +14 % | 1.24 times | 1.32 times |
| 8 | +14 to +33 % | 1.23 times | 1.52 times |

Three drafts won on every text, so at four and eight clients the fixed switch already chooses right. At two clients seven drafts need 1.20 times the tokens (26.9 against 22.4 ms, taken from steps with the same number of rows), and 1.23 was seen at more clients. That would be about 2 % for seven drafts, too close to call without a measurement.

### The rule

- Two inputs, both already measured by the engine: step time by number of rows (`StepCost`) and acceptance by position. Keep the acceptance separately for each length, because the short pass is not the front part of the long one.
- The time of the drafter's own pass is part of the cost, for each length.
- All sequences of a step share one length, as today.
- The length that is not in use gets a trial step now and then, so that its figures stay fresh. The trial rate comes from its cost: trials together may take at most the share of time they can win back.
- Change the length only when the other one is better by more than the noise of the two figures. Without enough measurements the shipped switch decides.
- No model names and no fixed limits in the code. The same rule serves every block drafter.

The adaptive window (`draft-window: adaptive`) does not solve this. It always drafts the whole block and only checks fewer rows; the 27B lost a third of its speed with it at eight clients.

## Code Samples & Guidance

```
for L in declared lengths:                     # 3 and 7 drafts
    rows  = clients * (1 + L)
    gain  = sum over clients of 1 + p1 + p1*p2 + ... up to L     # p kept per length
    rate[L] = gain / (step_time(rows) + draft_time(L))
take the best rate; keep the current length unless the difference is larger than its noise
```

## Files

`core/engine_draft.cpp` (`block_shape`), `core/sched/scheduler.h` (`short_block_on`), `core/sched/step_cost.h`, one patch under `engines/radiance/patches/`, tests beside the scheduler tests, a replay script in `tools/lab/radiance/`.

## Validation

Card-free: with recorded figures the rule picks three drafts for Glimmer at eight clients on ordinary text and seven at one client; it picks seven on text with 95 % acceptance; it does not change length from step to step on steady text; with too few measurements it behaves exactly as today; off leaves every step unchanged.

On cards: no combination of clients and text slower than the shipped setting beyond the repeat spread; no disagreement between cards; the counters show both lengths in use.

## Effort & Risk

Medium: about a day for the replay, about 250 lines of engine code and tests after it. Risks: the figures for the unused length are old when the text changes; trial steps cost more than they bring; two lengths in one run change which row shapes meet, the place where Glimmer once faulted (repaired in 2130.9.0).

## Standards



## Acceptance Criteria

- [x] The possible gain is known from stored figures at one, four and eight clients. Not known: two and three clients on copied text, not run.
- [x] Closed with no gain found. Either the rule ships with a measured gain and no loss anywhere, or this item closes with the number that was too small.

## Notes

## Change Log

- 2026-12-29T21:11:37.221143+00:00 (created-by): Created by bigcherry-3
- 2026-12-30T04:55:14.281461+00:00 (state-transition): State: pending → completed
