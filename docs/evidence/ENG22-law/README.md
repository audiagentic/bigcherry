# ENG22 drafting checks on 2130.9.0

The [lab procedure](../../../tools/lab/radiance/eng22-arms.md) records the
request and analysis settings. Raw token IDs, top-five log probabilities,
counters and comparison tables are in `artifacts/ENG22-law`. Each start
ran under a separate lease at stock power. Production layouts stayed unchanged.

## Glimmer greedy check

Eight fixed prompts, 256 generated tokens, one, three, four, five, seven
and eight clients. Each start ran 18 full batches. Fillers repeated the
first prompts when a batch would otherwise be short. Use first occurrences
for the primary comparison. Both stock starts and short drafting recorded
zero unspeculated rows. Every first difference had both tokens in both
top-five lists.

The initial control used stock at one, four and eight clients. Its largest
one-sided log probability gap was 0.156 versus 0.213 across settings.
After seeing this result we examined the change in the signed margin
between competing tokens across all six loads. For a flip this is the sum
of the two absolute gaps. The choice of repeated prompt matters.

| Largest margin change | Stock across loads | Stock vs short at the same load |
|---|---:|---:|
| First occurrence | 0.217 | 0.262 |
| Last occurrence | 0.248 | 0.248 |
| All occurrences | 0.248 | 0.262 |

For tokens before the first difference, the 95th and 99th percentiles of
absolute log probability change were 0.0292 and 0.0617 across stock loads,
0.0288 and 0.0599 across settings. These figures describe rounding sensitivity.
They cannot identify which output is closer to ordinary greedy decoding.

### Additional control

After the first comparison, we fixed a new criterion before running a
one-client reference without drafting. The engine reported zero draft depth,
zero proposals and 255 unspeculated decode rows per response. We measured
the change in the reference top-two margin while the input prefix still
matched, including the first flip, at absolute margins below one in either
run. Missing alternatives excluded 2/5,100 and 2/5,460 stock positions and
1/4,719 short positions. The limit was 1% per arm.

Each prompt contributed the mean over its five multi-client loads and the
95th percentile pooled across those loads. We averaged the eight prompts
and the two stock comparisons equally. Intervals use 10,000 paired bootstrap
resamples of prompts. The matched comparison uses only positions eligible
on both sides and decides if the two comparisons disagree.

| Positions | Measure | Stock | Short | Short / stock (95% interval) |
|---|---|---:|---:|---:|
| All eligible | Mean | 0.0523 | 0.0454 | 0.868 (0.763–0.944) |
| All eligible | p95 | 0.1479 | 0.1411 | 0.954 (0.813–1.153) |
| Matched | Mean | 0.0492 | 0.0420 | 0.853 (0.727–0.954) |
| Matched | p95 | 0.1341 | 0.1241 | 0.925 (0.841–1.003) |

The reference check passed. Both ratios were below 1.10 and their upper
confidence limits stayed below 1.25. This result does not imply identical text.

## Sampled checks

Each arm used four raw prompts and eight workers, temperature 0.8 and 24
tokens per request. We tested positions 2–9 and the eight adjacent pairs
ending there. Independent seed sets avoid artificially identical stock
replays. The first 200 seeds per prompt formed a screening run. They count
toward the 1,000. In each comparison we permuted whole replies within
prompts 10,000 times and applied Holm correction to the 64 cells at 0.05.

Before examining full candidate results we added a second table grouping
outcomes with fewer than 20 observations across all arms of each cell.
Each candidate comparison must have no corrected rejections and mean total
variation (TV) within the stock permutation 95th percentile in both tables.
The stock-only power check uses 200 random splits. For the grouped table
the minimum detection rate was 80% for a 5% shift across cells and 80%
for a 10% shift in the median single cell. These simulated shifts move
probability toward a common outcome. Smaller changes and shifts among rare
outcomes can escape detection.

### Glimmer sampled result

**Stop at the sampled check.** One ungrouped cell failed even though the
mean distances passed. The initial screen stopped promotion. The
200-seed pilot had no corrected rejection. Every prompt had at least one
bit of empirical entropy at every tested token position in all three full
runs. Each arm returned 4,000 completions. Stock A and B recorded 7.000
proposals per reached first position and short recorded 3.00016. All had
zero unspeculated rows. The engine confirmed the short block from two
decoding sequences. One-client tails can still use seven proposals.

| Full table | Stock A/B mean TV | Stock 95% limit | A/short | B/short | Smallest adjusted p vs short |
|---|---:|---:|---:|---:|---:|
| Raw | 0.39239 | 0.39636 | 0.39430 | 0.39481 | 0.0192 |
| Grouped | 0.05461 | 0.05825 | 0.05489 | 0.05552 | 0.3968 |

For the windswept island prompt at position six, raw TV was 0.361 between
controls, 0.413 against A and 0.441 against B. The last comparison exceeded
its 0.435 critical TV (two of 10,000 permutations at least as large,
p = 0.000300 before correction). Grouping brought B/short TV to 0.097.
IDs 24 and 26 appeared 46 and 45 times in A, 41 and 47 times in B, and
65 and 70 times in short. Outcomes with pooled counts below 20 contributed
0.3505 of the 0.441 raw distance. These observations do not identify a
cause. A second sample cannot erase the original rejection.

The stock-only simulation used all 64 cells. Entries give detection rates
for 2%, 5% and 10% shifts. Critical TV ranges are the smallest through
largest observed first-Holm cutoffs by cell.

| Stock calibration | Critical TV range | Median single cell | Across cells |
|---|---|---|---|
| Raw | 0.095–0.796 | 0%, 2.5%, 33.5% | 39%, 100%, 100% |
| Grouped | 0.020–0.128 | 1%, 13%, 99% | 100%, 100%, 100% |

The grouped test met both power requirements before we inspected the
candidate, so we kept the planned sample size.

### Independent replication after the stop

The reviewer specified one follow-up after seeing the rejection. We kept
the first sample separate. We tested only the windswept island opening,
position six, using 4,000 fresh seeds per arm. Both arms ran eight workers
at temperature 0.8 with 24 tokens requested. Either two-sided combined
token-share or raw TV p below 0.01 would stop the candidate. We used
100,000 label permutations.

| Measure | Stock | Short | Absolute difference | p |
|---|---:|---:|---:|---:|
| IDs 24 and 26 combined | 411/4,000 | 449/4,000 | 0.00950 | 0.1800 |
| All token IDs | — | — | TV 0.24425 | 0.9101 |

Both runs recorded zero unspeculated rows and 7.000 / 3.001 proposals per
reached first position. Neither signal reproduced at the specified threshold.
This qualifies the test layout (since promoted to the [production layout](../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml))
for further evaluation. The original rejection remains recorded. Neither
the cause of that rejection nor equality of distributions is established.

## Flash-Next reverse comparison

The first pair used the stock lane at `6f8cea110`. The reverse pair used
release 2130.9.0, load then stock, each in a separate quiet window.
Both kernel lists included `spechub`. The same 24 rounds returned 104
streams of 256 tokens per start. The table reports stock / load, with
sampled medians at temperature 0.8 over seeds 7, 41 and 101.

| Clients | Prompt | First tokens/s | Reverse tokens/s | Reverse ms/step | Reverse accepted/step |
|---|---|---:|---:|---:|---:|
| 4 | Pattern | 180.6 / 199.9 | 173.4 / 199.5 | 49.85 / 49.09 | 5.16 / 6.35 |
| 4 | Creative | 169.5 / 197.0 | 173.5 / 193.8 | 49.24 / 50.18 | 5.16 / 6.12 |
| 1 | Pattern | 124.4 / 132.8 | 124.2 / 132.9 | 19.55 / 18.81 | 1.52 / 1.67 |
| 1 | Creative | 112.1 / 136.9 | 111.5 / 136.4 | 19.48 / 18.84 | 1.26 / 1.71 |
| 8 | Pattern | 265.2 / 297.8 | 260.9 / 304.1 | 66.47 / 69.38 | 10.31 / 14.37 |
| 8 | Creative | 247.5 / 288.9 | 252.4 / 292.1 | 66.35 / 69.62 | 9.76 / 13.70 |

Load throughput was higher in both orders. The four-draft ceiling, traversal
verification, coupling and adaptive control changed together. Both requested
524,288 KV tokens. Actual capacity was 524,288 / 524,300, while both
reported 5,655 of 5,687 engine experts resident and a 12,034 MiB host pool.
The reverse comparison retains the same capacity caveat as the first.
Greedy hashes matched on both solo prompts and none of the 24 concurrent
streams in each comparison. The reverse load arm averaged 3.142 rounds per
step over 2,380 steps. The shares at depths two, three and four were 29.9%,
33.6% and 36.5%. The calibration log counted 740 four-sequence and 662
eight-sequence steps. No lawless rows were reported.

## Flash-Next sampling on 2130.9.0

The pilot stopped on a grouped result. The three starts used the same
four-card configuration and kernel lists as the reverse comparison.
Each served 800 raw completions with 200 seeds per prompt. All 32 prompt
and token positions exceeded one bit of entropy in every arm. There were
zero unspeculated rows. Proposals per reached first position were 3.000,
3.000 and 2.371 for stock A, stock B and load. The adaptive log counted
1,314 drafting steps with 2.756 rounds per step and 241 eight-sequence
calibration steps. The average includes the final drain.

| Pilot table | Stock A/B mean TV | Stock 95% limit | A/load | B/load | Smallest adjusted p vs load |
|---|---:|---:|---:|---:|---:|
| Raw | 0.52805 | 0.52438 | 0.51031 | 0.51766 | 1.0000 |
| Grouped | 0.06102 | 0.05602 | 0.04797 | 0.05516 | 0.0128 |

Both stock repeat means exceeded their own permutation limits. Neither
candidate mean did. For the fourth prompt about the secret to a great
story, position six produced the only corrected rejection. The grouped
counts were as follows.

| Token ID | Stock A | Stock B | Load |
|---|---:|---:|---:|
| 279 | 14 | 7 | 4 |
| 264 | 13 | 9 | 6 |
| 13 | 6 | 5 | 10 |
| 11 | 16 | 7 | 3 |
| Other | 151 | 172 | 177 |

Grouped TV against load was 0.150 for A (permutation p = 0.000200,
Holm p = 0.0128) and 0.050 for B (p = 0.3323). With bins fixed from
all three arms, the exact two-arm check enumerated assignments of 200
observations per side, weighting each bin allocation by the product of
its binomial coefficients and dividing by the number of ways to choose
200 of 400. The upper-tail probabilities were 0.000158 and 0.3296.
The exact check corroborates the screen. It cannot distinguish a lasting
effect of drafting from variation among starts.

### Independent Flash-Next check after the pilot

We fixed the following rule after the pilot and excluded its data. Three
fresh starts ran in order on 2130.9.0 with eight clients, the same four
prompts in rotation, 24 requested tokens and 1,000 seeds per prompt per
start. Stock A used seeds 40001–44000, load 48001–52000 and stock B
44001–48000. Use `eng22_law.py flash --count 1000` with arm indices
0, 2 and 1 respectively, then pass the three output files to
`eng22_compare.py flash`.

First compare the two stock starts. A grouped mean TV permutation p below
0.01 leaves load undecided. Otherwise compare load with pooled stock.
Use 10,000 permutations per prompt, keeping each completion together.
Group outcomes with fewer than 20 observations across the compared arms.
Reject load if any of the following occurs.

- Any raw or grouped cell rejects at 0.05 after Holm correction across
  all 128 tests.
- Either table has mean TV p below 0.01.
- The fourth prompt at position six has TV p below 0.01 with the five
  bins fixed in the pilot table above.

The stock comparison cleared the first check (grouped mean TV 0.053391,
p = 0.08079). The pooled comparison passed all three remaining checks.

| Load vs pooled stock | Mean TV | Mean p | Minimum cell p | Minimum Holm p |
|---|---:|---:|---:|---:|
| Raw | 0.323070 | 0.75162 | 0.04350 | 1.000 |
| Grouped | 0.052430 | 0.64424 | 0.01460 | 1.000 |

| Fourth prompt, position six | 279 | 264 | 13 | 11 | Other |
|---|---:|---:|---:|---:|---:|
| Stock A | 54 | 30 | 25 | 38 | 853 |
| Stock B | 58 | 31 | 32 | 21 | 858 |
| Load | 50 | 32 | 31 | 44 | 843 |

The fixed bins gave TV 0.0185 (p = 0.39616). The pilot rejection did
not recur. These checks can miss small shifts. All three starts completed
4,000 requests each with zero unspeculated rows. Both stock starts
proposed 3.000 drafts per first position reached and load proposed 2.256.
Load logged 6,541 drafting steps, 2.579 rounds per step, 1,128 calibration
steps at eight sequences and zero lawless rows.

Both earlier timing pairs and the sampling checks used the original
helper hand-off and stock power. Production added two lanes in #4024
during the independent check.

## Flash-Next with two helper lanes

**Adaptive drafting improved sampled throughput by 6.5% to 22.7%** in
both orders on 2130.9.0. At temperature zero the concurrent results
were mixed, from −3.15% to +8.56% (one round per prompt and client
count per start). Both single-client greedy replies had identical hashes
across all four starts.

A was the production file from #4024 with three drafts and lanes of 4
and 32 rows. B was the test configuration (since promoted to the [production layout](../../../layouts/radiance/production/flashnext-4gpu.yaml))
with `spechub`, four drafts, traversal verification, adaptive depth and
load control. Its first lane fits the five rows a single sequence can
verify. Both arms inherited the production default power profile
(`efficient`) from `bc-model`. This check measured the combined change.
The distribution check above was not repeated with two lanes.

Each start ran 32 rounds in a separate quiet window. The ENG22 driver
ran 4, 1, 8 and 2 clients in order, pattern then creative at each load,
one greedy round then temperature 0.8 with seeds 7, 41 and 101. All
480 timed streams returned 256 tokens, with zero unspeculated rows.
The table shows median aggregate tokens per second over the three
sampled rounds. Gains compare B to A within each pair.

| Clients | Prompt | First A | First B | Gain | Second B | Second A | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Pattern | 118.93 | 127.67 | +7.35% | 127.54 | 119.76 | +6.50% |
| 1 | Creative | 107.30 | 130.86 | +21.95% | 131.12 | 106.87 | +22.69% |
| 2 | Pattern | 172.41 | 194.89 | +13.04% | 195.42 | 171.84 | +13.72% |
| 2 | Creative | 168.39 | 197.74 | +17.43% | 198.37 | 173.67 | +14.22% |
| 4 | Pattern | 260.12 | 293.98 | +13.02% | 300.40 | 266.38 | +12.77% |
| 4 | Creative | 248.46 | 282.34 | +13.63% | 289.11 | 248.12 | +16.52% |
| 8 | Pattern | 330.74 | 382.79 | +15.74% | 378.78 | 320.63 | +18.14% |
| 8 | Creative | 318.34 | 373.97 | +17.47% | 373.41 | 315.58 | +18.32% |

Within each row the slowest sampled B round beat the fastest A round
across starts. The actual KV capacities remained 524,288 and 524,300.
All three helpers reported `native prequeue on` with both lanes ready.

### How often verification exceeded 32 rows

After timing, each start ran one extra eight-client creative round
(seed 211, temperature 0.8). We polled `/metrics` about every 8 ms in
that round only. For intervals with exactly one decode step and no mixed
step, we added the increase in proposed tokens to the increase in first
draft positions reached. Every decode row speculated. The totals agreed
with the round counters. The table excludes mixed steps and intervals
spanning more than one step.

| Start | Observed decode steps | Missed | Above 32 rows |
|---|---:|---:|---:|
| First A | 118 | 0 | 0 |
| First B | 106 | 0 | 11 (10.4%) |
| Second B | 105 | 0 | 8 (7.6%) |
| Second A | 116 | 2 | 0 |

Both eight-client prompts gained speed in both orders, so the condition
for testing a 40-row second lane was never met.

### Fresh startup

The unchanged production file started on installed 2130.9.0 from a fresh
work root with the production power file. All three helpers prepared both
lanes. The reported 1 MiB helper admission failure on a separate lab
build did not recur here. An initial attempt with the host-wide power
file instead of the one used by `bc-model` stopped before measurement.
Its additional RX 6900 XT rule triggered a voltage restoration safety
check. That attempt contributed no timing data. The power journals for
the production startup and all four timed starts recorded restoration.
