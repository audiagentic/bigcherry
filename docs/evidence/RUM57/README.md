# RUM57 prompt replay

A plan learned from mixed traffic left almost no modeled gain on prose.
A plan learned from code alone left room for improvement after a shift.
Neither result establishes that a live exchange pays for itself.

Run `python3 tools/lab/radiance/rum57_prompt_replay.py RECORDING` on the
[headroom recording](../2026-12-23-live-moves-headroom/README.md) with
`own.npy`, `R/phases.log` and `R/heat/`. The [output](replay.txt) reports
the sum over 45 layers of the slowest helper's modeled milliseconds for
2,048 rows. Each layer has ten routes per row. The fits from 16 December
use 560 µs plus 0.24 µs per route on either XTX and 1,700 µs plus 1.91 µs
per route on the tail. There is no charge below half an expected route.

Use only complete five-interval windows (about ten seconds) within a phase.
Rank by counts from code A or all A phases, preserving engine ownership
and each helper's total capacity. Put the coldest helper experts on the
tail and balance the others by layer on the XTX pair. This approximates
a learned start. The first window of each B phase determines one list
of same-layer exchanges. Score its prefixes and full map on later windows
of that phase. Hindsight recomputes the greedy map on each scoring window.

| Start and new traffic | Static ms | Exchanges | Saving after 12 | Saving after 40 | Full saving |
|---|---:|---:|---:|---:|---:|
| Recorded → prose | 238.60 | 231 | 6.95 | 28.45 | 96.50 |
| Code → prose | 212.55 | 208 | 10.32 | 26.04 | 77.83 |
| Mixed → prose | 124.48 | 1 | 0.00 | 0.00 | 0.00 |
| Code → other languages | 189.74 | 181 | 8.40 | 18.53 | 55.71 |
| Mixed → other languages | 130.57 | 20 | 2.60 | 2.77 | 2.77 |

Savings are per chunk before costs. Prefixes stop at the plan length.
At the historical stress rate of four exchanges per second, 208 exchanges
would require 52 idle seconds, longer than the entire 34-second prose B
phase. The generator ran eight workers and paused three seconds **after**
each phase. Those gaps do not establish idle time within a shift. Even
12 exchanges in a gap would need demand to persist into the next burst.
For code to prose, a 12-exchange plan breaks even only if all costs plus
uncertainty are below 10.32 ms times the remaining matching chunks.

One recording, two held-out prose windows, mixed prompt and decode counts,
old costs and no measured migration or admission delay limit the result.
The static-to-mixed difference of 114.12 ms is a hypothesis for the cold
prompt screen. Real rankings can change engine ownership. No movement
or default change is justified by this replay alone.

## Cold prompt screen on 2130.9.0

**The mixed ranking passed the prose test.** It saved 732 and 756 ms
(8.7% and 9.0%) against a static repeat spread of 14 ms. The prediction
was about 18%. This compares two placements selected before serving.
Live migration stayed off throughout.

| Start | Ranking | Prose prefill ms | Prose wall ms | Code prefill ms | Code wall ms |
|---|---|---:|---:|---:|---:|
| S1 | Static | 8389.41 | 8401.04 | 7691.38 | 7706.03 |
| L1 | Mixed | 7657.01 | 7667.27 | 7651.69 | 7671.12 |
| L2 | Mixed | 7647.84 | 7658.88 | 7648.98 | 7669.66 |
| S3 | Static | 8403.75 | 8412.30 | 7968.25 | 7983.68 |

The predeclared test required both paired prose savings to exceed the
absolute difference between the static starts. We set aside S2 before
reading its measurements because another suite overlapped the run.
S3 repeated the static arm under exclusive build and GPU leases after
that suite exited. The suite also overlapped the second agent and easy
rounds of L2, which are excluded. No other rounds were dropped.

All starts used private copies of `flashnext-4gpu` at `de5ea0f40`,
three drafts, lanes of 4 and 32 rows, stock power, route counting and
helper trace level 1. Trace mode measures a fresh plan before serving.
No training start was needed. For L, sum the A windows of the replay
and rank by descending counts, preserving seed order for unseen experts
and protected positions as in `learned_placement.cpp`. The ranking file
SHA-256 starts with `7dadbee11893`. The native planner chooses the map.
Within each ranking the two manifests' entire owner maps matched
(static digest prefix `4e353e1a81bf`, mixed `0303ac82686b`).

Every start reported 524,288 KV tokens and 5,687 engine slab slots
including 32 shadow slots, leaving 5,655. The declared helper counts
were 9,723, 9,723 and 1,583. With protected layers excluded the workers
reported 8,987, 9,050 and 1,354. The large-lane route totals below are
identical across repeats. GPU times are sums of overlapping work.

| Prompt and ranking | Helper 0 routes | Helper 1 routes | Tail routes | GPU ms in helper order, first / second |
|---|---:|---:|---:|---|
| Prose static | 4622789 | 4520697 | 669445 | 2453, 2529, 3171 / 2455, 2530, 3188 |
| Prose mixed | 5037547 | 5014983 | 363697 | 2545, 2648, 2095 / 2547, 2647, 2096 |
| Code static | 5790571 | 5642116 | 61932 | 2773, 2839, 993 / 2775, 2836, 995 |
| Code mixed | 5633967 | 5721977 | 84524 | 2725, 2847, 1071 / 2727, 2849, 1073 |

After one warmup we took the first 27,000 tokens from the opening of
[Pride and Prejudice](https://www.gutenberg.org/cache/epub/1342/pg1342.txt)
and from the serving component's `session.cpp`, in that order. Neither
prompt was in the recording. Each completion requested one token and
used 15 pure prefill steps. The prefill column uses their summed engine
time. Prompt hashes matched across starts and every request reported
zero cached tokens.

### Eight-client controls

Each round requested 256 tokens from eight clients at temperature zero.
The agent prompts asked for review and a boundary test on eight C++
files. Easy used Gate E's number prompts. Distinct leading characters
separated repeats. Each cell gives **pure decode ms per step / total
prefill and mixed ms**. The second measurement follows the comma.

| Start | Agent | Easy |
|---|---|---|
| S1 | 50.55 / 3951, 51.54 / 5332 | 47.93 / 126, 48.75 / 126 |
| L1 | 49.67 / 3904, 51.73 / 3912 | 49.04 / 127, 47.72 / 127 |
| L2 | 52.52 / 3908 | 48.30 / 127 |
| S3 | 51.06 / 3950, 52.09 / 3939 | 57.15 / 129, 49.12 / 127 |

A small regression remains undecided. Within-start variation exceeds
the differences of interest. In S1 agent round two, layer 35 at 728 rows
spent 1,394 ms between engine publication and entry to the wait. Helpers
took 2.0–2.4 ms and waits were under 14 µs. Subtracting that one interval
for diagnosis gives 3,938 ms against 3,951 in round one. The prefetcher
woke in that batch and also during prose without a stall. Its role is
unknown. S3 had trace gaps of 295 ms on code (layer 19, 2,048 rows)
and 789 ms on easy (layer 1, 28 rows). The respective rounds accumulated
116 and 329 ms of host I/O pressure. No prose round had a gap over 100 ms.

### Refit and decision on live moves

The [refit output](refit.txt) comes from
`PYTHONPATH=tools python3 tools/lab/radiance/rum57_screen.py RECORDING SCREEN S1 L1 L2 S3`.
Use the real effective maps and the 13 complete 2,048-row chunks per
prompt. The traces cover 44 layers. Layers 34, 44, 46 and 47 stayed
local and layer 48 had no full-chunk helper event. Their individual
times cannot be isolated. The observed helper windows on prose span
about 53–54% of static prefill time and 49% of mixed time per equivalent
chunk. The remainder includes those layers, other engine work and the
effect of the two shorter chunks.

Fit GPU µs against routes with an intercept for each helper on S1 and L1.
The output shows mean signed residuals in 16 equal-count bins. As fixed
before pair two, adjacent bins with opposite signs and a bias over 100 µs
on either side trigger monotone interpolation after pooling decreasing
neighbors. The combined fit uses lines for the XTX pair and interpolation
for the tail. Freeze the static training window per layer. Predict the
larger of that local interval and the slowest predicted helper time plus
the training wait left after subtracting exposed GPU time. Sum over layers.

| Static minus mixed, ms per 2,048 rows | First pair | Reverse pair |
|---|---:|---:|
| Prose prefill normalized by token count | 55.55 | 57.34 |
| Observed full-chunk local plus wait | 58.33 | 59.68 |
| Observed engine local interval alone | 58.33 | 59.67 |
| Joint fit, same prompts | −4.66 | −4.66 |
| Fit only on code, score prose | 56.31 | 56.31 |
| Fit only on prose, score code | 0.00 | 0.00 |
| Code prefill normalized by token count | 3.01 | 24.22 |

The repeats test stability. Only the cross-prompt tests change the
workload. Code trained on prose has a large absolute level error as well.
The local interval moved by nearly the entire observed prose difference.
Freezing it misses that change. This interval includes overlapping work
before the engine enters the wait. The trace cannot assign it solely to
engine compute or to a helper.

With old costs and actual maps on those 44 layers, the recording predicts
230.79 versus 136.91 ms of prose helper time. With the joint fit and
static local intervals, the respective estimates are 360.06 and 339.94 ms.
Selecting the best improving prefix on the first window and evaluating
later windows leaves 8.14 ms per chunk from static (10 exchanges), zero
from mixed, and 16.21 ms from simulated code training (26 exchanges).
These are gross savings. Even the largest falls below the joint fit's
error on the placement difference. **Live move payback is undecided.**
Keep moves off. The strong cold-prose result alone does not justify
changing the serving default.

### Correction after seeing the result

The local interval includes the combine wait. On full chunks it tracks
the slowest helper (correlation 0.93–0.998 outside the stalled code run).
Holding that interval fixed hides the very gain being measured. We
corrected this **after seeing both pairs**. The original output above
remains the record of the first test.

Run the same command with `--combined` for the [correction](combined.txt).
For each layer, subtract the maximum helper GPU time from local plus
wait in the static training start. Add that mean remainder once to the
predicted slowest helper. The joint fit now predicts 53.00 ms less per
prose chunk against 58.33 and 59.68 ms observed on the traced layers.
Training on code alone predicts 68.37 ms. The corresponding predictions
for code are 0.51 ms jointly and 0.53 ms when trained on prose. Treat
differences within the roughly 5–10 ms prose error as unresolved.

The following are gross savings per 2,048 rows on later recorded windows.
The first window chooses the exchanges. Each cell gives the number of
exchanges and the saving in ms. Only prose and code were measured on
cards for this model. For the other-language replay we have no measured
remainder. It cancels between maps, so we compare helper times alone.
The mixed ranking uses the A half of the same recording. The B windows
test later traffic of those kinds. They cannot show what happens on a
new workload.

| Starting map | Prose | Code | Other languages |
|---|---:|---:|---:|
| Shipped | 61 / 49.99 | 1 / 3.22 | 86 / 49.89 |
| Mixed | 0 / 0 | 0 / 0 | 0 / 0 |
| Code only | 88 / 49.41 | 0 / 0 | 88 / 47.75 |

On the 13 full prose chunks across 44 layers the 6900 XT received
358,819 of 11,714,560 routes (3.06%) with mixed placement versus
660,452 (5.64%) with the shipped ranking. The denominator includes
engine routes (2,048 rows × 10 routes per row per layer). This is a
reference for spotting new traffic, not a calibrated trigger.

## Ranking-only controls

One uncounted start measured the plan on 2130.9.0. Then we served the
same private production copy at `de5ea0f40` with default efficient power,
no route file, no tracing and live moves off, under exclusive GPU and
build leases. Only `handoff.heat` changed. To reproduce the mixed file,
add `--rank layouts/radiance/heat/flashnext-mixed.hot-first OUTPUT` to
the replay command, with a new output path.

The order was shipped, mixed, mixed, shipped. Each start warmed up
with one short request. We sent 27,000 tokens each of prose and code,
then six alternating rounds each of agent and easy prompts at eight
clients, then three solo agent rounds. Decode requests used greedy
sampling and 256 output tokens. The throughput measure is aggregate
output tokens divided by elapsed batch time, including prompt time.
The long-prompt measure is prefill step time. The rule set before the
runs required faster prose twice. For each other measure a loss in
both pairs greater than the absolute difference between the shipped
starts blocks the ranking. Throughput comparisons use medians.

**The ranking fails the solo agent check.** Keep the shipped ranking
and leave live moves off at this stage. The later checks below were added after this result.

| Measure | Shipped 1 | Mixed 1 | Mixed 2 | Shipped 2 | Gain 1 | Gain 2 | Static spread |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose ms | 8631.04 | 7928.55 | 8003.01 | 8642.48 | 702.48 | 639.47 | 11.44 |
| Code ms | 8003.01 | 7947.62 | 7963.07 | 8005.85 | 55.39 | 42.78 | 2.84 |
| Agent 8 tok/s | 234.693 | 235.685 | 233.535 | 233.726 | 0.992 | −0.191 | 0.967 |
| Easy 8 tok/s | 440.302 | 440.737 | 440.584 | 441.162 | 0.435 | −0.578 | 0.860 |
| Agent 1 tok/s | 123.576 | 120.444 | 120.669 | 123.917 | −3.132 | −3.248 | 0.341 |

Prose improved 8.1% and 7.4%. The solo throughput loss of 2.5–2.6%
exceeds the spread in both pairs. It depends on the prompts. In both
shipped starts, the three solo prompts took 72, 78 and 86 decode steps.
Both mixed starts took 78, 77 and 84. Mean decode time per step ranged
from 20.36 to 20.64 ms across all 12 rounds. Prompt one needed six more
steps and became the median instead of prompt two. The other two each
gained throughput. Three prompts cannot estimate how often this happens.

All 101 measured requests per start had distinct prompt hashes, equal
in order across starts, and zero cached tokens. The full maps matched
the corresponding screen maps above. KV capacity, engine budget and all
three helper counts remained equal. Every start reused the measurement
and sealed it again before timing. The two ranking changes required a
new seal. On the unchanged starts, replay compared a derived histogram
path before dropping it. Every sealed manifest had a null histogram and
period zero. Host I/O pressure during prose totaled 47.5, 0.6, 0.9 and
232.1 ms respectively. Both shipped starts agreed within 12 ms. We kept
all rounds.

The earlier trace stalls coincided with disk pressure. The periodic
snapshot writer held the same mutex needed by requests during file I/O.
This is a plausible explanation, still unproven. The controls ran with
that writer disabled. Neither histogram fix was in the measured build.


## Independent one-client check

We fixed this test **after the failed control**. Three prompts were
sensitive to how many drafts the model accepted on one answer.
The control did not save generated text. Its step counts cannot
establish that answers changed. The new test saves output hashes
and draft acceptance for each prompt. The earlier failure stands.

We froze [128 prompt hashes](prompts.sha256) before the first start.
The list digest starts with `4322a1378cb0`. We interleaved agent
reviews of new serving source excerpts, code completion on helper
sources, continuations of different prose passages and chat requests.
Each arm uses the same order, one request at a time, temperature zero
and 256 output tokens. Use the same release, layout, power and stored
measurement as the controls. Start shipped first and mixed second.

For each prompt subtract shipped throughput from mixed throughput.
Bootstrap the mean difference over paired prompts (100,000 resamples,
seed 57, percentile 95% interval). Express differences as percentages
of the mean shipped throughput. The median of per-request decode ms
per step may rise at most 0.5%. The throughput interval must include
zero or lie above it, with half-width at most 1.5 percentage points.
A wider interval after 64 prompts allows one more pair on the other
64 and a single decision on all 128. Family results are descriptive.

**The independent speed check passed.** The [first 64](solo64.txt)
gave −0.353% [−1.942%, +1.167%]. The half-width was 1.555 points,
triggering the single extension. Across [all 128](solo128.txt)
median decode time rose from 20.3091 to 20.3227 ms per step (+0.067%).
Throughput rose from 120.65 to 121.25 tok/s. The 95% interval includes
both a small loss and a small gain, with a half-width of 1.172 points.

| Workload | Pairs | Shipped tok/s | Mixed tok/s | Change | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| All | 128 | 120.65 | 121.25 | +0.50% | −0.66% to +1.68% |
| Agent | 32 | 119.75 | 121.42 | +1.39% | −0.55% to +3.32% |
| Code | 32 | 126.34 | 125.99 | −0.27% | −2.11% to +1.65% |
| Prose | 32 | 104.85 | 108.74 | +3.71% | +0.88% to +6.70% |
| Chat | 32 | 131.66 | 128.87 | −2.12% | −4.41% to +0.07% |

All starts used the corresponding screen maps and budgets. No prompt
tokens were cached. Decode steps totaled 11,692 shipped and 11,600
mixed. Accepted draft tokens totaled 21,112 and 21,197 respectively.
**None of the 128 pairs had identical full text hashes.** A hash
difference gives no measure of severity or quality.

Run `python3 tools/lab/radiance/rum57_solo.py A3 N3 A4 N4` on the four
start directories. The script reads one ordered `rounds.jsonl` per
start. For the first decision supply just A3 and N3.

## Token probability check

Before opening a test layout we required a separate quality comparison.
We fixed this rule after observing the first 64 hash mismatches and
before scoring. Use a single neutral reference and score shipped,
mixed, shipped. Average the two shipped KL values at each position,
then subtract that average from mixed. Resample contiguous 256-row
blocks 100,000 times with seed 57. Include the last 48 rows as a short
block and divide each resampled sum by its actual row count. A wholly
positive 95% interval fails. A half-width above 20% of mean shipped
KL leaves the comparison undecided. Top-1 agreement is descriptive.
There is no absolute KL threshold in this check.

The stored TP2 reference lacked the measured YaRN factor of two.
We recorded a fresh full-vocabulary reference with `bc-serve quality`
on 2130.9.0 using the R9700 alone, the same model, INT8 cache and
YaRN factor two. The four documents in [corpus-4](../2026-11-22-kld-corpus-reference/README.md)
give 8,240 scored positions. The input file SHA-256 starts with
`c335b9a3` and the token file matches the old reference byte for byte
(`098d5651`). The different FNV identifiers reproduce with the old
and current initial values. All three scores use the new reference.
This measures prefill probabilities. It cannot establish answer quality
on arbitrary requests or identical greedy decoding.

Run `python3 tools/lab/radiance/rum57_quality.py SHIPPED1 MIXED SHIPPED2`
with the three binary `.rows` files in order.

**The [quality check](quality.txt) passed its predeclared rule.** The
two shipped runs were identical row by row. Mean KL rose from 0.052943
to 0.054349, a difference of +0.001406 with a 95% interval of
−0.004837 to +0.010234. The half-width of 0.007536 was below 0.010589.
Top-1 agreement fell from 89.93% to 89.61%. The interval includes zero
and also allows some degradation. These data establish neither identical
probabilities nor a quality improvement.

## Combined check with adaptive drafting

Production changed in #4033 after the original tests. The
ranked test layout (since promoted to the
[production layout](../../../layouts/radiance/production/flashnext-4gpu.yaml))
inherits the current four-draft settings, traversal verification,
load-aware adaptive depth and 5/32-row helper lanes. Only the ranking
changes at runtime. The previous speed and KL measurements above used
the earlier three-draft layout.

Both arms used the stock lane built with engine and production sources
from `c905189e7`, including #4030 and #4035 (build ID
`e0e5c04dd7d8ee35d13e87143f7f84e5`). An uncounted start measured
the shipped plan. The timed shipped start logged `stored plan reused`
and the manifest digest matched. Changing the ranking reused the
measurement and sealed a new plan, as expected. Both used efficient
power, exclusive GPU and build leases, no helper trace and no histogram.

We fixed the rule before starting. Time two different 27,000-token
prose prompts (the opening and a passage from chapter XL of *Pride
and Prejudice*), then six alternating rounds each of agent and easy at
eight clients. Require at least 5% lower prefill time on **each** text
and no more than 2% lower median throughput for either workload. A
2–4% loss on a median calls for one reversed pair and the same check
on the means of the paired medians. A larger loss fails immediately.

**The combined check passed.** All 98 measured requests in each start
had matching prompt hashes in order and zero cached tokens. No reverse
pair was triggered.

| Measure | Shipped | Mixed | Improvement |
|---|---:|---:|---:|
| Opening prefill ms | 8648.01 | 7928.10 | 8.32% |
| Chapter XL prefill ms | 8707.33 | 7930.65 | 8.92% |
| Agent 8 median tok/s | 231.31 | 231.95 | 0.28% |
| Easy 8 median tok/s | 431.46 | 435.17 | 0.86% |

Both passages came from one novel, *Pride and Prejudice*. The 8–9%
prefill reduction applies to those passages. The recorded prose replay
supports the direction of the change. Its magnitude on other authors,
genres and languages remains unknown.

| Round | Agent shipped | Agent mixed | Easy shipped | Easy mixed |
|---:|---:|---:|---:|---:|
| 1 | 213.67 | 206.12 | 431.43 | 358.13 |
| 2 | 232.66 | 233.52 | 442.89 | 435.53 |
| 3 | 231.48 | 232.34 | 437.33 | 427.22 |
| 4 | 230.16 | 231.56 | 421.57 | 434.81 |
| 5 | 231.14 | 229.19 | 431.50 | 436.88 |
| 6 | 233.17 | 234.62 | 426.34 | 439.86 |

We retained every round. The first agent batch took 76 decode steps
at 71.47 ms each on shipped and 86 at 67.61 ms on mixed. The later
agent batches took 97–102 steps at 46.67–48.29 ms. The first easy
batch on mixed took 80 steps at 69.75 ms. Subsequent easy batches on
mixed took 101–103 at 44.26–45.22 ms. Relative to the median of rounds
2–6, the first agent batch lost 7.7% shipped and 11.3% mixed. The
first easy batch lost 17.8% on mixed.

The load-aware controller refreshes its cost estimates every 64 updates.
At the first cumulative depth report (nine refreshes, during easy round
three), four drafts accounted for 10.5% of rows on shipped and 20.2%
on mixed. By shutdown (20 refreshes) those shares had fallen to 7.1%
and 12.3%. The mean number of draft rounds per step fell from 2.500
to 2.372 and from 2.740 to 2.512, respectively. At eight clients four
drafts can require 40 verification rows, above the 32-row small lane.
The timing and depth changes are consistent with calibration shifting
work into the small lane. The logs aggregate several batches, so they
cannot tie individual slow steps to a particular depth or prove the
cause. One pair cannot establish a change in tail latency.

Both starts had 524,300 KV tokens and 5,658 resident engine experts.
Helper counts were 9,722, 9,722 and 1,582. Compared with the earlier
map for the same ranking, one expert per helper moved to the engine
and every other owner stayed the same. Owner digest prefixes were
`72be9f9062ff` and `4a6c2fbd6b8d`. This check used private copies of
the production file. The checked-in test variant has the same runtime
settings as the mixed arm. This comparison made no production change.
