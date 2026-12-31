# Hy4.1 single-owner KV, fixed and overlapping expert ranges

This is a lab follow-up to the [host-pool comparison](../2026-12-31-hy41-host-fit/README.md).
Use [these build switches and probes](../../../tools/lab/hy41/README.md#switching-whole-experts-during-a-request-eng37).
No change to production layouts.

## Matched tokens

One R9700 owns attention and 8.59 GiB of INT8 KV. Two XTXs each budget
1 MiB for KV. Dense work uses three ranks on one engine. The RX 6900 XT
is idle. Use stock power, FP8 Engram in RAM, exact TP wire, no P2P,
1,048,576 total KV tokens, eight slots, batches of 512 and no drafting.
The donor cap is 1,536 MiB per spilling rank. All sessions include a
startup request before the samples. A keeps 168/172/172 routed experts
per layer. B keeps 128/192/192. The hold arms disable borrowing empty KV
space while preserving ordinary heat movement.

Each cell is median aggregate generated tokens/s over three consecutive
trials, including prompt and scheduling time. Run one session per arm,
then 1, 4 and 8 clients in order with distinct prompts. No error bars
are implied. See [paired.tsv](paired.tsv) for each observation, predicted
decode rates and a digest of the ordered token ID lists.

| Arm | 1 client | 4 clients | 8 clients |
|---|---:|---:|---:|
| loanA | 34.56 | 88.10 | 121.47 |
| loanB | 33.22 | 83.33 | 114.55 |
| holdA | 31.26 | 82.91 | 116.59 |
| holdB2 | 31.97 | 81.21 | 113.15 |
| hybrid3, hold, change at position 332 | 29.77 | 80.95 | 114.24 |
| stageA, loan, per-rank staging | 32.47 | 76.88 | 105.30 |

Each arm matched all 39 forced output token sequences of holdA.
The grammar constrains 128 generated tokens. This controls token
identity but cannot demonstrate correctness, identical logits or
representative chat speed. The large pressure benefit from the earlier
unconstrained writing trial did not repeat. In trial c8-2, shifting
from loanA to loanB cut estimated R9700 streaming demand from 0.69 GiB
to 0.003 GiB but increased the two XTXs from 5.88 to 9.85 GiB together.

The first switch trial used position as the trigger, with the original
sort followed by filtering and a second scatter. Later builds omit the
first standalone scatter when selection is unfused. The additional 60
copies per layer cost about 8.36 GiB of host pool. The two stored XTX
widths are 212 and 192. Changing the active range does not immediately
evict inactive copies. This matters when interpreting a change in
resident fraction.

## Staging and correctness controls

[Prefill](prefill.tsv) uses three separate cold prompts of 8,584 to
8,588 tokens, repeated across the arms. Median rates were 571 tokens/s
for loanA, 526 for loanB and 484 for stageA. With staging, the first
prompt staged 54.3, 75.5 and 76.5 GiB by rank. Avoid enabling that
extra movement by default. [Traffic](traffic.tsv) reports rank counter
deltas across the complete request. Estimated nonresident expert demand
is distinct from bytes physically copied. Staged and prefetched bytes
may already be included in host-to-device counters. Reduction bytes are
logical payload, not PCIe or wait-time measurements.

On the separate greedy questions, loanB answered all 20 correctly.
LoanA, hybrid3 and stageA each answered 19, returning an extra final
letter on the same Python slice. [Memory](memory.tsv) reports the
lowest sampled host memory available and changes in host-wide swap
and OOM counters. A zero case count means no greedy suite was run.

## Live pressure and synchronisation

In pressure8, each batch carried the aggregate KV MiB from the scheduler.
This low-threshold run also used per-card staging. One trial at each
concurrency matched all 13 forced sequences. The [128K trace](pressure8.tsv)
follows the subsequent 131,066-token prompt, zero prefix hits, six output
tokens budgeted. Exact retrieval at 33% took 306.95 seconds at 427.32
prompt tokens/s. The separate free-answer check passed 20/20. The
threshold of 8 MiB is deliberately below the first long sample, so
interpret this as a high-pressure routing check, not a timing of the
crossover. Samples are periodic and can miss the peak.

The [per-operation profile](profile.tsv) is separate from speed trials.
Use profile-ops and `workload.py decode` on the fixed 172 build (profA)
and the direct-read 4,096 MiB build (profOcc). Subtract the first
cumulative dump from the last using profile_report.py with --steady.
Each rank recorded 118 step equivalents based on 82 routed expert
multiplies per step and 84 reductions. The occupancy run stays below
its threshold here. The counters include queue and peer wait effects.

| Mean ms per recorded step | R9700 | XTX 1 | XTX 2 |
|---|---:|---:|---:|
| Fixed reductions | 8.84 | 23.05 | 22.65 |
| Fixed expert multiplies | 5.85 | 6.23 | 6.61 |
| Overlapping ranges, reductions | 11.32 | 23.50 | 23.71 |
| Overlapping ranges, expert multiplies | 6.06 | 8.34 | 8.17 |

Filtering and sorting cost about 0.52 ms each step per rank in the
overlapping version. The larger increase on the XTXs is in the two
expert multiplies. Ranks run concurrently. Never sum the three columns
to estimate end-to-end latency. A reduction's measured duration alone
does not identify how much of it is data transfer.

## Four-card and drafting trials

In cold, keep TP3 as in loanA, but add a dedicated 6900 XT helper with
the same priority file as the earlier 32K study. The engine reserved
the first 3,799 entries. See the final owner check below. Prequeue was on with
six lanes. The worker loaded 4,422 experts and reported 31,676 requests
with 645,648 routes for the run. The two XTXs had no remaining weight
spill. The R9700 had 5.59 GiB. The host pool including optional spare
slots was 18,955 MiB. Three writing trials gave 12.65, 12.80 and
12.80 tokens/s. One matched trial each gave 10.81, 16.46 and 25.55
aggregate tokens/s at 1, 4 and 8 clients. The matching first trials of
loanA gave 30.95, 86.86 and 120.43. The 6900 XT saved RAM but had a large
coordination cost in this topology. The worker reported no useful GPU
timer in this run, so its log cannot isolate the cost of compute.

In df4, the TP3 trunk has no external helper. The R9700 also owns draft
attention. The two XTXs participate in draft feed-forward and vocabulary
operations. Initially the XTXs tried to resolve dfly_sel even though they
had no pages. The next attempt failed because the draft head did not use
the uneven vocabulary spans. After both fixes, depth two completed three
128-token writing requests. The server reported 148 accepted of 466
proposed tokens with prompt lookup available. Median writing speed was
47.09 tokens/s. This is encouraging against the prior 37.75 without
drafting, but generated text and warmup differ. Separate greedy cases
passed 19/20. No logit equivalence or broad quality claim follows.

The helper2 control used a single R9700 trunk, depth two, two XTXs
with 6,778 experts each and the 6900 XT with 4,401. The R9700 kept
3,035 experts. All helpers had two prequeued lanes. Writing median
was 46.65 tokens/s (45.09, 52.03, 46.65), with 145 of 472 proposals
accepted. The control left at least 113.53 GiB host memory available.
A separate set of 40 four-token prompts (draft_probe.py) produced
37 matching texts between df4 and helper2. These short probes accepted
85 of 120 proposals with df4 and 86 of 120 with helper2. They target
predictable responses and are not representative of longer completions.

See [writing.tsv](writing.tsv) for response digests and proposal counts
and [answers.tsv](answers.tsv) for the individual greedy checks. In
helper2, the forced sequence client trials were run after writing,
quality and the four-token probe. They reached 63.53, 78.61 and 108.96
aggregate tokens/s for 1, 4 and 8 clients. Do not compare constrained
single-client rates with free writing. Prefix lookup and repeated
digits can make the matched sequence very easy to predict.

The coldcap repeat applied the 1,536 MiB limit to the spilling rank in
the cold-helper layout as well. The fixed owner layout still needed
5,732 MiB of overflow. Its host reservation fell from 18,955 to
7,268 MiB and minimum system availability rose from 96.24 to 107.92
GiB. Both cold runs passed 20/20 free questions, matched the 13
constrained sequences and recorded no swap writes. Median writing was
12.76 tokens/s with the cap. The cold priority file was the same one
as in the earlier 32K study. Check its digest in the manifest.

## Prediction and concurrency

In xp2 the direct-read 168/172/172 layout linked all 40 adjacent
routed pairs on each rank. The mover could predict two expert copies
per layer. The gate rested the XTX queues after only 8% reuse of 708
and 640 copies respectively. The R9700 used only 20 copies over 2,048
layers. These are log observations. The link table's prefetch column
remained zero, so don't use it to price this queue. Prefetch and helper
prequeue are separate mechanisms. Median prefill was 570 tokens/s.
The greedy check passed 19/20. There was no clear speed benefit over
loanA.

The dfclients repeat of df4 recorded 30.23, 47.86 and 47.04 tokens/s
on the three writing prompts with the same proposal counts as df4.
All four arms below produced the same 39 forced token sequences.
The table gives median aggregate tokens/s including the prompts.

| Arm | Draft depth | 1 client | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| loanA | off | 34.56 | 88.10 | 121.47 |
| xp2 | off | 34.37 | 87.74 | 121.15 |
| dfclients | 2 | 56.62 | 88.48 | 82.85 |
| helper2 | 2 | 63.53 | 78.61 | 108.96 |

At eight clients the fixed three-rank arm with drafting off led this
workload. Splitting the drafter helped over loanA at one client and
cost about 32% at eight. At four the rates were close. These are short
prompts with a shared KV budget. They do not measure eight concurrent
million-token contexts.

## Growing a real prefix

The full run uses the held-byte switch at 4,096 MiB with normal KV
loans, direct reads, a 512-row prompt chunk and no drafting. No 6900 XT
helper is active. The 1,048,576 positions are one aggregate budget.
[Transition counters](transition.tsv) are differences between live
samples. The heat engine credits a selected expert once per observation
and pass if its count is positive. Percentages are shares of those
observations, not fractions of the 16 individual choices on every token,
FLOPs or kernel time. The long trace counts only active expert selections.
[Free VRAM](headroom.tsv) uses device totals minus maximum sampled driver
usage. Two-second snapshots can miss a smaller margin.

The switch took place between 494,592 and 496,640 tokens held, or
4,092.20 and 4,109.07 MiB. Before the crossing the shares were
32.97/33.80/33.23 percent, in R9700/XTX/XTX order. Over the first
minute afterwards they were 25.18/37.48/37.34 percent. The two
one-minute windows next to the crossing used 12 five-second intervals
each. Net KV growth slowed from 537 to 503 tokens/s. Estimated streaming
demand rose from 0.69 to 1.75 GiB/s. On the first XTX, resident
selections fell from 98.07% to 92.72%. The transition itself was even
more expensive. This is one continuous request with growing attention
cost and changing inputs. It demonstrates live routing. It does not
establish a speedup over a fixed split at equal occupancy.

[Full trace](full.tsv) and [request results](retrieval.tsv) cover the
cold retrieval and warm continuation. The engine answered LEMON-7193
exactly with the key at 67% of the generated text, 1,048,570 uncached
input tokens and six output tokens. The cold run took 2,039.77 seconds,
514.21 prompt tokens/s. The warm follow-up reused 1,046,528 of 1,047,769
prompt tokens, then generated 128 tokens at 17.94 tokens/s. This took
9.92 seconds including the uncached suffix. The following 20 short
greedy checks passed. Reusing the prefix in the same process does not
test a restart.

The R9700 carved 8.59 GiB for the INT8 cache. The highest sampled
occupancy was 8,644 MiB. Retained block counts can fall after request
completion. R9700 expert slots in VRAM fell from about 6,050 to 3,768.
Both XTXs stayed at 5,511. The three ranks logged 70, 156 and 148
refused slab allocations and no host pool starvation. Sampled free
device memory reached 193.5 MiB on the R9700 and 273.5 MiB on each XTX.
Available system RAM stayed at or above 82.11 GiB. No process swap,
system swap writes or OOM kills were observed.

The [earlier helper trial](../2026-12-30-hy41-helpers/README.md#cold-retrieval-at-the-limit)
reached the first token in 1,579 seconds. That trial used a different key
position and drafting enabled. The earlier replicated TP3 trial took
2,836 seconds with smaller chunks. The new arm sits between those times.
Keep the full helper layout as the reference for this use.

## Which experts did the 6900 XT actually get?

The native planner used an engine-first reservation before assigning a
single helper. In cold and coldcap, the runtime kept the first 3,799
entries. Only 623 of the 4,422 intended cold entries reached the 6900 XT.
The first layer preference trial (group16) is also a negative control.
Two sizing passes showed 16 remote layers but the final engine had all
41 and just 29 of the balanced cold IDs. Both cases show why checking
the seed and the helper count alone is insufficient.

The [owner check](helper.tsv) uses the final manifest, one entry per
(layer, expert). The cold prefix ranks each layer and dense rank from
least to most used in the training histogram and interleaves the
lists. This keeps all three dense ranks involved. The bottom quintile
is a separate global comparison with the original hot-first training
order (zero-based rank 16,794 or later of 20,992). Neither definition
guarantees that an expert is cold on another prompt. The overlap column
checks actual IDs against the chosen seed after the reservation.
Worker requests, rows and routes are cumulative across the session.

In helper2, the single R9700 control with three dedicated helpers,
the original hot-first seed works directly. The R9700 reserves 3,035.
The two XTXs take alternating entries from ranks 3,035 through 16,590.
The final manifest gives the 6900 XT exactly the last 4,401 entries,
ranks 16,591 through 20,991. This is the cold tail across the whole
model.

For the single 6900 XT helper alongside a TP3 engine, use
`HY41_COLD_ENGINE_UNITS=3799` to move the lowest priority suffix ahead
of the preferred IDs. The engine derives its reservation as usual.
The rest of the file retains the intended order. In focus41 this gave
the 6900 XT all 4,422 cold IDs from the interleaved priority list.
Of these, 4,079 also fell in the global coldest fifth. In focus16 and
focus10, prefer just 16 or 10 evenly spaced layers. This changes which
experts are cold enough to take. All use the same 1,536 MiB spare-slot
cap and test order as coldcap.

The final native owner maps matched all 4,422 intended slots on each
corrected arm. Prequeue reported six active lanes. Writing is the
median of three 128-token free responses. The other columns give one
cold 8,584-token prefill and one trial of each forced client count,
in tokens/s. The last column is the separate short-answer check.

| Arm | Writing | Prefill | 1 client | 4 clients | 8 clients | Correct |
|---|---:|---:|---:|---:|---:|---:|
| coldcap | 12.76 | 393 | 10.92 | 16.43 | 25.24 | 20/20 |
| group16 | 16.45 | 91 | 12.10 | 11.85 | 16.07 | 20/20 |
| focus41 | 18.90 | 554 | 12.72 | 19.68 | 32.25 | 20/20 |
| focus16 | 16.73 | 357 | 13.94 | 21.44 | 30.42 | 19/20 |
| focus10 | 21.60 | 200 | 15.80 | 18.04 | 24.60 | 19/20 |

All matched the same 13 forced sequences. Free writing differed. The
two misses in focus16 and focus10 were the same extra letter on the
slice question. Fewer handoffs did not guarantee less work. From
focus41 to focus10 the worker request count fell from 22,231 to 9,170
but routes rose from 338,799 to 1,208,070. Distributed cold placement
gave the best prefill and eight-client rate of these trials. Neither
that nor layer concentration caught the direct-read TP3 control on
matched requests. Prefer the single R9700 trunk with three helpers when
using all four cards. Leave the tested switches in the lab pending
numerical parity, longer concurrency and restart tests.
