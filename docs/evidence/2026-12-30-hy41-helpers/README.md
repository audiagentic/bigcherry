# HY01 whole experts and split experts

These are local development builds of Radiance 2.14.0. See the
[reproduction steps](../../../tools/lab/hy41/README.md) and
[earlier TP3 validation](../2026-12-30-hy41-tp3/README.md).
One client, stock power, INT8 KV, host KV off, Engram in pinned RAM.
The RAM tables use E4M3 with BF16 scales except in the BF16 control.
The usual measurement reserves 1,048,576 positions, uses 1,024 rows per
prompt chunk and times three uncached prompts per phase. Decode generates
128 tokens from a short writing prompt. Prefill reads 8,584 to 8,588
tokens and generates one. The two phases measure separate requests.
These speeds describe short contexts. Only the capacity test fills the cache.

TP3 uses two XTXs and one R9700. Each card reads 512 columns of each selected
expert. The four-card layout uses an R9700 for attention, routing, shared
layers and the first expert slice. The XTXs and a 6900 XT run whole experts.
This changes both attention placement and expert execution. The comparison
does not isolate the cost of just splitting the experts.

## Placement and timing

Each of 41 routed layers selects 16 of 512 experts. The host check measured
3,649,536 bytes per expert, including scales. That gives 55.7 MiB selected
per layer and 2.23 GiB per token across the routed layers, before any reuse.
The initial heat order interleaves layers. The trained order uses a separate
routing histogram from this trial. Related prompts favour that order.

At 1M with drafting disabled, the R9700 held 3,109 experts of 3,141 planned,
each XTX held 6,777 and the 6900 XT held 4,297. The engine reserved 32 shadow
slots for swaps and reported 32 experts in RAM. Disabling prequeue with the
same placement and original grouped kernel cost 7.58 decode tokens/s.
The recorded worker logs confirm native prequeue and the session reports
helper combine active. Automatic live placement calibration stayed off.

[Operation timings](operations.tsv) group device or host operations by
weight. Each device timing can include several kernel launches. The 118-step
engine samples subtract the first cumulative dump from the last.
The TP3 profile used a 256-token chunk limit. The R9700 prompt trace includes
24 startup steps and nine prompt chunks. Helper timing needs a separate
instrumented worker, which disables prequeue. Bucket capacity is the
selected lane size. Calls include the startup canary. Times from different
cards overlap and cannot be added to predict end-to-end time.

With prequeue enabled, the trace of the direct kernel on all three helpers
covered 6,149 single-row layer calls including startup. Group by engine
entry timestamp and layer. 6,139 calls used at least two helpers and
2,076 used all three. Across calls, helper durations summed to 336 µs on
average. The mean longest helper took 172 µs. The engine's longest local
plus wait interval was 190 µs on average, of which about 140 µs was wait.
Those intervals include compute and transport. Each card's GPU duration
uses its own clock. The two XTXs averaged 145 and 157 µs when active,
the 6900 XT 102 µs. With the direct kernel on the 6900 alone the XTXs
averaged 391 and 393 µs.

## Drafting and Engram

The 917,504-position control uses 7.43 GiB KV on the engine, against
8.49 GiB at 1M. With two draft tokens and the direct verification path it
decoded at 47.19 tokens/s, against 37.01 without drafting. Both passed
20 short answers and one synthetic tool exchange. The independent
scalar comparison covers signed weights and E4M3 activations on all
three helpers. A separate upstream kernel checker supplied incompatible
activation types for the grouped W4A8 cases. Its rejected cases remain
unqualified. This is lab evidence only.

With depth two and 917,504 positions, the same 40 four-token prompts
yielded 84/124 proposals accepted with E4M3 tables and 85/124 with the
original BF16 tables. The generated text agreed in 38/40 cases. Longer
writing trials accepted 151/464 and 162/440 respectively, but all three
pairs diverged in generated text. Radiance permits hybrid prompt lookup.
The counters include proposals supplied by that path. Neither comparison
establishes full numerical equivalence. The original tables used 118.02 GiB
and the converted tables 60.24 GiB. During the BF16 run system swap writes
rose by 563.5 MiB, despite zero observed engine swap. The FP8 arm avoids
that extra host pressure.

## One cache versus tensor parallel attention

The [comparison](comparison.tsv) reports median tokens/s over three requests
and sums proposal counts across the decode requests. With two draft tokens
and 512 prompt rows, one engine allocates 9,096,367,120 bytes for KV.
Each query head reads the same compressed latent row and rotary key. Standard
head splitting therefore needs the row on every participating rank. Keeping
attention on one rank saves roughly 17 GiB relative to TP3 at this capacity.
Moving only the vocabulary projection would not remove the duplicate KV.

A separate offline graph experiment with two tensor ranks assigned 256
whole experts to each rank in place of width slicing. Both graphs declared
the full 3,072 by 1,536 gate/up multiply. This still splits attention.
The initial XTX graph lacked dfly_sel. Adding libr4d r4d_dfly.hip to the
gfx1100 plugin and registering dfly_sel left only all_gather and all_reduce
unresolved on device in the offline graph. Collectives require a live
topology. This is neither a device result nor a measured
alternative to the four-card layout. Keeping attention local while splitting
only the dense layers would require a different graph and extra transfers.

## Choosing the draft depth

With 1,024-row prompt chunks at 1M, fixed depths two, three and four
decoded at 47.83, 48.44 and 48.15 tokens/s. They accepted 148 of 468,
156 of 678 and 159 of 892 proposals. Each passed the same 20 short
answers and tool call. At 917,504 positions adaptive depth seven with
coupling accepted 166 of 835 proposals at 48.12 tokens/s. All three
helpers logged direct calls at three, five and eight rows in that arm.
Coupling and adaptive verification can change the output even at a
fixed seed. The small throughput differences do not establish a winner.

The 512-row depth-two trial at 1M left 3,052 whole experts on the R9700,
6,778 on each XTX and 4,352 on the 6900 XT. The remaining 32 are swap
slots (111.375 MiB in RAM). The smaller batch reduces the prompt median
from 984 to 763 tokens/s. In return the planner projects no further
expert spill at full KV occupancy. The 1,024-row arm projects another
248 experts in host memory. Host KV remained disabled.

## Cold retrieval at the limit

[Capacity samples](capacity.tsv) cover one cold service per layout.
Both returned LEMON-7193 from near the beginning of the prompt, with
1,048,570 uncached input tokens and six output tokens. The single engine
with three helpers used two draft tokens and 512-row chunks. It reached
first token in 1,579 seconds versus 2,836 for TP3 with no drafting and
256-row chunks. The final five token intervals are too few to estimate
sustained decode throughput. This is a comparison of complete settings.

Sampled available RAM stayed at or above 114 GiB on the helper run.
The VRAM columns subtract sampled driver usage from physical totals.
Minimum sampled free space on the R9700 was only 204 MiB. Neither run
showed system swap writes or process swap. Repeat cold starts and a
long generation near capacity are still needed before release use.

## Worker kernel comparison

Under the same instrumented worker, prequeue off, the mean single-row
gate/up and down times in microseconds per active call were as follows.
These include idle routes in an active batch. Worker workloads differ.

| Device | Grouped gate/up | Direct gate/up | Grouped down | Direct down |
|---|---:|---:|---:|---:|
| XTX A | 256.3 | 94.9 | 149.7 | 66.8 |
| XTX B | 254.2 | 95.3 | 148.6 | 67.3 |
| 6900 XT | 312.2 | 41.3 | 243.4 | 32.5 |

In operations.tsv the original worker rows use layout helpers and the
replacement rows use direct. Larger prompt batches keep the grouped path.

## Time spent proposing and verifying

[Pass timing](passes.tsv) excludes startup and the 51-token prompt.
With two draft tokens, 1,024-row chunks and 1M capacity, the 128-token
answer required 75 proposal passes (median 4.47 ms) and 74 verification
passes (median 40.40 ms). The extra proposal was at the end of the run.
The service accepted 53 of 148 proposals. Proposing accounted for 335 of
3,308 ms of profiled pass time. Halving this alone could save about 5%
of elapsed time before allowing for extra card communication.

[Engine operations](draft-operations.tsv) subtract the cumulative dump
at step 34 from step 88. This gives 54 verification steps with their
associated proposals. The largest groups were mailbox combine and wait
(345 ms), attention gate (178 ms) and attention output projection (177 ms).
The profile changes scheduling. Keep its rates separate from unprofiled runs.

## Held-out code prompt

With drafting disabled, 1,024-row chunks and a different prompt from the
one used for placement, the three helpers reached 36.93 decode and 859.34
prompt tokens/s. TP3 reached 32.93 and 637.41. The code workload measures
throughput only. It does not execute or grade the generated answers.

## Whole experts in the TP engine

A separate private prototype assigns 136, 136 and 240 of the 512 experts
per layer to the XTXs and R9700, respectively, before removing the routes
assigned to the 6900 XT. Only that last card uses a separate helper and
native prequeue. The XTXs run the same direct multiply with the offset
lookup bounded to 136 local experts. A scalar comparison passed on both.
With the original attention split, the three ranks each reserved 8.47 GiB
for KV. The control left 30.49 GiB of expert weights in RAM across ranks
and decoded at 8.73 tokens/s. The front's summary shows only the fullest
rank. The per-rank weight totals give the combined spill.

## Concentrating attention on the R9700

The lab graph used an explicit architecture override. Both XTXs declare
empty paged groups and contribute zeros to the attention reduction. The
R9700 supplies all 32 sparse heads and 64 sliding heads. Only the dense
and shared FFN widths are split evenly. Each rank still has its own
Engram history. Per XTX the live KV allocation was 12,296 bytes and the
planner reserved 1 MiB. The R9700 allocation was 9,096,377,096 bytes.
No private configuration is supported by a released architecture plugin.

The initial whole-expert split failed the R9700 expert floor. Assigning
204 experts per XTX and 104 to the R9700 brought total host weights to
13.09 GiB. With the R9700 last, a short decode succeeded at 8.64 tokens/s
but the next prompt failed to checkpoint. The scheduler uses rank zero's
list of sliding-window pages. It supplied no pages for the 33 required
by the last rank. This order is unsuitable for serving.

The single-KV-TP3 profile in operations.tsv uses that order for short
decode only. Across 118 steps, each XTX spent 82–83 ms per step inside
84 all-reduces, including waiting for other ranks, and 21–23 ms in
mailbox addition. The two expert multiplies took about 5 ms per step.
The R9700 spent 43 ms in reductions and 38 ms in mailbox addition.
Peer access was off, with pinned RAM for collectives. The figures do
not isolate bus transfer time. They include cross-rank imbalance.

This tests whole experts inside each dense rank and one dedicated 6900
XT helper. The runtime requires distinct engine and helper cards. Giving
the XTXs both roles with separate processes would require shared budget
accounting and scheduling. Even before dense work, the three dedicated
helpers held only 60.87 GiB out of 71.35 GiB. If the engine owns no routed
experts, a helper must also service misses from RAM or use the R9700.

Putting the R9700 first, with 104 experts per layer and 204 per XTX
before helper assignment, restored checkpoint saves on the three prompt
trials. At a configured 1M, the median short decode rate was 10.73
tokens/s and the prompt rate was 171.64 tokens/s. Both this arm and
the original split-cache control passed 20 short answers and one tool
call. Neither hybrid received a full-length run. Their host pools
reduced minimum available RAM to about 58 GiB. Keep the one-engine,
three-dedicated-helper layout for subsequent work.

## Saved launcher check

A fresh start of the saved 512-row helper layout on the held-out code
prompt reached a median 64.13 decode and 664.87 prompt tokens/s. It
accepted 209 of 350 proposals, passed the 20 short answers and tool
exchange and showed no swap writes. This is a workload-specific result.
The same settings on the writing prompt accepted 152 of 462 proposals
and decoded at 48.61 tokens/s.
