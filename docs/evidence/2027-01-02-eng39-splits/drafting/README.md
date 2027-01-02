# Hy4.1 drafting with split attention

Follow-up to the [draft-off trials](../README.md) for
[ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md).
These are private screening results. The production defaults are unchanged.

## Method

After owner clearance the fresh AQL exchange test passed 44 cases
on each of the three tensor ranks. Each run started a new engine
with the same binaries, the stock two-token drafter and one active
draft lane. The R9700 owned draft attention, the two XTXs split the
feed-forward and vocabulary projections, and the RX 6900 XT held
112 experts per MoE layer. The XTXs ran with a 2,750 MHz limit and
zero voltage offset. Power readback was checked before, during and
after each run.

All runs used a shared 1,048,576-position INT8 GPU KV pool, Engram
in RAM and eight slots. Follow the [parent method](../README.md)
with eight serial 2,048-token and four concurrent 8,186-token
retrievals before timing. The prompts do not fill the pool.
The host KV overlap target was 4,096 MiB. Seeding df176 with the
previously measured 19,470 MiB host pool led the planner to request
21,013 MiB per rank and admit 3,792 MiB of host KV. Treat that start
as diagnostic. Use df176b, which restores the 17,927 MiB starting
input and full overlap tier, for comparisons.

* [Scores](scores.tsv) gives the settings, measured capacity and
  median rates of three groups per cell. Timings include the prompt.
* [Groups](groups.tsv) reports generation and draft counters. Use
  [draft_report.py](../../../../tools/lab/hy41/draft_report.py)
  with `--first-single-trial 10` on each archived rates directory.
  Per-client generation excludes first-token time. Step time pools
  engine decode nanoseconds over decode steps. A group may propose
  when down to its last client. Percentages based on those few
  proposals do not describe steady four- or eight-client decoding.
  Reference matches count exact 128-token output text digests at
  the same trial and client position as dfbase.
* [Rates](rates.tsv) holds all timing groups and rank counters.
  Stream bytes estimate demand from nonresident routes. They do
  not measure PCIe traffic. [Answers](answers.tsv) records every
  short-answer check and its highest scoring first token.
* [Manifest](manifest.json) records the runtime and SHA-256 digests.
  The grouped digest covers all 54 before, after and JSON files in
  a rates folder as sorted checksum lines with two spaces between
  the digest and basename and one newline per file.

## Comparisons

The first control dfbase partitions 512 experts as 168/172/172
and places 20/46/46 on the fourth device. Other arms use 176/168/168.
The projection comparisons use cold counts 18/47/47. P8 and P16
move eight and sixteen sliding gate and output heads to each peer,
respectively. For the full sliding comparison, shifting two more cold
experts from each XTX to the fourth device (14/49/49) leaves 4,879
required XTX pins per peer. Both peers met that floor on S8 with
31 slots to spare. The long-history pool stays on the R9700.

A separate low-priority single-process CPU test was reported during
04:38–04:47 UTC. Exclude dfp16 and df176b from timing decisions.
It also overlapped dfp8 startup. The first retrieval of that arm
started after 04:47:33 UTC and timed groups began after 04:48 UTC.
The earlier df176 and df176b starts returned the same text and
proposal counts for all three single-client trials despite different
rates. Do not attribute their differences solely to host KV sizing.

The [traffic table](traffic.tsv) pools missed routes as a percentage
of all routes over three writing trials. Rank 0 is the R9700. Ranks
1 and 2 are the XTXs combined. Byte columns show medians per client
group in MiB. Promotions and rank-zero reduction calls are totals.
An expert absent from the local rank may already be on the fourth
device. Its bytes contribute to estimated nonresident demand even
when the XTX upload counters are zero.

## Results

Aggregate tokens per second at 1 / 4 / 8 clients. Acceptance is pooled
over the three single-client writing prompts. Each line represents
one fresh start. The two earlier, overlapping timings and the short
host tier are included only in the raw tables.

| Layout | Writing | Prefill | Accepted | Short checks |
|---|---|---|---|---|
| Original control (dfbase) | 52.43 / 126.00 / 203.97 | 1604 / 1684 / 1691 | 164/434 | 19/20 |
| Projection control (df176r) | 49.99 / 125.41 / 202.08 | 1423 / 1615 / 1691 | 160/442 | 19/20 |
| P8 (dfp8) | 50.93 / 126.32 / 198.93 | 1349 / 1484 / 1552 | 162/440 | 20/20 |
| P16 (dfp16r) | 54.12 / 124.90 / 194.20 | 1305 / 1382 / 1395 | 165/436 | 20/20 |
| Sliding control (dfsbase) | 49.86 / 125.57 / 196.83 | 1342 / 1563 / 1678 | 158/450 | 19/20 |
| S8 (dfs8) | 51.10 / 125.14 / 191.65 | 1412 / 1532 / 1612 | 164/434 | 20/20 |

## Decision

Keep the original attention ownership for mixed loads. P16 was the
fastest stock split tested here at one client. Against its matched
control it held 385 more experts on the R9700. Median uploads there
fell from 223 to 80 MiB per single-client writing group. Mean decode
step time fell from 33.96 to 31.77 ms and acceptance rose from 36.2%
to 37.8%. P16 gained 8.3% on one writer but lost 3.9% on eight
writers and 17.5% on eight-client prefill. Against the original
control, the one-writer gain was 3.2%. Neither smaller split recovered
the original eight-client generation speed. The fastest single-client
result still trails the earlier [DBlaze screen](../../2027-01-02-hy41-drafting/README.md)
at 59.53 tokens/s. That used a separate draft model.

All nine starts ended cleanly with matching power readbacks and no
reported GPU fault. All 108 uncached retrievals passed. The first
token matched across arms for all 20 short prompts. Of 180 answers,
175 passed. All five misses were the same extra character on the
Python slice, returning `lueb` for `lue`. They occurred on the
unsplit controls. That result disqualifies those starts for promotion.

[Replay comparisons](replays.tsv) use the same prompt, client index
and trial across fresh starts. The P16 pair and the two full-tier
projection controls each reproduced all three single-client writing
outputs. Across 36 concurrent outputs per comparison only one P16
output and no projection control output reproduced exactly. The
earlier stock2 and dfbase controls showed the same single-client
agreement and no concurrent matches. Output digests alone cannot
distinguish harmless continuation changes from incorrect execution.

No split meets the performance and correctness criteria for release.
Keep the 100 token/s single-writer and 2,000 token/s prefill targets
open. Before qualifying a candidate, isolate the first divergent
token with identical batch ordering and a draft-off comparison,
then repeat clean starts and test full occupancy and recovery.
