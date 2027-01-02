# Hy4.1 on four devices with the DBlaze draft head

[ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md)
lab measurements, 2 January 2027. No release, installed weights or
production layout changed. The grouped prompt kernel and modified
FP16 path from the [GPU faults](../../2027-01-01-hy41-fault-window/README.md)
remain excluded.

## Controls

Use the [original DBlaze protocol](../dblaze/README.md). Each arm starts
a fresh copy of the same engine, architecture and DBlaze V3 conversion.
The R9700 owns attention and the shared 1,048,576-position INT8 pool.
The two XTXs split the draft feed-forward and vocabulary work. Engram
stays in pinned RAM with a separate 4 GiB host KV overlap tier. Expert
widths are 168/172/172 with cold banks of 20/46/46 on the RX 6900 XT.
Keep the XTX limit at 2,750 MHz with zero voltage offset. Check settings
and restoration each time. Draft depth is two, gated to one active
lane. Multi-client groups can draft at the tail.

Each start checks eight uncached serial keys at 2,048 tokens and four
concurrent keys at 8,186 tokens, then 20 short answers. Rates are median
aggregate tokens/s over three uncached groups. Writing counts 128 output
tokens per client over wall time including prompt processing. Prefill
counts 1,478 prompt tokens per client to first token. These trials reserve
the full KV pool. They do not measure a million-token prompt.

## Standalone checks

[Code and replication steps](../../../../tools/lab/hy41/xtx/README.md).
On each XTX, compare every BF16 output after
five warmups and 40 timed launches on deterministic synthetic inputs.
The [kernel timings](standalone.tsv) are device-event means in
microseconds. They are paired within each run, outside the serving profile.
They cannot be subtracted directly from a serving step.

An initial head build gave four differing outputs on the first XTX.
Using the same floating point contraction setting as libr3d removed
the discrepancy. Exclude that first binary. The direct two-row
implementation was slower than stock on both cards. Representing the
weights as power-of-two scaled halves helped a little. Reading a full
128-byte group across adjacent lanes and transposing in local memory
cut the call from 1,655 to 993 and 1,614 to 1,007 microseconds.
The original bias comparison in that file used libr3d, which also
uses matrix instructions. It was the wrong reference for the serving
layout. Its zero differences do not establish equivalence with the
active Engram kernel.

The rank receipts showed eight fewer libgeneric bands on each XTX
when the trial replaced all Engram bias sizes. [Comparing directly
against libgeneric](engram.tsv) revealed 3,140 differing BF16 results
in the matrix version. The retained lab version processes each output
in ascending K order with FP32 fused multiply-add, matching libgeneric.
It loads 32 columns cooperatively and computes up to four rows per lane.
This version matched every result at 1/2/3/4/5/8/9/16 rows, both output
widths and both XTXs. These tests compare deterministic samples.
They do not prove equivalence for every input.

The expert path passed gather, overflow, inverse and 1,000 changing
pressure batches for each of the three sending ranks before serving.
It alternates two independent 256-route buffers instead of copying,
computing and returning up to 1,024 routes in one stream. The weights
are already resident. The transferred data are activations and results.
Decode prequeue and the single-rank restriction on next-layer weight
prefetch remain unchanged.

## Service results

The [individual groups](rates.tsv) include token and traffic counters.
[Scores](scores.tsv) includes placement readback, startup markers and
the final cumulative service sample on each rank. [Draft statistics](groups.tsv)
separate wall throughput from per-client output rates and engine step
time. [Replies](replays.tsv) compare text hashes at the same client and
prompt position. [Short checks](answers.tsv) include the first token.
[Traffic](traffic.tsv) counts engine movements. Stream bytes estimate
demand. They do not measure physical link bandwidth.

| Arm | Writing 1 / 4 / 8 | Prefill 1 / 4 / 8 | Single step ms | Accepted | Short checks |
|---|---|---|---:|---:|---:|
| Fresh control (dfdbkbase) | 58.34 / 126.59 / 203.97 | 1594 / 1679 / 1687 | 31.82 | 182/398 | 19/20 |
| Scaled draft head and compact bias (dfdbks1) | 54.68 / 128.00 / 205.97 | 1602 / 1681 / 1688 | 31.04 | 171/420 | 20/20 |
| Tiled head alone (dfdbkhead) | 58.78 / 126.34 / 203.63 | 1606 / 1680 / 1693 | 31.51 | 182/398 | 19/20 |
| Tiled head and pipelined expert transfers (dfdbkpipe) | 58.79 / 125.20 / 201.82 | 1600 / 1682 / 1690 | 31.63 | 182/398 | 19/20 |
| Tiled head and compact bias (dfdbkboth) | 54.90 / 128.11 / 205.24 | 1613 / 1681 / 1691 | 30.99 | 171/420 | 20/20 |
| Restrict compact bias to 4–16 rows (dfdbkmulti) | 54.66 / 127.64 / 206.07 | 1620 / 1681 / 1689 | 31.03 | 171/420 | 20/20 |
| Stock size ranges with matrix bias (dfdbkalign) | 57.90 / 127.92 / 206.34 | 1627 / 1703 / 1709 | 31.06 | 178/408 | 20/20 |
| Ordered bias and tiled head (dfdbkorder) | 59.78 / 127.63 / 205.59 | 1601 / 1682 / 1688 | 31.03 | 182/398 | 19/20 |
| Ordered bias, tiled head and pipeline (dfdbkfinal) | 59.86 / 127.78 / 204.50 | 1613 / 1682 / 1690 | 30.99 | 182/398 | 19/20 |

## How the changes behaved

The tiled vocabulary kernel alone reduced mean decode time by 0.31 ms
and reproduced all three single-writer texts. The first two arms applying the
matrix bias tile down to one row each produced the same three changed
texts. The tiled version cut 0.83 ms per step versus control but needed
209 steps instead of 198. Acceptance fell from 45.73% to 40.71%.
A shorter step by itself did not improve single-stream throughput.

Compare the same tiled head with and without the pipeline. At the
[512-call sample](waits.tsv), the route counts matched exactly for
each owner. Mean waits fell from 425/507/473 to 350/307/297 microseconds.
Those ranks work in parallel, so the savings cannot be summed as wall
time. Median prefill moved by less than 0.4% at every concurrency and
eight-client writing fell 0.9%. Keep the single prompt stream.
The log samples are cumulative and cover only calls made before the
respective sample. They are not complete request timings.

The [manifest](manifest.json) identifies the base revision, private
artifacts, per-start model, settings and kernel receipts. The lab build
now clears the compiler's SDK search directory. The early trial plugins
used the compiler default. The input weights, KV allocation and clock
policy were unchanged.

## Limits and next measurement

Using ordered bias and the tiled head with the original expert queue
restored the three single-writer texts and their accepted counts. Its
median rose 2.47% over the fresh control, from 58.34 to 59.78. Pooling
384 output tokens over the three wall times gives 56.45 and 57.77.
The post-first-token median rose from 61.39 to 62.99. At the measured
31.034 ms per decode step, three tokens on every step would yield
96.7 tokens/s before input and scheduler overhead. The actual three
samples produced 381 tokens after the first tokens in 198 decode steps.

With ordered bias, the two-stream expert trial reduced aggregate
wait time over 512 calls at the same route counts by 26%, 39% and
31% on the three senders. A faster expert exchange can only help
while the receiving rank is on the critical path.

Treat all rates as screening results. One start per variant and
three groups per cell cannot resolve small differences between starts.
Single-writer replays do not establish multi-client equivalence.
Even the two unchanged controls from the earlier and present runs
agreed on just 2/12 and 0/24 concurrent texts respectively.

## Decision

Keep the ordered Engram tile and the paired tiled head as the next
lab control. Leave the pipeline optional. With all three, the median
single-client rate was 59.86 tokens/s including prompt work and 63.10
after the first token. Its 0.08 token/s advantage over the same kernels
with one prompt stream is too small to establish a benefit. The highest
eight-client prefill, 1,709 tokens/s, used the discarded matrix variant.
Neither the 100 single-stream nor the 2,000 prefill target was met.
Profile long-prompt device time separately before changing expert
placement again. More draft acceptance alone cannot close the gap at
the observed step cost.

All nine starts passed the 108 retrieval checks, shut down cleanly and
restored power. No GPU fault was observed. The original and both ordered
variants still returned `lueb` for the Python slice expecting `lue`.
Do not qualify a production change from these results.
