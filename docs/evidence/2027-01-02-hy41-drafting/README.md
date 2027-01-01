# Hy4.1 single-stream drafting on the four-device engine

[ENG39](../../planning/active/tuning-radiance-engine/ENG39.md), 2 January 2027.
Private hardware trials on the corrected signed I4 expert packing and
the packed BF16 prompt path. No release, installation or production
layout changed. The earlier [draft comparison](../2026-12-31-hy41-accept/README.md)
predates the packing fix.

## What was held fixed

The same engine and libraries from [the portable trial](../../../tools/lab/hy41/README.md)
serve every arm. The R9700 owns attention and one 1,048,576-position
INT8 KV pool. Engram is in pinned host RAM, host KV uses 4 GiB in
overlap mode. The XTX pair splits the draft feed-forward and output
projections. Both XTX clock ceilings read 2,750 MHz at zero voltage
offset. Each launch checked the power receipt and the prior limits
on exit. The RX 6900 XT runs whole experts from all three owners,
20/46/46 per layer. The attention owner pins 80 per layer. Each XTX
pins its 126 remaining experts per layer. The [resident counts](memory.tsv)
can exceed the pinned counts. Draft weights use space that otherwise
holds extra experts.

Each start checked eight uncached 8,192-token retrievals and four
concurrent 32,762-token retrievals for exact, case-sensitive copies.
The pool was allocated at full size. These requests did not fill it.
The four-device GPU faults [remain unexplained](../2027-01-01-hy41-fault-window/README.md).
Neither the withdrawn grouped kernel nor the normalized FP16 experiment
was used.

## How to read the results

* [Steps](steps.tsv) uses the three rotated trials of each
  [workload](../../../tools/lab/hy41/draft_workload.py). Temperature
  zero, thinking off, up to 128 tokens. Report median decode throughput
  after the first token. Pool acceptance and step counts over the three
  trials. Use `draft_report.py --workloads` on the result folders.
* [Groups](groups.tsv) counts input tokens through the first reply or
  output tokens over end-to-end wall time, aggregated across clients.
  Medians of three simultaneous groups. Single-client writing uses
  trials 10 to 12 to avoid a prefix hit on the earlier workload.
  Other groups use trials 0 to 2. Drafting is gated to one active
  decoding sequence. A group can still propose while one client remains.
* [Checks](checks.tsv) pools 24,226 uncached input tokens over three
  prompts using the engine prompt times. It compares 20 known answers,
  40 short prefixes and the digests of the 12 longer outputs against
  the no-draft arm. Different completions warrant review. They do
  not by themselves establish a wrong answer.

## Draft depth

The no-draft reference (`ref0`), stock depth two (`stock2`), DBlaze
V3 depth two (`db2`) and stock depth seven (`stock7`) ran with four
all-reduce blocks. V3 used an independent copy of the model. The
converter checked 117 draft planes against Tencent, changed 99 and
verified all 117 on readback. The serving process opened the private
copy. Other weights and the installed model remained unchanged.

| Draft | Writing | Maths | Python | Verbatim copying | Writing acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 41.92 | 42.06 | 41.92 | 41.22 | n/a |
| Stock, two | 53.36 | 75.24 | 72.83 | 91.53 | 36.82% |
| DBlaze, two | 57.84 | 73.83 | 74.27 | 91.71 | 42.27% |
| Stock, seven | 45.46 | 77.35 | 67.64 | 159.02 | 13.92% |

The two-token stock drafter averaged 1.732 output tokens per writing
step in 32.495 ms. DBlaze advanced 1.841 in 32.551 ms. Stock at
seven advanced 1.974 in 43.813 ms. Only copying passed 100 tokens/s.
All four arms answered the same Python slice incorrectly. All 40 short
continuations matched the reference. Nine longer continuations changed
at depth two and eight changed at depth seven. All copy texts matched.

An extra traffic sampler after all 18 rate measurements in the seven-token
run failed at its client barrier. It omitted the generation mode argument.
The server shut down normally. Exclude that traffic sample. Subsequent
samples use the corrected client call.

## Where time went

[Device timing](operators.tsv) came from a separate 384-token writing
request on DBlaze at depth two and four blocks with `profile-ops: true`.
Subtract the first cumulative dump inside that request from the last
using `profile_report.py --steady` on the log from request start. This
excludes prompt evaluation. The 8,159 gate/up calls per rank represent
199 trunk steps across 41 expert layers. There were 18,716 all-reduces
per rank, including proposer work. Enabling operator timing adds barriers
and disables recorded passes. Do not use its throughput for comparison.

| Rank | All-reduce ms | All-gather ms | Expert gate/up ms | Expert down ms |
| --- | ---: | ---: | ---: | ---: |
| R9700 | 1425 | 312 | 717 | 398 |
| First XTX | 4390 | 8 | 653 | 396 |
| Second XTX | 4419 | 7 | 627 | 389 |

Collectives include time waiting on peers. Rank times overlap. The two
XTXs finish local attention work early because only the R9700 owns KV.
On that card the FP8 attention gate and output projections alone took
655 and 662 ms. In 30 wide and 11 narrow layers these read about
3.57 GB of weight codes per step, excluding scales. The 6900 XT runs
expert work outside the three-rank collective. Its queue counters are
reported by the plugin separately.

## Expert traffic

Each owner used one prequeued stream, tile width four, with local
expert compute during the fourth card's work and pre-summed BF16
returns. [Periodic queue counters](queues.tsv) show the last complete
sample per owner in each run. They cover mixed activity from startup,
including retrievals. For example, at two blocks the XTXs sent 166,390
and 162,957 routes to the fourth card. They received 130,011 and
127,429 rows, a combined 22% fewer rows than one per route. The two
owners waited an average of 9.27 and 8.86 microseconds per join.
The counters update periodically, so totals end at different calls.

[Decode samples](transfers.tsv) cover at least 32 consecutive steps
with constant concurrency and no prefill. Use `decode_transfer.py`
then `traffic.py` on each before/after pair. All-reduce bytes are the
logical payload per rank. Stream bytes estimate nonresident demand.
Neither is a measurement of physical link traffic. At two blocks both
XTXs reported 100% resident routes with no expert uploads at all three
loads. The R9700 continued to promote and evict experts as heat changed.
The cold banks stayed fixed. We left paired queues, predictive prefetch
and rolling staging disabled after [the transfer trials](../2026-12-31-hy41-transfer/README.md).
A full-cache run is still needed to assess pressure on the R9700.

## What a faster decode path must change

On this workload a proposal depth of two sets a ceiling of three
tokens per step. Even perfect acceptance at the measured 32.551 ms
would yield about 92 tokens/s. At the observed 1.841 tokens per step,
100 tokens/s requires at most 18.41 ms per step before other overheads.
The draft-off path advances one token per step in about 24 ms.
Changing proposal quality alone at this depth cannot close the gap.

The trunk has 42 attention and 42 feed-forward reductions per step.
For attention, the two non-owning ranks explicitly fill their outputs
with zeros. All three ranks still reduce the result. Test a broadcast
from the attention owner on those boundaries only, retaining full
reductions for distributed experts and feed-forward projections. The
broadcast still needs peer synchronization. Compare device output and
end-to-end time with the current exact exchange. Also measure a split
of the two large attention projections without replicating KV. The
profile above does not establish the speedup of either change.

## Exact exchange sweep

With DBlaze at depth two we varied only the requested all-reduce
block count. Each point used 256 threads, four pieces above the
piece floor, fused duplex exchange and one write per reduced shard.
The runtime setting was read back in the two and eight block trials.

| Blocks | Arm | Writing tokens/s after first | Mean writing step ms | Long input tokens/s |
| ---: | --- | ---: | ---: | ---: |
| 2 | dbn2d2 | 57.65 | 32.637 | 1,588 |
| 4 | db2 | 57.84 | 32.551 | 1,598 |
| 8 | dbn8d2 | 57.86 | 32.551 | 1,589 |

All 12 DBlaze workload output digests matched across the sweep. Five
of those matched the stock drafter at the same depth. Treat the
different drafting results as experimental until longer continuations
are checked. The timing spread gives no reason to change the four-block
setting. The targets of 100 writing tokens/s and over 2,000 uncached
input tokens/s remain open.

Both two- and eight-block samples showed 94 reductions per rank per
single-client decode step and about 84 at four and eight clients.
The four-client eight-block sample includes one extra call on the
owner across 33 steps. Treat snapshots as live counters. The two
XTXs reported no uploads and no nonresident routes in either sweep.

### End-to-end writing and uncached prefill

Aggregate tokens/s from [the groups](groups.tsv). Each cell reports
writing followed by prefill. The same four-block setting applies
to the first four rows.

| Draft | 1 client | 4 clients | 8 clients |
| --- | ---: | ---: | ---: |
| Off | 40.99 / 1,586 | 127.96 / 1,685 | 205.21 / 1,693 |
| Stock, two | 53.34 / 1,599 | 127.42 / 1,682 | 203.97 / 1,687 |
| DBlaze, two | 59.53 / 1,605 | 126.82 / 1,681 | 204.27 / 1,688 |
| Stock, seven | 42.76 / 1,596 | 126.96 / 1,678 | 203.08 / 1,686 |
| DBlaze, two, two blocks | 59.48 / 1,600 | 127.22 / 1,669 | 204.11 / 1,674 |
| DBlaze, two, eight blocks | 59.54 / 1,592 | 127.19 / 1,667 | 203.14 / 1,675 |

No GPU faults occurred during these comparisons. The serving processes
exited cleanly and restored the preceding power settings. The private
conversion and raw traces remain outside the repository.
