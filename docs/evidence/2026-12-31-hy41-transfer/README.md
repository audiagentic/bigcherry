# Hy4.1-Flash expert transfers, rolling prefill and verification (ENG37, HY01)

Private lab results only. Keep the 1M layout unchanged. For throughput
at four and eight clients favour one prequeued channel per owner with
pre-summed returns, each XTX's hot experts pinned, and no background
heat swaps on the XTXs. The `fixed` trial leaves 1,354 MiB free on
the 6900 XT. `maxfixed` uses almost all of it for little extra throughput.
The front budgets only three TP devices and this private runtime
bypasses the release floor check. Reserve all four GPUs. No installed
configuration or release changed.

See the [build and test procedure](../../../tools/lab/hy41/README.md#xtx-residency-and-transfer-trials).
These tests use the full KV allocation with short and medium prompts.
They do not establish performance or answer quality at one million
occupied tokens. The R9700 can borrow unused KV memory for experts.
The workload can shift as that memory returns to KV.

## Results

Median group throughput in output tokens/s, including prefill.

| Policy | Write 1 | Write 4 | Write 8 | Fixed 1 | Fixed 4 | Fixed 8 |
|---|---:|---:|---:|---:|---:|---:|
| `control` | 35.78 | 111.14 | 184.95 | 35.14 | 87.43 | 120.83 |
| `baseline` | 35.70 | 110.54 | 185.28 | 33.00 | 88.01 | 120.60 |
| `xtx` | 36.02 | 112.13 | 185.88 | 35.11 | 87.60 | 120.17 |
| `pinned` | 37.78 | 114.03 | 187.17 | 35.56 | 87.92 | 119.84 |
| `stage` | 38.16 | 114.35 | 181.99 | 33.54 | 79.10 | 106.77 |
| `max` | 38.24 | 114.50 | 187.72 | 35.67 | 87.89 | 119.40 |
| `fixed` | 37.84 | 114.05 | 188.02 | 35.77 | 88.31 | 119.94 |
| `independent` | 36.80 | 95.90 | 156.12 | 33.67 | 73.77 | 100.31 |
| `predict` | 37.80 | 114.39 | 187.80 | 35.66 | 88.30 | 119.88 |
| `maxfixed` | 38.12 | 114.32 | 188.08 | 35.83 | 88.31 | 119.64 |
| `paired` | 35.78 | 101.80 | 174.40 | 31.90 | 80.22 | 110.76 |
| `draft2` | 47.71 | 65.17 | 54.05 | 64.50 | 86.58 | 80.70 |
| `selective` | 37.77 | 114.25 | 186.59 | 35.21 | 85.59 | 115.45 |
| `first` | 37.74 | 114.31 | 187.35 | 35.60 | 88.08 | 119.52 |
| `second` | 38.08 | 114.29 | 187.34 | 35.73 | 88.25 | 119.70 |
| `secondctrl` | 38.09 | 114.21 | 187.99 | 35.80 | 88.26 | 120.28 |
| `verify` | 47.89 | 70.77 | 58.75 | 64.23 | 91.07 | 86.04 |

## What the placement changes

The default 6900 XT spread bank holds 32 experts per layer from
each owner and activates a minimum of 24 from each. `xtx` holds
36 from each XTX, all active. `pinned` also requires each XTX to
keep the complementary 136 local experts per layer in VRAM.
The fixed variant still observes routing and releases arena loans.
It skips step-driven swaps and fills on those XTXs. The R9700
retains the live heat mover. The `max` variants expand the R9700
bank from 32 slots to 40, all active, for 112 copies across each
of 41 layers. This leaves only about 214 MiB free on the 6900 XT.

| Policy | XTX 0 H2D GiB | XTX 1 H2D GiB | Combined D2H GiB |
|---|---:|---:|---:|
| baseline | 22.66 | 23.71 | 29.59 |
| xtx | 21.37 | 22.30 | 26.56 |
| pinned | 8.73 | 8.61 | 1.71 |
| fixed | 1.74 | 1.74 | 0.00 |
| maxfixed | 1.74 | 1.74 | 0.00 |

These are shutdown counters for the whole benchmark. `fixed` cut
explicit H2D on the two XTXs by 92.5%. In the sampled eight-client
decode interval, baseline XTX misses represented 22.2 MiB per
step combined. With fixed placement both XTXs had zero misses and
zero explicit H2D in all three decode intervals. The full fixed-output
eight-client groups still incurred 14.0 GiB of estimated nonresident
demand per group across both XTXs, mostly during prompt processing.
Direct access to host weights remains available. The improvement
in explicit transfers did not produce a corresponding gain in speed.

At eight clients `maxfixed` gained about 1.6% in writing against the
previous 185.17 tokens/s. It lost about 1% in transcription. Its last
periodic channel reports total 494,368 fourth-card routes versus
243,072 on the repeat baseline. `independent` splits each channel
over two streams. `paired` synchronizes them with graph dependencies.
At the early sample, rank 1 waited 118.3 and 110.1 microseconds per
join respectively against 7.6 on `pinned`. Both reduced throughput.

## Prediction and I/O

All ranks in `predict` linked 40 adjacent routed pairs and opened
the predictor. Of [checked predictions](prediction.tsv), 637 of
1,550 were subsequently routed on the R9700. The two XTXs had no hits
in 3,071 checks. Leave next-layer prediction off for this layout.
The model's trained heat order ranks experts within each owner.
It does not repartition all 512 experts by measured device cost.

[Link ceilings](links.tsv) use the narrowest negotiated hop from
each GPU to the host, sampled during serving. They include 128/130
line encoding and exclude packet overhead and contention. For example,
two new 3.48 MiB experts on each of 41 layers at 38 tokens/s would
need 10.6 GiB/s on one owner. The R9700 path tops out at 7.34 GiB/s
before protocol overhead. This example is a bandwidth budget. It
does not measure saturation on any of the runs.

## Keeping the first routed layers resident

The optional final number on the pinned policy defaults to zero.
This test kept decode offload unchanged so the same cold copies
remain eligible on the fourth GPU. Each initial layer must have all
512 expert units resident across its three TP owners. The placement
check examines each unit and refuses a partial pin. A layer visits
only the router's selected experts for each token.

| Initial layers | Copies per XTX per layer | Pinned expert units on R9700 / each XTX | First token ms at 1 / 4 / 8 clients |
|---|---:|---:|---:|
| 0 (`pinned`) | 36 | 0 / 5,576 | 352 / 593 / 1,029 |
| 1 (`first`) | 36 | 168 / 5,612 | 353 / 796 / 1,026 |
| 0 (`secondctrl`) | 38 | 0 / 5,494 | 353 / 805 / 1,019 |
| 2 (`second`) | 38 | 336 / 5,570 | 351 / 800 / 1,024 |

The second pair uses more fourth-card capacity so that all the
additional XTX pins fit. Compare only within a pair. Neither pair
shows a consistent time-to-first-token improvement. These are
synchronized arrivals to a loaded model. Staggered arrivals while
another batch is running have not been measured.

## Rolling prefill

The engine stages experts as a batch advances through layers. The
queue releases copies a bounded number of layers ahead. On reuse of
a buffer span the DMA engine waits for the final reader. The original
host weights stay intact. All sessions in that batch share the
resident experts and the rolling window. There is no separate
per-session VRAM window. The stager can get a head start on the first
layers of a continuing prompt. The next layer's actual routes are
unknown when the copies start.

* `stage` enabled all three rings and required 38 copies per XTX per
  layer on the fourth device to fit the pins. The two XTXs staged
  442.27 GiB over the full benchmark. A total of 13,855 units did
  not fit their rings and remained available through direct reads.
  Eight-client transcription fell to 106.77 tokens/s.
* `selective` kept direct access on the R9700. Each XTX used a
  96 MiB ring and considered the twelve hottest experts below the
  pin threshold. Staging fell to 154.32 GiB combined, with no ring
  misses. Transcription recovered to 115.45 tokens/s. These two
  policies also differ in pin count and memory budget.

### Separate device timing

[Prompt timing](prefill.tsv) and [GPU waits](stalls.tsv) cover three
uncached prompts in the same order, two prose and one code sample,
24,226 tokens total. Queue timestamps were on for this comparison.
The first attempt without queue timestamps reported all zeros and
was discarded. GPU events bracket the wait on the compute stream at
the first use of a staged layer. A short wait may include event
overhead. It excludes work hidden by computation, bandwidth contention
and direct reads. The ranks run concurrently. Adding their intervals
would double count wall time.

The broad prefill probe (`profiled`) took 50.596 s and spent 203, 26
and 309 ms respectively at these waits. The twelve-expert probe
(`narrowed`) took 45.115 s. With the same 96 MiB ring, picking the
two warmest cold candidates and comparing three versus ten layers
of lead isolated the effect of earlier scheduling. The additional
lookahead did not improve elapsed time. The maximum is a scheduling
limit, not a guarantee of ten full layers in VRAM. Already resident
experts need no copy.

| Window | Combined XTX staged GiB | XTX 0 wait ms | XTX 1 wait ms | Prompt time s |
|---|---:|---:|---:|---:|
| 3 layers | 23.96 | 23.905 | 44.865 | 43.554 |
| 10 layers | 23.94 | 24.353 | 43.064 | 43.584 |

With queue profiling on and staging off, the fresh `direct` run
took 43.363 seconds, 559 prompt tokens/s. Three layers of lead
were within 0.5% of direct access and extending that lead to ten
did not produce a win. The explicit waits explain only a small
part of the broad staging slowdown. These counters cannot separate
copy traffic competing with computation from the effect of giving
up resident slots for the ring. Retain direct reads for this case.

## Drafting and batch size

Both two-token trials used the XTX pair for draft projections and
vocabulary halves, with draft attention on the R9700. Each XTX
offloaded 44 experts per layer to make room for the drafter. The
R9700 contributed 24. The XTX ranks held 295,040 bytes of KV apiece
and the R9700 held 9,228,471,680 bytes. The main KV pool therefore
stayed on one rank throughout.

The eight-row control (`draft2`) can exceed the fourth-card path's
limit while verifying even four clients. `verify` rebuilt both sides
for up to 24 rows, enough for eight clients with two proposals plus
one position each. In the eight-client decode sample this eliminated
22.2 GiB of estimated nonresident demand across the XTXs over 32
steps. Background moves still copied 954 MiB onto those cards.
Throughput improved at four and eight clients but remained well
below the depth-zero writing results. Reducing RAM misses alone
did not solve the concurrency loss.

The ordinary writing groups accepted 2,078 of 5,788 proposals on
`draft2` and 2,018 of 5,906 on `verify`. For a single writing client
the latter reached 47.89 tokens/s including prompt work and 54.81
tokens/s during decode. Keep it a single-client experiment. Its
smallest sampled 6900 XT headroom was only 188 MiB. It passed all
20 short checks but 11 of 40 short greedy continuations differed
from the previous reference. The corresponding counts were five
differences for `fixed` and one for `maxfixed`. Expert precision,
accumulation order and verification width can affect outputs.
This is not a quality qualification.

Across the 17 concurrency runs the minimum sampled available system
memory was 87.3 GiB. There were no observed host swap-outs, process
swap or OOM kills. The host did report some swap-ins. The 60.24 GiB
Engram table stayed in pinned host memory. All tests were on this
one mixed-card host.

## Measurement

The [previous best](../2026-12-31-hy41-sums/README.md) used one queue
per owner, a 24-expert floor and pre-summing across all three owners.
It reached 35.73, 110.86 and 185.17 writing tokens/s. The control here
replays that layout, including its shared heat input. Each policy gets
a fresh private engine under exclusive build and GPU leases, at stock
power. There are no external helper processes. All variants use the
same RAM conversion, pinned FP8 Engram, a single R9700 attention
owner with 1,048,576 INT8 KV positions and two XTXs. Expert ownership
is 168/172/172 per routed layer. The RX 6900 XT receives quantized
inputs and returns locally weighted sums on the engine's channels.
It owns no KV or TP rank. Large prefill continues through the three
owners, including direct access to nonresident weights.

The service ran three writing warmups, 20 short checks and 40 greedy
prompts. For each workload and client count it then ran three groups
of 128 output tokens per client, zero cached prompt tokens. First the
grammar forced a transcription, then the writing clients were free to
choose their continuations. Throughput is group tokens divided by wall
time including prompt processing. Each table entry is the median of
three groups. All 39 forced token sequences per policy match the prior
control exactly. That tests the serving path and fixed workload. It
cannot establish unconstrained numerical equivalence. Greedy changes
can alter expert traffic and the writing rates. The runs are sequential
and small differences within the trial spread need a repeat.

After a separate long prompt, one additional writing group per client
count sampled two stats snapshots at least 32 decode steps apart with
all clients running and unchanged prefill and mixed counters. Those
probes do not contribute to throughput. The first control stopped
after both timed workloads because the separate prompt used the wrong
port. The complete repeat is called `baseline`. Use that repeat for
traffic and compare both controls for timing variation.

## How to read the files

* [Rates](rates.tsv), [groups](groups.tsv), [checks](checks.tsv) and
  [greedy differences](changes.tsv) give the group medians and ranges,
  timings and digests, arm-level checks and differences from the
  previous wide queue. The single prompt rate is a diagnostic.
* [Traffic](traffic.tsv) contains counter deltas by TP rank. The
  [transfer summary](transfers.tsv) gives means per group for `c`
  (transcription) and `free` (writing). For `decode` it gives the
  interval total. Divide by the recorded steps for a per-step rate.
  H2D and D2H count explicit mover copies. Staging and prefetch bytes
  are included in H2D. Nonresident demand prices distinct observed
  nonresident units at 3,649,536 bytes each. This estimate, background
  transfers and actual PCIe traffic are different quantities. Counters
  can include work initiated before an interval.
* [Mover](mover.tsv) uses the engine's aggregate shutdown counters.
  [Features](features.tsv) records bank copies, hot pins and lanes.
  [Offload](offload.tsv) takes the last periodic sample for each
  owner and lane. Sample lengths vary. [Wait](wait.tsv) uses the
  first report at 10,239 calls per owner where available. These are
  cumulative channel samples, independent of the group boundaries.
* [Placement](placement.tsv) is the initial TP plan, including KV
  and RAM weights. [Memory](memory.tsv) uses observed serving
  headroom, process swap and changes to host counters. Sampling can
  miss brief peaks. [Manifest](manifest.json) records build inputs
  and [checksums](SHA256SUMS) cover this evidence.

## Reproduction boundary

The 23 focused Python tests and the lint checks passed. The host
order check covered the trained order, ties, a truncated file, bank
widths 36, 38 and 44, and both window lengths. The combined patches
applied to fresh core files in five configurations. The device
reference exercise passed nine cases of 1,000 changing batches for
each of the original, larger-bank and expanded-row builds. These
are channel checks with synthetic weights. The separate full-model
runs used private incremental builds and the existing matching
runtime, with a new core link or plugin per trial. No full distribution
rebuild or production qualification was attempted.

External helper IPC, process-specific helper policies and the
separate helper predictor are outside this engine path. P2P stayed
off as in the reference. The trials do not establish an optimal
schedule for all workloads. Recheck the chosen policy under long
contexts, mixed arrivals, and a larger correctness corpus before
promotion.
