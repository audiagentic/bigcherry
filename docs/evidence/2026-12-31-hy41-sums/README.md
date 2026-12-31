# Hy4.1-Flash expert returns on four GPUs (ENG37, HY01)

One process owns the three TP ranks and the RX 6900 XT. Each TP rank
can now send its least used experts to the fourth GPU. The comparison
uses one layout and changes the scheduling policy between starts.
See the [lab reproduction steps](../../../tools/lab/hy41/README.md#expert-placement-and-pre-summing).

## Rates

Median group throughput in tokens/s across three trials at each client
count, including prompt processing. Writing uses unconstrained requests.
Matched requests force identical 128-token transcriptions on every arm.
They exercise different sampling paths. Compare within each column.

| Layout | Writing 1 | Writing 4 | Writing 8 | Matched 1 | Matched 4 | Matched 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier TP3 | 36.03 | 108.62 | 179.09 | 34.83 | 88.43 | 121.77 |
| Earlier R9700 queue | 35.99 | 108.29 | 181.63 | 35.00 | 88.45 | 121.79 |
| Earlier R9700 split | 35.92 | 108.07 | 180.58 | 35.06 | 88.58 | 121.82 |
| All owners | 35.30 | 107.75 | 179.53 | 34.71 | 87.33 | 120.43 |
| All owners, sum | 35.56 | 109.13 | 180.41 | 32.64 | 87.57 | 120.44 |
| All owners, sum, split | 35.54 | 107.38 | 177.83 | 34.20 | 82.73 | 111.76 |
| All owners, sum, wider | 35.73 | 110.86 | 185.17 | 35.06 | 87.77 | 120.82 |
| All owners, sum, paired | 35.39 | 106.79 | 176.19 | 33.54 | 82.64 | 115.49 |

`spread` (all owners) uses `queue 8 96 all`. The first run, `sum`,
adds pre-summing with `queue 8 96 all+sum`. The second start was
`spread`, then `split` with `split 8 96 all+sum`, then `wide` with
`queue 24 96 all+sum`. The final start was `sync 8 96 all+sum`. The earlier R9700 rows use the fourth card
only for the R9700's routes. The earlier TP3 row uses three cards.

The [earlier drafting trials](../2026-12-31-hy41-draft-pair/README.md)
are separate system comparisons. The dedicated helper configuration
with drafting reached 44.35, 62.23 and 94.36 writing tokens/s at
1, 4 and 8 clients. The three-rank engine with two-way XTX draft
projections reached 42.19, 68.63 and 55.69. Keep the helper path
available. The new runs cannot say what a fourth card would do with
drafting enabled.

## What changed

The single-stream pair improved writing rates by 0.5–1.3% with
pre-summing on. All three trial ranges overlap. Single-client matched
throughput went down. Treat these as small, workload-dependent changes,
not an overall speedup. On the last periodic samples of the first run
the 6900 XT served 17,375 routes for the R9700 and 16,196 and 24,025
for the two XTXs. It returned 55,046 vectors for 57,596 routes,
saving 7.47 MiB or 4.43% of the return payload. The comparison without
summation returned all 57,734 sampled vectors.

At four clients, pre-summing gave estimated nonresident demand of
0.63, 2.67 and 2.99 GiB per matched group on the three ranks. That
leaves most of the demand on the XTXs. At eight clients the XTXs
together still accounted for 6.16 GiB versus the earlier TP3's
6.10 GiB. This includes large prompt passes which stay on the trunk.

## Overlap

Mean time spent at the join in microseconds, over the first 10,239
nonempty handoffs of each rank. These samples stop before the long
retrieval. The samples cover different token sets.

| Policy | R9700 | First XTX | Second XTX |
| --- | ---: | ---: | ---: |
| All owners | 13.02 | 9.51 | 8.56 |
| All owners, sum | 43.53 | 10.31 | 9.04 |
| All owners, sum, split | 209.92 | 174.04 | 71.94 |
| All owners, sum, wider | 18.20 | 7.32 | 7.79 |
| All owners, sum, paired | 130.47 | 125.61 | 141.50 |

Doubling the independent queues raised waits on all ranks.
Eight-client matched throughput dropped 7.2%. The independent two-lane policy
is useful for comparison only. It cannot merge across a lane boundary.

The `sync` policy keeps one graph per rank. A capture event after
receive releases a second branch for rows 4–7. The two projection
branches operate on disjoint rows and join before the result is
published. Short batches still schedule both branches. Counters for
`sync` count graph replays of up to eight routes as tiles. Each
weighted reduction stays inside a four-route group. The experiment
changes scheduling and grouping together relative to `split`.
It measures the entire policy, without isolating the cost of an
event or proving simultaneous execution of the two branches.

Compared with independent queues, pairing cut the R9700 and first
XTX waits by 38% and 28%, but almost doubled the second XTX wait.
Eight-client matched throughput recovered from 111.76 to 115.49
tokens/s, still below 120.44 for a single queue with pre-summing.
The one-queue policy at the same floor also led on writing at all
three client counts. Prefer a single queue per rank for this model.

## Sending more cold experts to the fourth card

The wider placement moved 70,659, 68,709 and 80,357 routes from
the three owners to the RX 6900 XT in the last periodic samples.
It returned 196,236 vectors for 219,725 routes. Pre-summing avoided
68.82 MiB (10.69%) of return payload on this workload. The XTXs
together still had 6.34 GiB of estimated nonresident demand per
eight-client matched group. This policy offloads computation but
keeps the original expert backing.

At eight clients, `wide` reached 185.17 writing tokens/s (+3.4%
over the earlier three-card control). Its three trials were all above
that control's range, but overlapped the earlier R9700-only queue.
Matched throughput was 120.82 versus 121.77 on three cards. For a
single writer the three-card median was still higher. Repeat the
eight-client result with interleaved controls before choosing a default.

## KV pressure and validation

On `split`, the [131,072-token check](pressure.tsv) returned the exact key
`LEMON-7193` placed a third of the way through the source text.
Of 131,066 input tokens, 8,192 were already cached. The rest ran
at 569.92 tok/s. A second request reused 129,024 of 130,265 input
tokens and generated 128 at 31.92 tok/s. Each producer reached 19
active experts per layer at 1,104 MiB held KV. During its shorter
client tests the three ranks each went from eight to nine and back
to eight. The previous full-window retrieval used another policy.
This trial validates allocation of the million-token pool and retrieval
at 131K on the split path.


All 39 matched transcriptions per policy reproduced the earlier
three-card token sequences exactly. Forced text does not test free
generation. The short answers reproduced the same 19/20 result, with
`lueb` instead of `lue` for a Python slice. The [greedy differences](differences.tsv)
were variations of one phrase. The two single-queue policies at
floor eight agree on all 40 probes and differ from the earlier
three-card control on three. The wider policy differs on two.
The paired and independent streams gave the same 40 answers as
`sum`. The deployment decision stays open pending broader evaluation.
At least 90.09 GiB host RAM remained available in the samples. There
were some system swap-ins but zero swap-outs, no process swap and
no OOM kills. The smallest GPU margins were about 197 MiB on the
R9700 and 277 MiB on either XTX.

## Placement and measurement

The R9700 owns attention and a single 1,048,576-token INT8 cache.
Both XTXs participate in TP. Engram stays in pinned host RAM. Use the
same FP8 Engram conversion, model, heat order, exact transfers, P2P
off, eight sequence slots, 512-row prompt batches, stock power and
drafting off as the [previous trials](../2026-12-31-hy41-fourth/README.md).
No standalone helper runs. Neither next-layer expert prefetch nor the
prefill pipeline is active. No installed release or default changes.

All four-card trials reserve 3,936 copies of 3,649,536 bytes on the
6900 XT (13.38 GiB). Previously all 96 copies per layer came from
the R9700. The new policy takes 32 per owner using coldest-first
order inside each rank's ID range. Each rank starts with eight active copies per layer (24 for
`wide`) and adds one per 96 MiB held KV, capped at 32. This changes both which ranks send work and how many IDs are
eligible at low pressure. Only `spread` and `sum` isolate the
effect of summation. Assignments change without transferring weights
on the critical path. The original tiers retain fallback access for
passes above eight rows. No host memory reduction is implied.

The 6900 XT processes signed W4 weights with INT8 activations. Three
independent coherent channels overlap remote and local work. One
lane per channel prequeues a bounded wait followed by input transfer,
gate/up, activation, down and return kernels. Two lanes split groups
of four or more routes between streams. In `split` each lane works in tiles
of four. Only routes for one token inside a tile may share a weighted
sum. Each selected input still costs 1,600 bytes. Returning one BF16
vector per group instead of per route saves 3,072 bytes for each
eliminated return. These are logical payload sizes.

Each run starts a fresh private engine under exclusive GPU and build
leases. Reuse the previous occupancy-aware executable, draft-pair
architecture inputs and native front. Rebuild the modified architecture
and HIP plugin. Run three single-client writing probes, 20 short
answers, 40 greedy probes, the matched client groups, the writing
groups and an 8K prompt. Each group has one, four or eight simultaneous
requests with no prompt cache hits. Each request generates 128 tokens.
Use the same prompts and order as the previous run. The earlier
controls are historical and were not interleaved with these starts.

## Checks and data

* [Rates](rates.tsv) includes writing ranges, per-client median decode
  and time to first token. [Clients](clients.tsv) records the individual
  groups and output digests. [Writing](writing.tsv) covers the three
  separate single-client requests. [Probes](probes.tsv) and
  [answers](quality.tsv) cover the two short checks.
* [Channels](channels.tsv) records cumulative samples per owner and lane.
  Lane one can publish less frequently. Each lane's last periodic
  sample may precede shutdown. [Joins](join.tsv) uses the owner's own
  GPU clock. Each counter arrives on the next nonempty request.
* [Placement](placement.tsv) and [memory](memory.tsv) cover trunk
  allocation and sampled host and GPU memory. [Traffic](traffic.tsv)
  measures per-rank counter changes during the matched requests only.
  Nonresident demand estimates the weight bytes associated with
  missed expert selections. It does not measure traffic on the bus.
* [Manifest](manifest.json) identifies the build and inputs.
  [Layout checks](layouts.tsv) report the native parser's topology
  and digest with devices hidden. The inspection uses a development
  binary and skips the release floor check. Only the engine topology
  participated in these new measurements.
* [Device checks](device.tsv) used distinct expert weights and
  nonzero activations. Each of nine configurations passed 1,000
  changing batches, including zero work, an idle wake, both gather
  maps and up to 128 selected slots. Each fixture compares every
  returned BF16 element with immediate expert computation followed
  by a host-side weighted sum using independent group boundaries. The
  two signed-dot projection shapes also passed scalar checks.
* 21 focused tests and the lab lint check passed. The native layout
  inspector accepted all nine roles. Parsed settings matched the old
  shared, owner, TP3 and both single-engine helper controls, plus the
  measured four-card layout. Formatting altered the YAML embedded in
  the native manifest and changed its hash. All other inspector fields
  agreed across both renderings. Both `wide` and `sync` used the new rendering.
  The preceding starts used the original formatting.
* The last start (`sync`) and all nine final device checks use the
  rebuilt plugin with paired-stream support and a tighter per-owner
  weight index bound. The manifest identifies both plugin versions.
* Full release builds, broad quality evaluation, a new million-token
  retrieval, persistence, helper retirement and changes to production
  defaults are outside this trial.
