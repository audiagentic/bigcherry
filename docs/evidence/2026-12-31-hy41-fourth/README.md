# Hy4.1-Flash with an expert-only RX 6900 XT (ENG37, HY01)

The fourth card works inside the three-rank engine. Prequeuing on
the GPU removes most of the wait at the R9700 gather. Whole-request
throughput stayed close to the three-card control. Keep the three-card
layout for short requests. The fourth card is a lab option for testing
capacity and scheduling. No production layout or release was changed.

The million-token retrieval passed on the selective replay build.
It retains one shared INT8 KV pool on the R9700 and keeps Engram in RAM.
The follow-up queue experiments preserve that capacity. The live split
test uses a shorter pressure run, so it has a separate result below.

## Aggregate tokens per second

| Arm | Writing 1 | Writing 4 | Writing 8 | Matched 1 | Matched 4 | Matched 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| three | 36.03 | 108.62 | 179.09 | 34.83 | 88.43 | 121.77 |
| fp8 | 35.18 | 107.83 | 180.92 | 34.89 | 88.45 | 122.38 |
| i8 | 35.92 | 108.98 | 181.28 | 34.90 | 88.56 | 122.07 |
| replay | 35.98 | 108.44 | 179.55 | 34.93 | 89.05 | 122.35 |
| submit | 35.96 | 108.81 | 181.84 | 34.86 | 88.59 | 122.18 |
| queue | 35.99 | 108.29 | 181.63 | 35.00 | 88.45 | 121.79 |
| split | 35.92 | 108.07 | 180.58 | 35.06 | 88.58 | 121.82 |

`three` uses the three original devices. `fp8` adds the fourth GPU
with FP8 inputs and `i8` changes only its expert activation path.
`replay` captures two common dispatch sizes. `submit`, `queue` and
`split` compare immediate submission, one prequeued stream and two
streams on the final instrumented build. Drafting is off throughout.
These are short trials with one start per setting. Small differences
across starts are inconclusive.

## How much time does prequeue save?

At 10,239 completed fourth-card handoffs in each run, the R9700 measured
the following cumulative results. Each count covers one nonempty
layer request, which may include multiple routes.

| Arm | Ready at first check | Mean time before join, µs | Mean wait at join, µs |
| --- | ---: | ---: | ---: |
| submit | 22.7% | 127.59 | 67.99 |
| queue | 93.4% | 128.19 | 27.28 |
| split | 93.8% | 128.39 | 27.95 |

One prequeued stream cut mean join wait by 60% against host submission.
On 9,302 of its first 10,240 calls, the GPU was waiting for work before
the R9700 published it. On the two-stream run, lane zero split just
734 of 10,240 calls (7.2%). Splitting did not further reduce the mean
wait or produce a consistent improvement at 1, 4 or 8 clients.

The single stream handled 16,569 routes in those 10,240 calls.
One 3,072-byte output per route is 48.54 MiB. Even if every call
covered just one token, summing on the 6900 XT first could save at
most 6,329 returns (18.54 MiB). Different tokens cannot share a sum.
The counters do not record distinct token IDs per call, so the actual
saving is unknown. The current path preserves the primary's gather
order. A local weighted sum would need its own numerical comparison.

## What limits the benefit

The first 10,240 fourth-card calls averaged 213 microseconds in
`fp8` and 177 in `i8`. They covered 16,578 and 16,530 routes respectively.
A single synthetic route took 51.09 and 16.22 microseconds on device.
This is a large improvement to one expert computation. The live worker
must also submit work, transfer inputs and outputs and wait for the
stream. Batch sizes, clock state and input data differ between tests.
Subtracting the isolated time from the live value would give a poor
estimate of transfer time.

At four clients the control's matched requests averaged 0.71 GiB of
nonresident demand on the R9700 and 2.74 and 3.01 GiB on the two XTXs.
The INT8 arm averaged 0.62, 2.81 and 3.16 GiB respectively. The 6900 XT
serves only the R9700's cold tail. Most of the weight traffic stays on
the XTXs. These runs give no reason to promote the fourth card for
short-context throughput.

The 6900 XT always uses the same signed four-bit weights. In `fp8`
it consumes the model's E4M3 activation codes using a floating-point
dot product. In `i8` the R9700 converts selected activations to signed
bytes with group scales. The 6900 XT sign-extends the packed weights,
uses signed dot products and quantizes the clamped gate output again
for the down projection. The input has already been rounded to FP8.
This measures an alternative computation on one device. It does not
compare different Engram formats, KV types or native RDNA4 matrix
kernels.

Across all seven arms, all 39 forced transcriptions returned
identical token IDs. All 20 short answers agreed. Each missed the same
Python slice (`lueb` instead of `lue`). Of 40 four-token greedy outputs,
37 matched the control in `fp8` and 36 in each INT8 arm. All differences were
between "A bird navigates" and "A bird navigating over". Longer
unconstrained sequences can diverge. No general quality claim follows.

## Long context

At 131,072 total tokens `three`, `i8` and `split` returned the hidden key
exactly. Their warm continuations generated 128 tokens at 32.25, 32.58
and 32.72 tok/s respectively. Both fourth-card trials reached 19
assigned experts per layer.
The eight-client benchmark also shows assignments narrowing on release.

On `replay`, the model returned `LEMON-7193` at **1,048,576 total tokens**.
The key was placed 67% through the generated source text. Of the
1,048,570 input tokens, 8,192 were already cached and 1,040,378 were
processed at 541.10 tok/s. First token took 1,923 seconds. Rank zero
fell from 6,055 to 3,731 resident units while the cache grew. The 6900 XT
reported 96 assigned experts per layer on decode. At its last periodic
sample it had served 24,814 routes. A second prompt reused 1,046,528
of 1,047,769 tokens and generated 128 more at 18.81 tok/s. Neither
request tested restart or persistence.

[Occupancy samples](occupancy.tsv) show actual trunk residency,
estimated nonresident demand and the width the policy would use at
that occupancy. Large prefill steps bypass fourth-card execution. The
[dispatch samples](cold.tsv) are the evidence of offload, including
the final width of 96. The previous [three-card million-token
test](../2026-12-31-hy41-adaptive/README.md) reached 17.94 tok/s on
the warm continuation with a different placement policy and cold
initial prompt. That comparison does not isolate the fourth GPU.

## Prequeue and overlap checks

The launcher offers a host-dispatch control (`submit`), one prequeued
stream (`queue`) and two (`split`) in the same instrumented binary.
The first four runs predate this instrumentation. The `replay` arm
uses a captured graph for four or five routes only. On the device
benchmark including both copies, four routes fell from 60.93 to
53.74 microseconds. At five the difference was just 0.14 microseconds.
The other measured sizes were faster with immediate submission.

The queue uses native helper stream claims and system-scope
publication. Each lane waits on the device for up to roughly 0.5 ms,
then computes up to four routes per tile. Larger groups continue on
the next tile. The two-lane policy splits groups of four or more across
both streams. One primary request is outstanding, so a lane can
finish early without allowing the primary to overwrite the other lane.

[Standalone tests](device.tsv) checked host submission and both queue
policies against nonzero reference rows at every batch size from one
to eight, varying held KV, both gather mappings and an idle wake.
Each completed 35,996 routes over 1,000 batches. Splitting exercised
both lanes 904 times. [Queue samples](queue.tsv) count a request as
early when the GPU wait saw the slot empty before publication.
[Join samples](join.tsv) give the primary's pre-join interval and
the time to check and wait for the result, averaged over completed
nonempty handoffs. The counters travel on the next publication. The
interval includes local work and scheduling. The measurements use
each device's own clock and require no cross-device clock alignment.

## Layout and transfer path

The [previous draft-pair trial](../2026-12-31-hy41-draft-pair/README.md)
found the best concurrent writing performance with drafting off. Repeat
that control as `three`. Both XTXs share the trunk with the R9700.
The R9700 alone runs attention and holds the 1,048,576-token INT8 KV
pool (9,228,482,368 bytes). Each XTX has 98,368 bytes of sequence
state. Engram stays in pinned system RAM in the same FP8 conversion
on every run. Use exact TP transfers, P2P off, eight sequence slots,
512-token chunks, stock power, no draft passes and no helper process.

Keep 168, 172 and 172 expert IDs per layer on the three original ranks.
The four-card builds add one or two threads and HIP streams to the
engine. At start, put the 96 least used R9700 experts per routed layer
on the RX 6900 XT, using the trained priorities. That is 3,936 copies
of 3,649,536 bytes each, or 13.38 GiB. The other ranks retain access
to all their weights for long prefill. No static RAM saving follows
from these replicas.

For each pass of up to eight rows, assign the coldest 8 experts per
layer to the 6900 XT, adding one per 96 MiB of KV actually held across
the active pools, up to 96. This moves execution responsibility both
ways without moving weights at each threshold. The usual expert tier
still borrows unused cache space. Longer passes stay on the three
trunk cards. The [lab instructions](../../../tools/lab/hy41/README.md)
describe the private launcher and its four-card lease requirement.

Before local expert work the primary removes matching routes, packs
one 1,600-byte input per selected route, and rebuilds the local scatter.
The fourth card runs gate/up, activation and down. It returns one
3,072-byte BF16 result per route through pinned host memory. The
primary restores the gather slots and uses the original routing scores.
These payload sizes exclude signaling and count each direction once.
The extra device has no attention, draft, KV or TP collective role.

## What the experiments measure

One isolated server start per arm. The order was `fp8`, `three`,
`i8`, `replay`, `submit`, `queue`, `split`. Run three garden writing prompts,
20 short answers and 40 four-token greedy probes, then the matched
transcription (`c`), greedy writing (`free`) and prefill probes used in
the previous trial. Each client produces 128 tokens with no prompt
cache hits in the concurrency tests. Report the median of three groups
at each client count, using total output divided by group wall time.
Repeated prompts across arms use the same inputs. The forced outputs
are checked token by token. They cannot establish model accuracy.

* [Clients](clients.tsv) gives group results, including median per-client
  decode and time to first token for writing. [Writing](writing.tsv)
  is a separate single-client probe. [Quality](quality.tsv) records
  short answers and [probes](probes.tsv) compares greedy outputs with
  the three-card control.
* [Placement](placement.tsv) gives initial trunk allocation, excluding
  the fourth device. [Memory](memory.tsv) includes startup. Swap page
  counts are host-wide deltas. At least 90 GiB remained available
  throughout sampling. No process swap, swap-outs or OOM kills were
  observed.
* [Traffic](traffic.tsv) gives counter deltas around matched requests.
  Stream bytes estimate nonresident demand. All-reduce bytes are logical
  payload. Neither measures bus utilization.
* [Fourth device](cold.tsv) records changes of assigned width and
  periodic samples. Counts are cumulative through each sample, which
  may precede shutdown. Service includes worker submission, transfers,
  compute and completion wait. It excludes time waiting for the worker
  to notice a request and is partly overlapped with primary work.
* [Pressure](pressure.tsv) records a separate long retrieval and warm
  continuation, with sampled KV usage and first-rank residency. The
  initial control harness expected a cold prefix and flagged the
  completed reply. After verifying the exact hit count, continue that
  same session and require the same 8,192 cached tokens on the next
  run. The cold check remains the default for other uses.
* [Kernel tests](kernels.tsv) use synthetic data on the 6900 XT with
  300 repetitions per timing. Device events time only the three kernels.
  Host wall time for transfer and compute includes both copies and
  stream synchronization. These tight loops differ from sparse live
  dispatches.
* [Feature states](features.tsv) combines the front's session report
  with launch and engine diagnostics. Prefix hits were observed in the
  retrieval tests. The three heat-based movers can each move up to
  64 units per step. The R9700 can lend 2,472 slots from KV. All three
  ranks can lend activation space. The prefill ring was skipped and
  next-layer expert prefetch had zero bytes. The host KV tier was off.
  The standalone helper settings for live policy, prequeue and
  combine do not apply.
  This engine path overlaps one fourth-card request with primary
  work and joins it before the gather. It does not queue future layers.

## Build and verification scope

Use the pinned Radiance source and the [lab recipe](../../../tools/lab/hy41/README.md).
The measurements reused the draft-pair architecture inputs, existing
compiled engine objects and the occupancy batch change, with the new
architecture and fourth-card kernel built separately. Compared the
generated architecture sources with the measured build, compiled the
architecture and HIP plugin, and ran the 18 focused lab tests. The
standalone device check compared both integer projection shapes with
a scalar reference and exercised both gather maps with changing
pressure. The final check used nonzero data, compared graph and
immediate results at every size from one to eight routes, and passed
1,000 changing batches. Its work-buffer clears run on the same stream
as the measured operations. The first check used default-stream clears
and failed the replay comparison before that ordering was fixed.

The final launcher leaves the hidden config inspector alone and checks
the three-card mask before appending the reserved expert-only GPU.
Earlier startup trials exposed an inspector mismatch and a plugin
compiled without all visible GPU targets. These trials contributed no
measurements. The [manifest](manifest.json) identifies the retained
binaries and inputs. No full clean release build or release qualification
was attempted.
