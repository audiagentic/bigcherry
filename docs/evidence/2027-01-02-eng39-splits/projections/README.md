# Hy4.1 attention projection and expert routing

2 January 2027. Private [ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md)
screen. The slow operation changes with the number of active clients.
One writer spends much of the target step on R9700 attention.
With eight writers and forced drafting, expert misses on the XTX
pair dominate. This work changes no production defaults.

## Writing and prefill

Median aggregate tokens/s at 1 / 4 / 8 clients. The reference
uses one active draft lane. Both all-lane rows allow eight.
The two placement-matched runs share a separate binary and
expert assignment. They differ only in the gate row limit.

| Experiment | Arm | Writing | Uncached prefill |
| --- | --- | ---: | ---: |
| Reference | `dfdbsweep2` | 59.69 / 128.62 / 205.84 | 1609.76 / 1679.26 / 1689.65 |
| Matched, gate local | `dfdbrfmatched` | 55.82 / 127.45 / 203.37 | 1334.36 / 1603.51 / 1692.84 |
| Matched, gate split | `dfdbrfgate4` | 54.69 / 126.33 / 186.49 | 1343.60 / 1606.71 / 1699.67 |
| All lanes, previous routing | `dfdbrflanes` | 59.73 / 69.38 / 97.18 | 1414.93 / 1619.79 / 1686.02 |
| All lanes, fourth GPU through 24 rows | `dfdbrfwide` | 59.73 / 93.50 / 181.92 | 1582.83 / 1684.71 / 1691.49 |
| 16 waves, initial build | `dfdbrftiles` | 56.96 / 126.99 / 206.30 | 1556.34 / 1682.05 / 1688.42 |
| 16 waves, matching FP flags | `dfdbrfclean` | 59.41 / 127.38 / 203.39 | 1563.37 / 1685.52 / 1691.66 |

Retain the one-lane draft limit and local attention as the lab
reference. It remains below the 100 single-writer and 2,000 prefill
targets. The matching-flags tile trial was slightly slower for writing
at each load. Its three single-writer digests matched the reference
but none of the 36 concurrent digests matched. A small throughput
difference in a single set of trials is insufficient to change
kernels, particularly with different output. The useful change here
is routing wider verification steps to resident cold experts when
drafting under load.


### Which projections to move

With the same placement the peer gate lost 2.0%, 0.9% and 8.3%
of writing throughput. Prefill changed by less than 1%. This shifts
the 30 small sliding-layer gate projections without distributing
history. Each XTX returns 16 KiB of logits per row per layer.
Larger batches run the original R9700 gate. All three ranks logged
the new operation on the canary. Each XTX held 4,995 resident experts
at startup compared with 5,181 in the matched local run. The extra
gate weights displace experts even when the gate runs locally.
Keep the local path. The matched layout itself was slower for one
writer than the earlier reference, so comparing only with the
reference would have overstated the effect of moving the gate.

### When the 6900 XT participates

The routed weights alone take 71.35 GiB across 41 layers, with
512 experts per layer at 3,649,536 bytes each. In the reference,
each XTX owns 172 experts per layer, pins 126 locally and has
46 backed by the 6900 XT. The fourth card also holds 20 per
layer for the R9700. All three banks take 15.61 GiB. With 1–8
rows the engine uses prequeued work and pre-summed returns.
The lab's small-prompt policy skips the fourth card at 9–256
rows because those steps can borrow free activation memory.

That shortcut also catches speculative verification. Four clients
can use 12 rows, eight can use 24. The eight-client trace shows
451 sends for 5,740 routed layer calls on each rank, compared with
8,159 of 8,159 on the single-client trace. The wider routing test
only changes the cutoff to 24 for this depth. Rows 9–24 go to the
existing larger-batch executor. Ordinary prompts of that size also
take the new route. The fifth column of the operator timings
distinguishes draft and target work.

| Writing clients | Fourth GPU through | R9700 | XTX 1 | XTX 2 | Writing tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 22.4 | 347.5 | 356.9 | 69.38 |
| 4 | 24 | 4.9 | 19.6 | 19.2 | 93.50 |
| 8 | 8 | 25.6 | 695.6 | 711.9 | 97.18 |
| 8 | 24 | 6.7 | 15.3 | 15.9 | 181.92 |

Device columns show estimated nonresident expert demand in MiB per
engine step. Sum each rank's stream bytes across the three writing
groups and divide by all steps, including prompt work. These counters
do not measure physical PCIe transfers. Both variants allow all eight
clients to draft and hold the same expert banks.

Recovering those cold routes increased writing throughput by 34.8%
with four clients and 87.2% with eight. Restricting drafting to one
active decoder still gives better throughput on these prompts.
Full-context throughput, other draft depths and an on/off comparison
of the entire fourth device remain outside this trial.

At eight clients, count 3,048 generated tokens after the first
token across the three groups. The reference uses 381 decode steps,
or 8.00 useful tokens per step. The wider policy uses 228, or 13.37.
The measured time per step rises from 35.79 to 68.24 ms. Matching
the reference's decode rate at that acceptance would require
35.794 × 381 / 228 = 59.81 ms. This estimate excludes prefill and
time outside decode steps. At four clients the corresponding
break-even time is 48.91 ms versus 68.76 measured.

## Matched procedure

All runs use DBlaze V3 in the five-layer DFly2.1 block, depth two.
The R9700 owns attention, including the drafter's attention, and the
1,048,576-token shared INT8 cache. The XTXs each own half of the draft
feed-forward and vocabulary projections. Engram is in pinned RAM.
The RX 6900 XT runs experts inside the engine. Each start reserved
4 GiB of host KV and 4,608 MiB spare host pool. Both XTXs ran at
a 2,750 MHz ceiling with no voltage offset. The harness checked the
power settings before, during and after the run. Timed starts held
both the exclusive build lease and the whole GPU lease.

Use the [depth-two procedure](../adaptive/README.md) and
[projection instructions](../../../../tools/lab/hy41/projection/README.md).
The comparison reuses the measured fixed-two run from the earlier
sweep. It uses ordered Engram and the paired XTX vocabulary kernel.
Each timed start checked eight uncached serial 2,048-token requests,
four simultaneous 8,186-token requests and 20 short answers.
The writing trials use temperature zero and 128 output tokens per
client. The median aggregate rate includes the prompt. Prefill counts
1,478 input tokens per client through the first output token. Three
trials per workload and concurrency. The long cache is allocated
but these prompts do not fill it. Rates from different starts can
vary with cache state, expert placement and generated text.

## What runs on each card

Separate instrumented starts used the same kernels as the reference.
One requested 384 output tokens. The other allowed drafting on all
eight concurrent 256-token requests. Cumulative operator snapshots
cover 199 of 220 steps and 140 of 160 steps respectively. Count steps
by the 41 expert up projections per step on each rank. The first
draft operation follows the trunk logits and precedes the first
named draft weight by four operations. Profile barriers raise costs.
The whole requests averaged 49.49 and 159.72 ms per decode step.
The corresponding uninstrumented writing groups used shorter requests
and averaged 30.99 and 130.20 ms. Compare ranks within a trace.
Ranks run concurrently and collective times include waiting.

| Writers | Rank | Target attention ms | Target expert GEMMs ms | Target reductions ms | Draft incl. collectives ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | R9700 | 15.53 | 5.65 | 5.62 | 4.92 |
| 1 | XTX 1 | 0.70 | 5.24 | 20.72 | 5.39 |
| 1 | XTX 2 | 0.71 | 5.11 | 20.79 | 5.37 |
| 8 | R9700 | 17.85 | 22.57 | 88.51 | 10.33 |
| 8 | XTX 1 | 0.71 | 66.66 | 56.83 | 11.12 |
| 8 | XTX 2 | 0.72 | 97.56 | 25.81 | 11.10 |

For one writer, the 30 sliding gate and output projections on
the R9700 took 2.77 and 2.80 ms per step. One half of the draft
vocabulary projection cost 0.84 ms per XTX. With eight writers each
half took about 2.9 ms. The converted draft planes total 1,304,514,000
bytes. Consolidating just the feed-forward and vocabulary weights on
the R9700 would require 795,966,336 more bytes there before repacking.
An owner-only drafter would also need to publish the proposal IDs
to all ranks before verification. The earlier
[owner broadcast trial](../exchange/README.md) retained split draft
compute. It did not measure a single-device drafter.

## Runtime checks and failed starts

Each of the two standalone R9700 sweeps has 500 measurements. Each
shape, row count and wave count ran five times, with 80 launches per
sample. Every sampled variant checked the whole BF16 result against
its local reference. On three rows, 16 waves instead of four cut the
sliding gate from 84.2 to 83.9 microseconds. They slowed the large
output from 84.1 to 99.2 microseconds, so it keeps four waves.
The first serving plugin was built without the engine's explicit
floating-point contraction setting. The second used the same setting
as the engine. Isolated parity does not establish reply parity.

An initial standalone executable exited on a host segmentation fault
before producing samples. A no-launch function lookup found HIP error
218 when other architectures were visible to a gfx1201-only executable.
With only gfx1201 visible, lookup succeeded. Both sweeps use that mask.
There was no GPU fault report or reset. This isolates a loader issue
without proving the exact instruction in the initial failure.

The three-rank exchange probe passed 53 cases per rank, including
changing gather sizes. A private image with an embedded build path
failed the relocation check before startup. A second attempt rejected
an undeclared operation parameter. The final registry includes the
parameter and the standalone exchange passed again. With the original
placement, the first peer could pin only 5,006 of the required 5,166
experts. The engine refused that configuration. The matched pair
therefore uses 176/168/168 experts per layer and 18/47/47 fourth-card
copies. Each XTX pins 4,961 experts in that comparison. The other
arms use 168/172/172 and 20/46/46, with 5,166 pinned per XTX.

## Correctness and evidence

All seven timed starts passed the serial and simultaneous key checks,
restored power and stopped without a reported GPU fault. Every start
passed 19/20 short exact checks. The Python slice still answered
`lue` instead of `lueb`. Deterministic writing outputs also changed
between configurations. In the matched gate comparison none of the
39 reply digests matched. With the wider fourth-card rule the same
three single-writer replies matched, then 0/12 at four clients and
1/24 at eight. Generated text can change the subsequent expert
routes, so these are end-to-end observations. They do not establish
numerical equivalence. Keep the experiments out of production.

The card-free checks covered 38 lab tests, native admission and patch
replay. The manifest identifies the base revision. The changes next
to this report define the lab variants. To replay the fixed-depth
architecture for the reference, routing and wave trials, apply only
the architecture and attention patches, plus the optional row
cutoff for the wider trial. The gate pair includes the block and
gate patches. Keep the fixed depth at two in both cases.

* [Scores](scores.tsv), [writing groups](groups.tsv), [rates](rates.tsv)
  and [stream estimates](streams.tsv) give the measurements. Reference
  matches in groups always use the earlier fixed-two run. The streams table names
  the paired comparator for each row.
* [Answers](answers.tsv), [single-writer digests](writing.tsv),
  [position counts](positions.tsv) and [workloads](workloads.tsv)
  separate output checks, acceptance and task-specific performance.
* [Profiles](profiles.json), [timings by operation](profile-steps.tsv)
  and [matrix shapes](shapes.tsv) cover the two instrumented starts.
  [Fourth-card counters](fourth.tsv) are the last periodic samples
  seen in each trace. These include earlier work. No sample was
  printed for the R9700 queue in the eight-client trace.
* [Initial sweep](isolated.tsv) and [matching build flags](parity1.tsv)
  contain HIP event timings in microseconds. [Manifest](manifest.json)
  records receipts and raw digests. [Checksums](SHA256SUMS) cover
  these files and the report.
