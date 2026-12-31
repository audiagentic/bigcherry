# Hy4.1 prompt execution on the 6900 XT

Private ENG37 and HY01 builds. No release, installed layout or serving
default changed. See the [lab procedure](../../../tools/lab/hy41/README.md#large-prompt-batches-on-the-fourth-gpu).

## Results

Input tokens/s over three fresh prompts and median aggregate output
tokens/s for 1, 4 and 8 clients writing freely. A dash means the run
stopped after prefill. Use the helpers for prompt throughput and the
integrated path for concurrent generation on this workload.

| Layout | Prefill | Write 1 | Write 4 | Write 8 | Short answers |
|---|---:|---:|---:|---:|---:|
| `plain512` | 558.98 | — | — | — | — |
| `bank512` | 558.90 | — | — | — | — |
| `bank1024` | 654.74 | — | — | — | — |
| `bulk1024` | 693.96 | 37.80 | 108.58 | 169.10 | 19/20 |
| `hot1024` | 699.16 | 37.11 | 107.33 | 171.85 | 20/20 |
| `helper1024` | 968.59 | 33.54 | 43.86 | 79.79 | 20/20 |
| `tuned1024` | 723.05 | 36.12 | 104.74 | 156.35 | 20/20 |

The direct helpers reproduced the historical rate on prose, at 1,021
and 1,024 tokens/s. They processed code at 859. The integrated engine
improved 25% from `plain512` to `hot1024`, saving 8.69 seconds on
24,226 input tokens. It still took 9.64 seconds longer than the
helpers. At eight clients `hot1024` delivered 2.15 times the writing
throughput of the helpers. It also led on forced output, 115.65
versus 68.56 tokens/s.

Giving the fourth GPU a warmer set raised prefill a further 3.4% to
723 tokens/s, up 29.4% from the starting point. This saved 1.14 seconds
over the three prompts compared to `hot1024`. It cost 9% of eight-client
writing throughput. Only 26 of 40 greedy answers matched the earlier
engine, compared to 36 with the original heat order. Both passed the
20 short questions. Keep the original order for balanced use.

The [previous 512-row fixed trial](../2026-12-31-hy41-transfer/README.md)
delivered 37.84, 114.05 and 188.02 writing tokens/s. That comparison
includes a different service history and measurement settings. Keep the
512-row configuration available for decode. The wider prompt runs
leave little VRAM headroom.

## Workload

One caller submitted two prose prompts and one code prompt in the order
shown in [prefill.tsv](prefill.tsv). Each arm started a fresh service.
All three requests had zero prefix cache hits. Timing comes from the
engine, with queue timestamps on. Divide 24,226 input tokens by total
prompt time for the aggregate rate. The one-token reply checks only the
request path. These tests reserve all 1,048,576 INT8 KV
positions on the R9700. They do not fill them. The final TP placement
reports 8.61 GiB on the R9700 and just 96.06 KiB of state per XTX.
All runs use the same FP8 Engram tables in pinned RAM, stock power,
eight client slots, no speculative tokens and no host KV. TP arms use
exact wire format through host memory and the 168/172/172 expert split.

The [older helper comparison](../2026-12-30-hy41-helpers/comparison.tsv)
reported 1,025 tokens/s for grouped helpers on writing prompts and
1,022 for direct helpers. That workload used three prose prompts with
interleaved decode. The code prompt and service history differ here.
The 1M retrieval in that bundle used 512-row chunks.

## Validation

The final 25 lab tests and lint passed. The incremental build passed host placement
checks and the five patch combinations. The new heat option reproduced
the measured warm bank byte for byte. Two HIP builds, with 44 and
39 slots per XTX, exercised each of the three senders against the
6900 XT. For each sender, 24 prompt cases covered 9, 127, 512 and
1,024 rows, 0, 2 and 16 diverted routes per row, and both gather
directions. They included empty and overflowing channels, checked
the returned vectors against the existing INT8 path and checked that
routes beyond capacity remained local. All 144 cases and 6,000
changing-pressure decode batches passed. Synthetic weights exercise
the transfer path. They cannot establish model equivalence.

## Controls

* `plain512` reran the [direct control](../2026-12-31-hy41-transfer/README.md)
  with 36 cold experts per XTX per layer. The first 1,024-row attempt
  refused startup. The XTX could pin only 5,478 of 5,576 required units.
* `bank512` and `bank1024` used 44 per XTX, 24 from the R9700 and
  `queue 24 96 pinned`. The fourth device handled short decode only.
  The planner negotiated 21,013 and 19,470 MiB host pool limits
  respectively. The 512 trial used a higher initial pool setting.
  It reproduced the original 512 control to within one token/s.
* `bulk1024` used the same 44/44/24 banks as `bank1024` and enabled
  the new prompt channel. The 6900 XT received quantized activations
  and returned individual BF16 expert vectors. The original TP gather
  applied the routing scores.
* `hot1024` used `queue 34 96 resident`. Each XTX kept 133 local
  experts per layer and assigned 39 to the fourth card. The R9700
  pinned 80 and assigned 34. This arm also suppressed XTX background
  fills and retained local execution between 9 and 256 rows. This is
  a combined policy trial. It cannot separate the changes.
* `helper1024` used the retained dedicated helper engine and three
  external workers, with the R9700 as the only engine rank. The
  launcher used the earlier direct helper layout at batch 1,024
  with eight sequence slots and the same port as the engine trials.
* `tuned1024` changes only the heat input from `hot1024`. For each
  layer 1 through 41, independently sort each XTX range (168..339
  and 340..511 inclusive) by increasing trained priority. In that
  original order swap the uint32 priorities at zero-based offsets
  7 + 8j and 133 + j for j = 0..7. All 82 banks exchange eight IDs
  with the 6900 XT. The R9700 ordering, each layer's set of priority
  values and the number of resident weights stay the same.

## Interpreting the counters

The two 512-row controls took 43.34 and 43.35 seconds. With the same wider
bank, doubling the prompt batch cut that to 37.00 seconds. Including
the fourth GPU cut it to 34.91 seconds and both XTXs recorded zero
nonresident demand on all three prompts. Their combined estimate
was 80.97 GiB at `bank1024`. The R9700 estimate went from 26.59 to
19.01 GiB, then 11.15 GiB on `hot1024`. These counters measure a
large reduction in demand relative to the small change in wall time.

Moving from 512 to 1,024 rows reduced the collective calls per TP rank
from 4,032 to 2,100 across the three prompts. Both carried 11.64 GiB
of logical payload per rank. The single-rank engine with helpers
reported zero TP reductions. It has its own worker communication.
The call counts alone do not measure the cost of synchronisation.

[Channel samples](prompt_channel.tsv) are cumulative per sending rank,
taken before every next group of 128 nonempty requests. The 39-slot
builds have this instrumentation. The service time includes transfer
and the device stream. The wait measures the producer from arrival at
the join to the reply flag. It excludes pack, unpack, the rest of
the layer and work hidden by local compute. Intervals overlap across
ranks. At 1,024 calls per rank in `hot1024`, the R9700 waited about
253 ms and each XTX about 1.6 ms. Eliminating that wait alone cannot
close the gap to the historical helper rate.

In the first 1,024 nonempty calls per XTX, `tuned1024` sent 1,075,013
routes from the two XTXs to the 6900 XT, up from 300,048. The combined
exposed wait of those two senders stayed close to 3.2 ms. At the last
shared sample of 896 calls from the R9700, its exposed wait rose from
227 to 406 ms. Counts are specific to each stream. The senders do not
necessarily reach a sample at the same layer.

## Separate operation profile

A fresh `hot1024` start with `profile-ops: true` and
`RADIANCE_PROFILE_EVERY=1` processed just the first 8,584-token
prompt. Subtract the last complete per-rank table before the prompt
from the final cumulative table using the grouping in
[profile_report.py](../../../tools/lab/hy41/profile_report.py).
[Operations](ops.tsv) separates `moe_gemm_q` by its input order into
gate/up and down. For each rank the nine chunks account for 756
reductions and 369 calls to each expert projection. These timings
include profiling synchronisations. Exclude them from the speed table.

| Device | Gate/up ms | Down ms | All-reduce ms | Prompt send + join ms |
|---|---:|---:|---:|---:|
| R9700 | 958 | 488 | 8,815 | 42 |
| First XTX | 5,382 | 2,745 | 3,373 | 22 |
| Second XTX | 5,260 | 2,700 | 3,595 | 21 |

The profiled prompt took 12.87 seconds. The R9700 spent much of that
interval in reductions, which include waiting for other ranks. Both
XTXs spent about eight seconds in expert products. The ranks overlap,
so adding their times would double count. The 6900 XT runs outside
the three engine timing tables. Its service and exposed waits are
sampled separately above. For faster prefill, examine the grouped
W4A8 gate/up path on both XTXs first, then check the effect on R9700
reduction time. These numbers cannot isolate link transfer time.

## Measurements and limitations

[Traffic](traffic.tsv) comes from snapshots around each prompt.
The rank histogram counts local units after diversion. A 100% hit
rate describes the routes the owner kept. It does not count the
routes executed on the 6900 XT. Stream bytes estimate the cost of
accessing nonresident experts. Explicit copies and measured PCIe
bus load are different quantities. The plain rerun preceded capture
of these snapshots.

[Memory](memory.tsv) reports sampled headroom. Shorter spikes can be
missed. The GPU allocation on the fourth card is private to this lab
and outside the three-device front's budget. All four cards were
reserved together. Do not deploy the lab runtime.

[Checks](checks.tsv) compares the short greedy answers and forced
output token IDs to the prior `fixed` run. The 20 short questions
use their own expected answers. Forced output proves only that the
transcription path worked. The short-answer miss on `bulk1024` was
a Python slice, returning `lueb` for `lue`. On `hot1024` four of
40 greedy answers differed from the prior engine even though all
20 questions passed. [Groups](groups.tsv) reports three trials
per client count at 128 output tokens per client, including prefill.
The table uses the median group rate. Different writing choices can
change routing and speed. Tests ran sequentially. Small differences
need repetition.

[Manifest](manifest.json) identifies the incremental lab builds and
the reference inputs. [Receipts](receipts.tsv) lists local raw
measurements and logs by digest, relative to the lab output directory.
No full distribution rebuild, sustained soak, long-context qualification
or production promotion was performed.
