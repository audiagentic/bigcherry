# Hy4.1 single-owner exchange and profiling

Follow-up to the [DBlaze comparison](../dblaze/README.md) for
[ENG39](../../../planning/active/tuning-radiance-engine/ENG39.md).
The same private engine, conversion, clocks, slot count, shared 1M INT8
KV allocation and host Engram setup apply. No production changes.

## Per-rank time

Two fresh P16 starts, with profiling enabled, decoded 384 tokens from
the same 55-token prompt. Profile mode introduces barriers and changes
expert movement. Only compare the unprofiled starts below for speed.
Values are milliseconds per steady decode step on the R9700 and then
the two XTXs. Ranks run in parallel.

| Operation group | Draft off | DBlaze depth two |
|---|---|---|
| Target attention and related projections | 12.71 / 3.65 / 3.67 | 12.98 / 5.72 / 5.79 |
| Target all-reduces | 4.86 / 6.14 / 6.15 | 6.68 / 7.11 / 7.16 |
| Expanded projection transfers | 0.76 / 6.34 / 6.35 | 0.87 / 5.74 / 5.74 |
| Local expert gate, up and down GEMMs | 3.11 / 3.23 / 3.19 | 5.43 / 5.24 / 5.09 |
| Draft operations including collectives | — | 5.12 / 5.54 / 5.53 |

[Profile requests](profiles.json) cover 383 and 229 decode steps.
For [operator times](profile-steps.tsv), subtract the first cumulative
timing dump in the request from the last. Divide by measured gate-up
calls per rank divided by 41 routed layers (374 and 208 steps).
Draft operations start after the trunk logits GEMM, four operations
before the first named draft tensor. The measured window includes
209 draft invocations in 208 target steps. The attention group uses
the MLA and QSA families, RoPE, KV store and weights labelled
`attn_`. See [individual matrix shapes](shapes.tsv).

[Collectives](collectives.tsv) align calls by declaration order across
ranks. The 42 target layers each have an attention reduction followed
by a feed-forward reduction. The draft repeats two sites across five
layers. For each site take the minimum duration across ranks, then sum
these minima per step. Excess over this sum measures rank asymmetry.
It includes differences in local work and arrival time. The minimum
can itself include waiting. Neither value isolates wire time.
Idle time in the operator table is measured before the operation.

* With drafting, both XTXs spent about 5.24 ms more than the site
  minima in projection transfers. The R9700 spent 2.54 ms above the
  minima in target feed-forward reductions. Moving more bytes to the
  peers costs time even when their gate matmuls start early.
* The R9700 spent 1.56 ms in draft gathers, versus 0.04 and 0.03 ms
  on the XTXs. The two XTXs each spent about 1.08 ms in the draft
  vocabulary projection (60,416 by 3,072 FP8 weights). These intervals
  overlap. Rewriting top-k alone cannot remove the wait.
* [RX 6900 XT counters](fourth.tsv) give the last periodic samples
  per owner. Draft-on device service averaged 52–60 microseconds per
  queued call. Owner waits averaged 1.0–2.4 microseconds. These are
  cumulative means over different request counts.
* Next-layer expert prefetch used zero bytes. The engine opens its
  prefetch stream only for one tensor rank. Wiring the next-layer
  pointer would leave that restriction in place. Fourth-device
  prequeue ran independently.

## Timing trials

Use the [DBlaze protocol](../dblaze/README.md) without profiling.
The two original controls are reused here. Each new row is a fresh
start with separate retrieval, quality, power and shutdown checks.
All experimental rows pin 256 threads on `hy41_broadcast`, down
from the 1,024-thread default. The ordinary all-reduce configuration
remains unchanged. The serving process supplied each tuning string
from the private layout. The host paths and tuning values are absent
from the architecture changes.

* **P16 threads** changes only the stripe kernel's thread count.
* **Target owner** uses `attention.broadcast` to publish a result
  from its sole contributor. P16 keeps reductions on the 30 sliding
  layers. The XTXs compute their gate projections during the
  R9700's attention work, then receive their input stripes. The
  original layout has one contributor on all 42 attention layers.
* **Draft owner** additionally publishes the R9700 result on each of
  the five draft attention layers. The XTX feed-forward outputs still
  require a reduction. To reproduce this arm in a private copy, apply
  the [architecture delta](draft-owner.diff) after the lab's
  [attention patch](../../../../tools/lab/hy41/attention.patch)
  and recompile the architecture with the same lab build options.
  The device kernels, engine and serving binary are unchanged.

See [scores](scores.tsv) for the layout and residency receipts,
[groups](groups.tsv) for acceptance and post-first-token rates,
[rates](rates.tsv) for all 18 groups per arm, [answers](answers.tsv)
for exact checks and [traffic](traffic.tsv) for expert misses.
The [reduction counters](reductions.tsv) use all engine steps during
each writing group, including prompt work. They count all-reduce calls
only. Single-owner broadcasts still synchronize the participants.
The byte counter excludes those broadcasts. Pooled throughput in
that table divides all tokens by total wall time across three groups.
[Replays](replays.tsv) compare reply text digests at the same trial
and client position. See [manifest](manifest.json) for build and log
hashes. Both architecture binaries matched independent copies after
the lab's portable packaging step.

Rates below are median aggregate tokens/s at 1 / 4 / 8 clients.
The last column is mean all-reduce calls per step with one client.

| Layout | Writing | Prefill | Reductions |
|---|---|---|---|
| P16 (dfdbp16) | 51.95 / 124.58 / 194.65 | 1307 / 1384 / 1397 | 94.44 |
| P16 threads (dfdbt256) | 51.98 / 124.78 / 194.16 | 1317 / 1384 / 1395 | 94.44 |
| P16 target owner (dfdbpubt256) | 51.94 / 124.70 / 194.69 | 1297 / 1376 / 1387 | 82.38 |
| P16 target and draft owner (dfdbdraftt256) | 51.88 / 124.51 / 193.94 | 1304 / 1370 / 1388 | 77.36 |
| Original (dfdbbase) | 58.40 / 126.14 / 204.07 | 1602 / 1684 / 1692 | 94.47 |
| Original target owner (dfdbownt256) | 58.28 / 125.48 / 201.38 | 1548 / 1628 / 1638 | 52.26 |
| Original target and draft owner (dfdbquickt256) | 58.13 / 125.80 / 204.14 | 1570 / 1628 / 1630 | 47.23 |

## Decision

Keep the original DBlaze layout as the speed reference. Halving the
counted reductions left its decode step at 31.91 ms versus 31.78 ms,
with the same 182/398 accepted proposals. Eight-client writing differed
by less than 0.1%. Prefill fell by 2–4%. On P16 all four configurations
accepted 168/428. Single-client text matched exactly within each layout
family. Concurrent replies still diverged. Do not promote the changes.

All 84 retrievals on the seven timing starts passed. All four P16 rows
passed the 20 short checks. Each original-layout row answered the
Python slice with one extra character. No run reported a GPU fault.
The five new timings and both new profile starts restored power on exit.

The higher-value follow-up is to reduce the payload itself. The P16
sliding projections send 16 KiB per input token per sliding layer across
both peers, or about 5.41 GiB over 30 layers for eight 1,478-token
prompts. Dense prefill rows already use expanded values, so restoring
the fused gate on absorbed rows alone would leave that traffic.
For decode, test the draft vocabulary projection separately before
changing the draft weights or candidate set. A 1.08 ms operation can
explain only a small part of the gap to 100 tokens/s.
