# Hy4.1 expert pools with a single KV owner

[ENG37](../../planning/active/tuning-radiance-engine/ENG37.md) capacity
pilot following [the original shared trial](../2026-12-30-integrated-hy41/README.md).
These are isolated lab settings. The installed release and dedicated-helper
control are unchanged. The 1M cases reserve 1,048,576 tokens but use short
prompts, with no full-cache retrieval or speculative decoding.

## Results

Choose 1,536 MiB of donor room for the next trial. Keep both splits for
comparison. The faster split changes when the R9700 cannot borrow KV.
The dedicated helper deployment remains the performance reference.

| Arm | Experts per layer | KV borrowing | Pools MiB | Writing tok/s | Prefill tok/s | Short answers |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| eng33-host1m (prior) | 168/172/172 | on | 62,796 | 37.81 | 567.08 | 19/20 |
| fit1m | 168/172/172 | on | 22,212 | 38.01 | 575.06 | 19/20 |
| wide1m | 168/172/172 | on | 25,284 | 37.75 | 573.76 | 19/20 |
| shiftwarm | 128/192/192 | on | 25,284 | 33.49 | 525.78 | 20/20 |
| hold1m | 168/172/172 | off | 25,284 | 22.04 | 552.22 | 19/20 |
| shift1m | 128/192/192 | off | 25,284 | 29.91 | 524.85 | 20/20 |

Both fit arms used a 512 MiB limit per spilling rank. The wide,
hold and shift arms used 1,536 MiB. All new sessions completed the
tool call. Each new 1M run left over 92 GiB of available host RAM at
its sampled minimum, with no observed swap writes, direct reclaim,
allocation stalls or OOM kills. The 32K screen and its earlier control
are included in the raw tables. The optional reserved-space control
does not fill a million tokens.

With loans enabled, the 128/192/192 partition put all 5,248 rank-zero
units in VRAM before the first request. The XTXs each still had 5,748
of 7,872 units resident. More work on those cards increased RAM reads.
The first writing request fell from 30.32 to 28.98 tokens/s. Check
identical forced tokens and real loan recall before considering a
change to serving defaults.

## Method

Three tensor-parallel ranks share dense work. The R9700 owns attention,
9,096,377,096 bytes of device KV and the first range of whole experts.
Each XTX owns another range and 12,296 bytes of KV state. The FP8 Engram
tables stay in host RAM (60.24 GiB), host KV is off and the RX 6900 XT
is idle. One client, batch 512, exact TP wire, stock power. See the
[reproduction commands](../../../tools/lab/hy41/README.md#three-card-host-pool-and-kv-pressure-controls-eng37)
and [layout](../../../tools/lab/hy41/hy41-shared.yaml).

Fresh engine and work folder per arm. After warmup, alternate writing
128 tokens and processing 8,584 to 8,588 prompt tokens three times.
The first writing response has a 51-token prompt, the next two have 55.
Heat persists across requests. Report all three runs and use the median
as a summary, without inferring significance from small differences.
The 32K screening arm runs just the first pair. It sets both context
fields to 32,768 and omits the initial host-pool hint. The two eng33
rows reuse prior records from the earlier lab binary. They establish
the original footprint and output, not a controlled speed comparison
between engine builds.

## Why the pools grew

The front measures a common budget before the engine gives each XTX
back 8,674 MiB of unused KV for weights. The engine then computes the
per-rank spill, but distributes surplus host capacity to spare donor
slots. The previous lab guard covered only the common-budget path.
For the per-card trial, limit donor capacity before distributing the
surplus. The lower bound on obligatory spill and the admission checks
stay in force. A pool refusal here is a missed opportunity to move an
expert. The request still runs.

At 1M with 168/172/172 the three initial VRAM counts stayed at
3,816 / 5,620 / 5,620 and host weights at 20.18 GiB. The original
62,796 MiB of host pools included 42,120 MiB of spare capacity. The
512 MiB limit reduced total pools to 22,212 MiB, with 526 and 538
host-slot refusals on the XTXs. Raising the limit to 1,536 MiB cut
these to zero. The 25,284 MiB total saves 36.63 GiB against the original.
Slab-slot refusals stayed at 25 / 69 / 67 as in the original.

The 32K arm did stage prefill. The 1M planner skipped the staging ring
because its common budget predicted 18.81 GiB of 23.97 GiB off-card
before per-card recovery. The engine selects direct reads above two
thirds off-card for single-pass prefill. The multi-rank path disables
next-layer expert prefetch. No prequeue helper ran in these sessions.

## KV pressure

Rank 0 started the first writing request with 6,403 resident expert units
when loans were enabled and 3,914 with the KV loan withheld. The smaller
loan from activation space remained available. In the second writing
request its resident hit rate fell from 98.92% to 79.25% and streamed
expert demand rose from 1.23 to 23.57 GiB. Each XTX still hit over 96%.
The per-rank collective payload remained about 90 MiB. This comparison
isolates the effect of KV lending on short requests. It does not measure
full-length attention, time spent recalling a live loan or the PCIe bus.

## Expert placement

With KV lending disabled, moving 40 experts per layer off the R9700 and
20 onto each XTX changed initial ownership from 168/172/172 to
128/192/192. The number of resident units stayed fixed. Their shares
changed from 55/80/80 percent to 73/71/71 percent of each rank's
experts. In the second writing request the R9700 hit 92.53% and the XTXs
hit 93.29% and 92.89%. The R9700's stream demand fell to 6.29 GiB.
Writing improved 35.7% under this pressure control while prefill fell
5.0%. The first writing request improved from 20.78 to 25.37 tokens/s.
The 192 build passed 20/20, including the previously missed substring,
and the tool request. All three writing texts changed and the scored
first-token distributions changed, so this is not numerical parity.
The generation paths can diverge after a different expert sum. The
runs cannot isolate an exact speedup for identical routed tokens.

## Evidence fields

* [requests.tsv](requests.tsv) gives uncached request lengths and rates.
  Decode is the predicted token rate, prefill the prompt rate. Text
  comparisons use the old arm at the same context length and trial index.
* [ranks.tsv](ranks.tsv) records initial VRAM units and actual host pools
  and KV in bytes. Refusals are cumulative shutdown counters.
* [traffic.tsv](traffic.tsv) subtracts the per-rank counters in loopback
  stats before and after each request, including the short prompt on
  writing trials. VRAM counts are gauges. Stream demand is derived from
  off-card selections. Staged and prefetched bytes overlap with H2D.
* [quality.tsv](quality.tsv) compares the 20 checks with the original
  1M arm. The score columns compare the first generated position only.
  Maximum log probability change uses the intersection of the top five.
* [pressure.tsv](pressure.tsv) starts at launch and samples once a second
  through shutdown for the new runs. Original samples were five seconds
  apart. Swap in and out are system page counters (4 KiB). There was
  only about 70 MiB of free swap at the start, so zero writes alone
  would be weak evidence. Check available RAM, allocation stalls, direct
  scans and OOM kills as well. Empty fields mean unrecorded.
* [scalar.tsv](scalar.tsv) checks signed W4 with E4M3 activations on both
  XTXs for the 192 build. Both passed all 16 row/column combinations,
  maximum relative L2 0.001683 or less against the 0.003 limit. See
  [the earlier 172 checks](../2026-12-30-integrated-hy41/scalar.tsv).
