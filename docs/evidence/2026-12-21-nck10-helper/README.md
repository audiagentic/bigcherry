# Nano helper ownership and quality

Historical development record from the 2.11 experiments. Commands and candidate names refer to the experimental branch. See the [release measurements and final quality decision](../2026-12-22-nemochonk/README.md) for deployment.

After the hybrid layer-map fix in f836bd309, the RX 6900 XT completed
the full budget sweep. These are managed quality jobs on B with
164/164/184 experts, BF16 cache, exact wire and no draft. The three
engine ranks hold the same logical spans throughout. Each trial used a
fresh owner under the whole-GPU lease. Compare 7,104 positions against
the helper-off TP3 control. See the [commands and checks](../../guides/RADIANCE_EXTENSIONS.md#isolate-the-cache-and-helper-effects).

| GiB | Owned slots | Routes | Mean KL | p99.9 KL | Top-1 | PPL ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 642 | 96,051 | 0.005897 | 0.114482 | 96.13% | 1.000224 |
| 4 | 1,285 | 196,441 | 0.006277 | 0.116925 | 96.04% | 0.998446 |
| 6 | 1,927 | 274,816 | 0.006308 | 0.139300 | 96.04% | 0.999427 |
| 8 | 2,570 | 377,197 | 0.006439 | 0.107881 | 95.93% | 1.000032 |

The final worker in each run served 112 requests and 199,024 token-layer
rows. Exclude measurement workers, which quit after planning. The worker's
zero compute-time counter is unusable for estimating speed. All four
comparisons fail the incremental BF16 gate. The serial TP3 control itself
has [fresh-process drift](../2026-12-21-nck-replay/README.md), so these
differences cannot be attributed entirely to helper arithmetic.

The owner reserved 5,652 units at the front of the ranking. High-ID-first
order put all 5,152 R9700 experts inside that reservation. Its mover held
5,184 slots including 32 shadow slots throughout. Rank 0 held 4,624.
Rank 1 dropped from 4,624 to 3,982 / 3,339 / 2,697 / 2,054. Each reduction
matches the final worker's owned count exactly. No R9700 space was released
for KV. Keep helpers disabled for serving.

## Targeting the R9700

Repeat B with the same 2 GiB helper budget. Seed the measured 5,652-slot
engine reservation with XTX experts first, then select R9700 experts
using the observed layer map. The final map contains 642 entries, all
IDs 489–511. The released engine slots were 0 / 0 / 642. The helper
served 112 requests, 199,024 token-layer rows and 81,543 routes.
This frees 2,145,779,712 weight bytes on the KV owner before overhead.
Measure the resulting KV allocation separately.

Against the matched helper-off B recording, mean KL was 0.006376,
p99.9 was 0.128927, top-1 was 96.11% and PPL ratio was 0.998034.
Changing the placement solved the ownership problem. Quality remains
outside the incremental band.

### Matched wall control

Use the same build with four slots, 262,144 context per slot. These are
single observations. Each owner reported 1,048,672 tokens of KV on rank
2 with the same configured ceiling. Both arms released exactly 642 slots
from rank 2. Record the reservation again for every arm. The wall runs
reserved 6,441 and 6,419 units respectively, so the fixed ranking with
a 5,652-unit prefix actually placed IDs 460–483 and 461–484 on the worker.
The quality map above covers different IDs.

| Arm | 6900 XT | Single tok/s | Four tok/s | 8K first s | 32K first s | Worker calls | Routes |
|---|---|---:|---:|---:|---:|---:|---:|
| A | off | 127.31 | 347.77 | 3.566 | 14.316 | 0 | 0 |
| A | fixed order | 33.64 | 65.57 | 5.999 | 23.301 | 9,465 | 670,702 |
| B | off | 128.34 | 346.13 | 3.581 | 14.427 | 0 | 0 |
| B | fixed order | 35.24 | 65.90 | 5.642 | 23.331 | 9,251 | 680,231 |

Reject this fixed placement for serving. Timing the same workload used
to choose cold experts gives an optimistic result. Keep a separate
corpus for testing how the seed transfers to different requests.

### Single worker check

Rebuild the worker with the scalar reference against the same helper
libraries. Use the 2 GiB head manifest, layer 5 and four remote routes
per token. Check 100 synchronous repeats per size. All returned the
same bytes for each input. Compare the first result with the scalar
reference after weighted gather. The lease covered the entire sweep.

| Rows | p50 µs | p95 µs | Relative L2 |
|---:|---:|---:|---:|
| 1 | 678 | 755 | 0 |
| 4 | 1,320 | 1,379 | 0 |
| 16 | 1,868 | 1,909 | 0.00005352 |
| 128 | 3,991 | 4,025 | 0.00003729 |
| 512 | 14,732 | 15,843 | 0.00001905 |

These timings include the worker lane from host publication through
synchronization. They exclude producer work and the engine join. The
synthetic route count per token can exceed that seen by the helper
during generation. Use the [comparison commands](../../guides/RADIANCE_EXTENSIONS.md#isolate-the-cache-and-helper-effects)
for new worker backends.

## Measured cold placement

Use A's audited 41,078 prefill, 1,298 decode and 302 mixed tokens.
Give each phase equal total weight after normalization. Pick the
642 least-used R9700 cells after the observed XTX reservation. Keep
the same selection for A and B. Recompute the ranking prefix for
6,441 reserved units in A, 6,419 in B and 5,652 in the B quality run.
Require the emitted owner map to match the exact expected set.

| Layout | Single tok/s | Four tok/s | 8K first s | 32K first s | Worker calls | Routes |
|---|---:|---:|---:|---:|---:|---:|
| A | 115.76 | 274.19 | 3.736 | 16.961 | 608 | 1,469 |
| B | 114.75 | 316.19 | 5.521 | 14.460 | 597 | 1,514 |

Both verified maps released 642 slots on rank 2. Each rank reported
601 dispatches with zero staging, promotions or demotions. Both runs
allocated 1,048,672 KV tokens at this ceiling. This is a fresh replay
of the calibration workload. The seed substantially reduced handoffs
but lost throughput against helper-off in both layouts. These single
observations give no basis for enabling the helper at this capacity.

On the separate four-document B check the same 642 cold cells mapped
to the 6900 XT. The previous trace predicted 29,305 routes. The worker
reported 29,300 across 94 calls and 166,935 token-layer rows. Relative
to the matching B helper-off run, mean KL 0.004751, p99.9 0.079341,
96.7624% top-1 and PPL ratio 1.000640 fail mean and agreement. The
baseline has its own repeatability problem, so the full difference
cannot be attributed to moving the experts.

## NCK17 single XTX screen

A private gfx1100 MX format declaration enabled one native XTX worker
with R9700 TP1. No release profile changed. The owner reserved 6,880
cells, then assigned the next 642 in equal-phase Nano heat order.
The four-document replay predicted 77,146 selections. The worker
served 77,109 in 112 requests. This deliberately small 2 GiB screen
left 6,814 cells beyond the reservation and worker. It streamed from
host. Against the undrafted R9700 control, mean KL 0.006100,
p99.9 0.141290, top-1 96.0867% and PPL ratio 0.999661 fail quality.

On the resolved worker role, repeat a synthetic layer 5 request with
four remote routes per row 100 times. These times exclude producer
work and concurrent link contention. The largest observed relative
L2 against the scalar reference was 0.000578.

| Rows | Median µs | p95 µs |
|---:|---:|---:|
| 1 | 165.23 | 189.87 |
| 4 | 163.94 | 329.94 |
| 16 | 426.85 | 887.24 |
| 128 | 3025.73 | 3141.83 |
| 512 | 6169.30 | 6379.63 |

## NCK17 two XTX workers

Use the R9700 as the only engine and set each gfx1100 head budget to
17 GiB. Keep the Nano heat, BF16 KV, IQ8R head, 2,048-row chunk and no
drafting. The owner generated new manifests for the 8K quality and
four-slot wall runs. Both reserved 32 shadow slots inside the quoted
engine capacity. At 3.1875 MiB per expert this left 102 MiB of experts
in host memory even though the logical assignments covered the trunk.

Quality reserved 7,354 units. Each worker got 3,491 trunk and 256
inactive draft cells. The separate histogram predicted 289,071 and
290,750 routes. The workers served 288,999 and 290,587 across 112
requests each. The mover recorded no staging or swaps. Mean KL
0.006171, p99.9 0.195434, 95.89% top-1 and PPL ratio 0.998781
against TP1 fail NCK07.

Wall reserved 5,447 units. The XTX cards held 4,445 and 4,444 trunk
experts plus 256 inactive cells each. The worker totals were 742,202
and 766,126 routes across 12,894 and 12,870 calls. The engine allocated
1,048,640 BF16 tokens in 9.14 GiB across four 262,144-token slots.
The mover recorded 603 dispatches, 53 promotions and 53 demotions,
zero staged. This is a throughput diagnostic with host activity.

| Layout | Single tok/s | Four tok/s | 8K first s | 32K first s |
|---|---:|---:|---:|---:|
| A staged | 128.72 | 360.38 | 2.881 | 12.025 |
| B staged | 129.35 | 360.22 | 3.004 | 12.147 |
| C two XTX | 48.80 | 159.90 | 2.142 | 8.689 |

These are separate single runs. C leads on long prompt processing.
B saves about 12.8 ms per generated token for one client. At 32K
the observed first-token lead of 3.46 seconds would be consumed
after roughly 271 generated tokens if the short-context rates held.
Measure at depth before using that estimate for routing.

### Flash Next combine and fourth-card comparison

Use `nck17_layout.py` with the same calibration and `--combine`.
For the first arm use `--budget-mib 17408`. The sealed helper ownership
digests matched C without combine. Then use `--budget-mib 10240
--tail-mib 10240`. Both arms kept 5,447 reserved units and the same
1,048,640-token capacity. Each used eight combine CPU threads for
steps with at least 256 rows. All short arithmetic checks returned 4
and stopped.

| Layout | Single tok/s | Four tok/s | 8K first s | 32K first s | Combine steps | Combine CPU ms |
|---|---:|---:|---:|---:|---:|---:|
| C two XTX, combine | 48.94 | 159.20 | 2.102 | 8.542 | 588 | 120.8 |
| C two XTX and 6900 XT, combine | 48.42 | 150.63 | 2.061 | 8.328 | 588 | 134.1 |

The four-card owner selected 3,212 active experts on each XTX.
Its tail included 2,465 active cells and 512 unused draft cells.
The 6900 XT worker reported 7.673 GiB in the runtime map after
excluding the draft layer. The XTX workers served 729,448 and
753,692 routes. The 6900 XT served 20,009 routes across 1,713
requests. The calibration predicted 18,420 prefill and 576 decode
selections for the tail. The wall test adds the owner canary and
allows generated tokens to vary. Do not expect an exact count.

The engine still reported 102 MiB of host experts, 50 and 55
promotion/demotion pairs respectively, with zero staged. The owner
uses the nominal expert plane after KV and fixed costs. The mover
also reserves swap space inside this plane. Account for the measured
spare bytes before using that estimate as a residency guarantee.

The extra card saved 0.214 seconds on this 32K prompt, lost 5.4%
of four-client decode and added no KV here. The two runs changed
both the card count and the head budgets to force real tail traffic.
This is a layout comparison. Repeat it on an independent mixed
workload before attributing the small prefill difference to hardware.
The combine variants have no separate TP1 quality pass.

## Equal-budget 6900 XT comparison after the XTX wait correction

Use `nck07_trial.py --mode helper --arm three --experts 164 --helper-compare
--helper-layout STATS --helper-reserve 5652` with the model, build, corpus
and output flags in the lab guide. For separate leases, run the same
`trial` function once for each arm and reuse the off recording. Use the
staged development rebuild in the [reference check](../2026-12-21-nck-replay/README.md#development-rebuild-and-native-trunk-reference-2026-12-22).
Keep the IQ8R model, 164/164/184 experts, BF16 cache and four-document
corpus fixed. Select using the earlier pair-layout phase counts. Both
2 GiB maps matched their sealed assignment and released 642 R9700
slots, zero XTX slots. The following measurements are relative to
the identical no-helper B layout.

| 6900 XT placement | Layers | Requests | Input rows | Routes | Mean KL | p99.9 | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Globally cold | 24 | 94 | 166935 | 29332 | 0.004710 | 0.098356 | 96.495% | 1.000708 |
| Cold by layer | 4 | 16 | 28432 | 81498 | 0.005304 | 0.148470 | 96.523% | 1.000004 |

Held-out counts predicted 29,305 and 81,464 routes. Grouping reduced
handoffs but increased work per handoff. Neither passed incremental
quality. Keep the helper off. These runs measure accuracy and actual
placement, with no throughput claim.

On the same B control, switching only to BF16 keys and INT8 values
gave 0.006474 mean KL, 0.166199 p99.9, 96.016% agreement and 0.997926
PPL ratio. All three NCK04 thresholds failed on 7,104 positions.
Retain BF16. This is a short-corpus rejection before any further
1M mixed-cache qualification.
