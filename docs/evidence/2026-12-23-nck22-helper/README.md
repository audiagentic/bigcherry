# NemoChonk helper checks

## Q. The cold helper passes paired quality

Use the [same build, calibration, native and stock recordings as H](../2026-12-23-nck22-heat/README.md).
The 16-document comparison disables drafting and uses BF16 KV with 8192 context
and one sequence. Follow [the helper guide](../../guides/RADIANCE_EXTENSIONS.md).
The initial estimate of 5652 reserved units missed the measured reservation by
12. Discard that map. The repeat used 5640 and the sealed ownership matched
the requested cold R9700 slice. The 6900 XT served 399 requests, 110252 rows
and 31132 routes on 642 experts (1.998 GiB). Only the live worker counts.

[Paired results](paired.json) cover 4202 positions. The helper arm had mean KL
0.006391, p99.9 KL 0.13605 and 97.00% top-1 agreement with native BF16. Tail KL
increased from 0.11622 on stock TP3. The paired mean KL and agreement
intervals include zero for both comparisons. The tail is reported separately.

| Control | Mean KL difference [95% interval] | Top-1 difference in percentage points [95% interval] |
|---|---:|---:|
| TP1 | +0.000272 [−0.000104, +0.000686] | +0.143 [−0.555, +0.927] |
| Stock TP3 | +0.000021 [−0.000397, +0.000571] | +0.143 [−0.280, +0.608] |

## F. Screen out both maps for decode

Only 22 trunk layers had R9700 experts unused in all three calibration phases.
Use all 22 in place of the proposed 24. For the concentrated arm use layers
39, 57, 48 and 52. Both maps used 141 MiB for 44 experts. The initial
6441-unit estimate was rejected. All results below use the measured 6023
reservation for the two helper arms. Use the shipped 164/164/184 layout,
full BF16 cache and adaptive MTP 3 as in H, with one start each in table order.
The four-card runs use a head helper. The logs confirm zero moves or staging.

| Placement | Requests | Routes | Greedy solo tok/s | ms/step | Greedy four tok/s | T1 solo tok/s | T1 four tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spread over 22 layers | 302 | 507 | 177.92 | 12.22 | 352.35 | 189.85 | 348.74 |
| On four layers | 580 | 1343 | 170.43 | 11.85 | 345.93 | 188.02 | 351.30 |
| Helper off | 0 | 0 | 188.96 | 11.25 | 385.53 | 207.51 | 391.86 |

Both arms exceed the 3% screen on greedy solo step time. The helper
handled real requests on held-out traffic, so attributing the entire cost
to idle layers would overstate it. This is one screening block. Neither
arm qualifies for deployment. A future candidate must avoid a measured
decode loss even if it clears the 3% screen.

## Gate E repeat check on 2120.9.1

The adaptive window prices steps from observed performance. Different verification
widths can change floating-point rounding at temperature zero, as the startup
warning in Radiance core/sched/scheduler.cpp explains. Repeat the four Gate E
real prompts three times after their first pass, 256 tokens per answer. With
adaptive MTP each round matched 3/4. On the first prompt the counts of
depth-two verification steps were 16, 59, 60 and 67. No prompt tokens were
reused. Fixed depth three and drafting off both matched 4/4 on every repeat.
These are separate within-setting comparisons. They do not guarantee identical
text across settings.

The leased Gate E start script then ran the complete load with the installed
adaptive layout (192.0 real solo tok/s, 417.0 aggregate across eight requests
on four slots, adaptive agreement 3/4). A separate untimed start using
draft-window fixed returned repeat=4/4. Both starts stopped cleanly.
The shipped layout and its timing workload remain adaptive.
