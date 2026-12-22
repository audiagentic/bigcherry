# Nano at four and eight sessions

Radiance 2.12, stock power, two gfx1100 XTX cards and a gfx1201 R9700. Keep layout A, the 164/164/184 split, BF16, block verification, coupling and hybrid lookup. The 6900 XT stays idle. Each timing uses the [six-prompt harness](../../../tools/lab/radiance/nck18_mtp.py) with 128 output tokens, three repetitions per cell and no other clients. The medians below include prompt time. The eight-slot experiment uses 131072 tokens per slot to keep the same aggregate budget. No expert promotions occurred.

## Where eight sessions lost time

With three drafts and the current token, four clients need up to 16 token rows. Each row routes to ten experts. The original gfx1100 dot2 path stopped at 160 expert rows, sized for that four-client experiment. At eight clients a full step uses 320. The launcher already selects the small path through 64 token rows, but both dot projections dropped to generic code after 16. No dot buffer is sized by the old cutoff. Workgroups index the actual routed rows. Keep the shape, layout, scale, chain and partition checks and share the router limit between both projections and the grouped launcher.

One XTX, matched routing, fused up plus sorted down times in microseconds from the unit harness. The absolute sums describe the synthetic routing, not a complete model step.

| Routed rows | 160 | 170 | 320 | 640 |
|---|---:|---:|---:|---:|
| Original | 830 | 3575 | 4173 | 4307 |
| Wider dot2 | 812 | 883 | 1613 | 3129 |

161 is invalid at top-10 and returned a shape error. The first legal size above 160 is 170. Across 54 checks of original, widened and generic dispatch the maximum relative L2 error against the reference was 0.0000476. The separate BF16 GDP N40 K3072 screen passed six cases. Switching from m16 to m64 reduced time from 6.08 to 4.21 microseconds.

## Independent changes

Each triple gives aggregate tokens/s with one, four and eight clients on eight slots. Fixed and adaptive windows have the same ceiling of three. The combined confirmation uses `prefill-interleave: "auto:1"`. The other three use the default. Use the separate mixed-load comparison below to distinguish the interleave effect.

| XTX path | Window | Greedy | Temperature 1 | Greedy ms per decode step |
|---|---|---|---|---|
| Original | Fixed | 185.56 / 340.00 / 278.54 | 198.36 / 352.11 / 276.00 | 11.44 / 19.61 / 50.57 |
| Original | Adaptive | 187.14 / 374.67 / 427.75 | 195.10 / 370.57 / 372.63 | 11.38 / 16.76 / 23.52 |
| Wider | Fixed | 184.84 / 345.51 / 416.40 | 194.82 / 347.42 / 422.03 | 11.42 / 19.74 / 30.98 |
| Wider | Adaptive | 186.18 / 360.31 / 470.85 | 191.23 / 376.57 / 467.65 | 11.40 / 16.99 / 20.91 |

The adaptive scheduler uses the measured cost and acceptance. Mean verified drafts fell from 3.00 to 2.10 to 1.33 in the combined greedy run. At eight, steps emitted 13.67 tokens instead of 16.48 but took 59% less time. Sampled solo on eight slots fell 3.6% in this comparison. Sampled outputs vary across runs. With a ceiling of five the same adaptive eight-slot test measured 178.53 / 366.80 / 459.99 greedy and 193.40 / 354.99 / 446.88 sampled. The extra drafts lengthened the solo step to 12.61 ms and slowed both eight-client runs. Keep the ceiling at three.

The four-slot confirmation below used the full per-session budget.

The four-slot confirmation at 262144 tokens per slot measured 186.27 / 375.66 greedy and 206.62 / 373.76 sampled. A cold 250000-token whole-record prompt (seed 7193) recovered all three facts in 124 output tokens. End-to-end time was 101.07 seconds. A cold 34304-token prompt took 13.66 seconds. Its return reused 32768 tokens in VRAM and took 1.02 seconds. The answers agreed on all three codes but generated 74 and 80 tokens respectively.

## Mixed load

On eight slots with the wider kernel and adaptive MTP, start four 768-token streaming chat completions. After eight nonempty events from each, add a 34304-token prompt with 32 output tokens. Repeat with a distinct prompt. Measure intervals between nonempty streaming events that overlap the incoming prefill. One event may include multiple tokens.

| Interleave | Busy chunk | p95 gap, ms | Maximum gap, ms | Incoming first token, s |
|---|---|---|---|---|
| auto:0.25 | auto | 766 / 769 | 775 / 775 | 16.65 / 16.74 |
| auto:1 | auto | 34 / 33 | 777 / 776 | 19.74 / 19.81 |
| auto:1 | 512 | 24 / 23 | 440 / 439 | 24.25 / 23.64 |

Give active replies more decode time with auto:1. This costs the incoming prompt about three seconds and still allows isolated long pauses. Limiting chunks to 512 reduced the maximum pause but added about four more seconds. Keep automatic chunks.

## Quality and provenance

The [paired gate](README.md) with MTP off reproduced the stock top entries byte for byte on the 16 original documents. Their long prefill shapes give little coverage of the changed dispatch. Repeat with the first 140 characters per document, 27–45 tokens each, four fresh recordings (native, TP1, original and wider TP3), 509 scored positions. Both TP3 versions passed. The wider version matched native on 94.89% versus 94.30% for original TP3. Its paired mean KL difference from TP1 was −0.000772 (95% interval −0.002329 to +0.000937), top-1 +2.16 percentage points (+0.41 to +3.92). Tail KL p99.9 rose from 0.163 to 0.214 on this small set. The highest KL was at math-3 position 23 where both still picked the native top token.

The 96-token greedy control agreed on stock with adaptive drafting. Both wider runs first diverged from stock at zero-based position 53. Stock preferred “ n” to a space by 0.079 log probability. The wider path picked the space. Changing projection reduction order can alter routing. The adaptive scheduler can also change greedy results when verify widths change. These tests do not establish exact token identity.

The isolated comparison used build `71e234485104cbefa3a231de3f503658` with a private relink of only the XTX MXFP4 unit. Original and wider libr3d-bc SHA-256 values were `a80bf9b1260038d6d2f4223b1c332f06f6dde31d0a259f746ba21e842240b37c` and `7857a7ee40d076997a0db71ba9d00b204996f280636ee1820a18d8b0259a148e`. The trial compared token rows to 64 after division by top-k. The shared production bound uses the equivalent routed-row product for validated inputs. No other rank changes provider.

## Integrated confirmation

Production lane `ad446ba8b640dec321c82ba7244573f6` from commit `e1dc2446c` uses the shared bound and includes the subsequent R9700 IQ8R change. The full and short paired quality measurements reproduced the reported scores. The XTX library had zero outstanding LDS stores at barriers across 5538 functions checked. These medians include three repetitions per cell. Use the matching [raw counters](adaptive.jsonl) with trial names prodadapt4v2 and prodadapt8v2.

| Slots | Active clients | Greedy tok/s | Sampled tok/s | Mean greedy verify depth | Greedy ms/step |
|---|---:|---:|---:|---:|---:|
| 4 × 262144 | 1 | 184.71 | 194.87 | 3.00 | 11.42 |
| 4 × 262144 | 4 | 365.52 | 368.27 | 2.12 | 17.18 |
| 8 × 131072 | 1 | 184.40 | 193.23 | 3.00 | 11.44 |
| 8 × 131072 | 4 | 368.87 | 367.57 | 2.11 | 17.07 |
| 8 × 131072 | 8 | 476.78 | 464.50 | 1.38 | 21.31 |

The integrated four-slot trial took 101.72 seconds including 124 output tokens on the cold 250000-token whole-record probe. VRAM reuse shortened the 34304-token probe from 13.69 to 1.03 seconds. All answers included the three requested codes in order. No expert promotions were observed. The sampled solo result is slightly lower than the earlier control. Use repeated matched workloads before assuming a benefit at one client.

Two early measurement attempts stopped when counters read by separate HTTP requests differed. Both parsers agreed on each shared snapshot. Use the depth counts from the same metrics requests as the other counters. The independent poll in the raw data illustrates why separate reads can differ.
