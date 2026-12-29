# Three-card exchange at short draft depths

The earlier [exchange grid](grid.txt) favoured eight blocks and eight pieces at 24 and 32 rows. The repeat with the 2140.0.0 release found wins at 32 and 36 rows.

## Method

The GLM15 grid harness used its checksum-verified build from commit `0753e8b94`, two XTX cards followed by the R9700, and no model. Every rank passed 539 byte checks with zero differences. The table gives microseconds, median of 200 back-to-back calls per setting in each order, taking the slowest rank per call. The timed calls used no handshake stamps. They omit the gaps between exchanges during serving. All three forms use 256 threads and width 6,656. The first number in each heading is blocks, the second is pieces.

| Rows | 4×2 forward / reverse | 4×8 | 8×8 |
|---:|---:|---:|---:|
| 8 | 49.360 / 47.740 | 63.880 / 64.640 | 67.520 / 69.180 |
| 16 | 82.700 / 81.720 | 85.000 / 83.780 | 83.840 / 83.000 |
| 24 | 112.381 / 111.881 | 126.801 / 126.400 | 109.080 / 109.380 |
| 32 | 145.041 / 140.441 | 145.420 / 145.241 | 133.741 / 134.160 |

At 32 rows the saving exceeds the repeat difference in both orders. Across roughly 105 exchanges, 6.28–11.30 µs each implies 0.66–1.19 ms in a roughly 36 ms step if all savings survive the gaps. The 40-row diagnostic already loses 10–13%. No interpolation to five or seven clients is justified.

The existing low piece count stops at four and the block count applies across sizes. The 2.14.0 repeat below measures 20, 24, 28, 32 and 36 rows.

## Radiance 2.14.0 repeat

The 2140.0.0 release's native exchange libraries passed 120 byte checks on each of the two XTX cards and the R9700. A separate byte comparison after each timed arm also passed. The host mailbox reported duplex shard weights 64/64/0. All three cards reported the stock power profile.

The grid again used 200 back-to-back calls per arm, taking the slowest rank per call and then the median across calls. The event timestamps came from AQL queue profiling with per-dispatch and kernel stamps off. Each row used 4×2, 4×8, 8×8 and then the reverse order. The table gives forward and reverse medians in microseconds.

| Rows | 4×2 forward / reverse | 4×8 | 8×8 |
|---:|---:|---:|---:|
| 20 | 96.321 / 98.841 | 111.741 / 111.881 | 97.841 / 94.861 |
| 24 | 112.422 / 108.520 | 126.082 / 125.241 | 109.241 / 109.121 |
| 28 | 124.482 / 124.601 | 135.822 / 136.081 | 124.082 / 121.142 |
| 32 | 144.802 / 140.401 | 146.303 / 145.841 | 133.501 / 132.621 |
| 36 | 156.721 / 156.602 | 161.482 / 161.761 | 151.362 / 150.722 |

8×8 wins beyond the larger order-to-order spread in both orders at 32 and 36 rows. The gain at 32 is 7.78–11.30 µs per call, or at most 0.82–1.19 ms across approximately 105 exchanges. At 28, the 0.40 µs forward gain is below the 2.94 µs repeat spread. At 24 the reverse run is slower than 4×2, and 4×8 loses at every measured point. Only 32 rows of the winning interval is within today's 8-client verification ceiling.

## Eight-client serving screen

Both settings used the same private 2140.0.0 build with the optional exchange band. A used the production tuning. B pinned 8×8 at exactly 212,992 elements, equivalent to 32 rows at the Glimmer width. Each stock-power start ran three rounds each of easy prompts and code review, with eight simultaneous clients and 256 output tokens per request. All four starts passed the known-answer check and stopped cleanly. Each B start logged the band on all three ranks.

| Start | Easy decode ms/step | Easy 32-row steps | Code review tok/s | Code review 32-row steps |
|---|---:|---:|---:|---:|
| A1 | 34.341 | 195 / 217 | 154.19 | 0 / 823 |
| B1 | 34.427 | 195 / 217 | 154.35 | 0 / 816 |
| B2 | 34.234 | 195 / 217 | 157.08 | 0 / 737 |
| A2 | 34.428 | 195 / 217 | 156.21 | 0 / 827 |

The first candidate was 0.086 ms slower and the second was 0.194 ms faster. The larger difference between repeats was 0.192 ms. The screen required an improvement larger than that spread in both orders. Code-review throughput stayed within its repeat spread and those rounds never reached 32 rows. Four clients can verify at most 16 rows with the three-token short draft and cannot reach this band. The result closes the size-specific exchange trial.

## Other avenues at 8–32 rows

- **Link.** At width 6,656 a BF16 message moves 0.106–0.426 MB each way. The R9700 showed overlap only beyond about 1.3 MB each way. Even perfect overlap at 32 rows had a ceiling near 3 ms. Close the link probe for this range.
- **Split trunk.** The [GLM15 replay](../../planning/completed/run-glimmer-tp3/GLM15.md) lost 1.9 ms at 48 rows and gained from 56. Today the full eight-client verification has 32 rows. Two halves at 32 were estimated at 41 ms against 38 whole. No fresh replay. Reopen at 56 or more.
- **Local junction.** Across 104 junctions the earlier test lost 56 µs at eight rows and saved 78 µs at 32. Revisit with the next kernel change.
- **IQ8R.** The [GLM11 table](../../planning/active/run-glimmer-tp3/GLM11.md) covers 17–32 rows. Among stable points, native XTX products 6656×1024, 5120×1536, 5120×2304 and 6656×2048 saved 3–8%. Products 3072×5120 and 6144×5120 lost 9–13%, and 6656×7424 and 6656×9984 lost 7–12%. Even the best isolated 8% saving applies only to time spent in those products. No win is established for 8–16 here. Keep upstream pending a general rule that wins overall under GLM11.
