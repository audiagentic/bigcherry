# Three-card exchange at short draft depths

The [exchange grid](grid.txt) favours eight blocks and eight pieces at 24 and 32 rows. Keep the current grid until the 2.14 check. On either side of those two points the same change can cost time.

## Method

The GLM15 grid harness used its checksum-verified build from commit `0753e8b94`, two XTX cards followed by the R9700, and no model. Every rank passed 539 byte checks with zero differences. The table gives microseconds, median of 200 back-to-back calls per setting in each order, taking the slowest rank per call. The timed calls used no handshake stamps. They omit the gaps between exchanges during serving. All three forms use 256 threads and width 6,656. The first number in each heading is blocks, the second is pieces.

| Rows | 4×2 forward / reverse | 4×8 | 8×8 |
|---:|---:|---:|---:|
| 8 | 49.360 / 47.740 | 63.880 / 64.640 | 67.520 / 69.180 |
| 16 | 82.700 / 81.720 | 85.000 / 83.780 | 83.840 / 83.000 |
| 24 | 112.381 / 111.881 | 126.801 / 126.400 | 109.080 / 109.380 |
| 32 | 145.041 / 140.441 | 145.420 / 145.241 | 133.741 / 134.160 |

At 32 rows the saving exceeds the repeat difference in both orders. Across roughly 105 exchanges, 6.28–11.30 µs each implies 0.66–1.19 ms in a roughly 36 ms step if all savings survive the gaps. The 40-row diagnostic already loses 10–13%. No interpolation to five or seven clients is justified.

The existing low piece count stops at four and the block count applies across sizes. After the upgrade, repeat at 20, 24, 28, 32 and 36 rows. Use measured winning endpoints only and confirm in serving before adoption.

## Other avenues at 8–32 rows

- **Link.** At width 6,656 a BF16 message moves 0.106–0.426 MB each way. The R9700 showed overlap only beyond about 1.3 MB each way. Even perfect overlap at 32 rows had a ceiling near 3 ms. Close the link probe for this range.
- **Split trunk.** The [GLM15 replay](../../planning/completed/run-glimmer-tp3/GLM15.md) lost 1.9 ms at 48 rows and gained from 56. Today the full eight-client verification has 32 rows. Two halves at 32 were estimated at 41 ms against 38 whole. No fresh replay. Reopen at 56 or more.
- **Local junction.** Across 104 junctions the earlier test lost 56 µs at eight rows and saved 78 µs at 32. Revisit with the next kernel change.
- **IQ8R.** The [GLM11 table](../../planning/active/run-glimmer-tp3/GLM11.md) covers 17–32 rows. Among stable points, native XTX products 6656×1024, 5120×1536, 5120×2304 and 6656×2048 saved 3–8%. Products 3072×5120 and 6144×5120 lost 9–13%, and 6656×7424 and 6656×9984 lost 7–12%. Even the best isolated 8% saving applies only to time spent in those products. No win is established for 8–16 here. Keep upstream pending a general rule that wins overall under GLM11.
