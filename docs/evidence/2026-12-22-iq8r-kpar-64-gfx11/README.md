# IQ8R GEMM above 48 rows on gfx1100: stay on the K-parallel tile

Date: 2026-12-22 (AEDT). Rows `gemm_iq8r_nt_m16_bc` (and the other users of upstream's launcher at the 256 group) in
`libr3d-bc`. Change: one `.rw` rule. Upstream hands 49-64 tokens of a weight with 8192 rows or more to the narrow tile; at
IQ8R's 256 group the 256-group K-parallel tile is now kept. On the three-card Glimmer profile that hand-over was a step of
this GEMM going from 7.7 ms at 40 rows to 33.5 ms at 64.

## Time

One 7900 XTX, microseconds a call, installed bc-radiance 2.12 `libr3d-bc` (stock) to this build (new), weights cold (copies
rotated over at least 256 MiB), median of 15 batches.

| N x K | M 48 | M 56 | M 64 |
|---|---|---|---|
| 10240 x 6656 | 115 -> 115 | 382 -> 147 | 375 -> 146 |
| 14848 x 6656 | 164 -> 162 | 662 -> 202 | 663 -> 202 |
| 19968 x 6656 | 208 -> 208 | 744 -> 265 | 749 -> 264 |

At M 24 to 48, and at N 128, 1024, 2048 and 6656 (K 2048 to 9984) for M up to 64, the launch is unchanged; the two
libraries measured within about 10% of each other there, which is the spread between runs.

## Bytes and accuracy

M 1 to 64 on ten shapes (640 cases): 592 outputs are byte-identical. The 48 that differ are exactly N >= 8192 with
M 49 to 64, where the tile changes (the two tiles sum in a different order). Against a double-precision reference of the
same operands those 48 have the same error before and after: relative rms 1.65e-3 to 1.66e-3, new/stock 1.0000 for both
rms and largest error.

A side effect: a session's greedy text no longer changes tile when a sixth or seventh session joins the step.

## Harness and limits

A small harness calls the registered row directly (`<dev-root>/tmp/bigcherry/kernel-layout/iq8r/`: `gemm_bench.cpp`,
`run.sh`, `out/xtx-*.txt`); `rad-kbench` cannot ask for M 40 or 56 or for a chosen N. Operands are drawn from seeds, not
read from a model. The gfx1201 (R9700) part of the same profile, register spills above 32 rows, is not addressed by this
change.

## Engine: Glimmer on two 7900 XTX

`glimmer15-tp2-xtx-iq8r`, installed 2.12 build against the same build with only `libr3d-bc` replaced, four starts in the
order stock, new, new, stock (2026-12-23 00:00 AEDT). Each start decodes 1, 4, 6, 7 and 8 sessions at once. Milliseconds
a decode step and total tokens a second, both starts of an arm:

| Sessions | stock ms/step | new ms/step | stock tok/s | new tok/s |
|---|---|---|---|---|
| 1 | 26.8, 26.8 | 26.8, 26.8 | 120, 120 | 121, 119 |
| 4 | 36.9, 36.9 | 36.9, 36.9 | 316, 316 | 287, 315 |
| 6 | 46.1, 46.2 | 46.1, 46.2 | 404, 402 | 403, 402 |
| 7 | 80.9, 81.1 | 54.9, 55.0 | 212, 210 | 401, 402 |
| 8 | 83.3, 83.5 | 57.1, 57.1 | 300, 299 | 441, 437 |

The one low four-session rate (287) has the same step time as the others: that start accepted fewer draft tokens a step
(2.65 against 2.92).
