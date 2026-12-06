# RUM26: the W4 many-row forms as a libr2 `moe_gemm_q` row (gfx1030, 2026-12-06 AEDT)

The remote-MoE helper's private W4NL64 many-row kernels are now libr2's `moe_gemm_w4a8_rows` row. "A" below is the
installed bc-radiance-2050.0.0 helper with the private kernels (production on the 6900 XT); "row" is this change. Inputs
are the large-lane captures of `../2026-12-06-rum26-w4-anchor/`.

## Same device code

The two kernels disassembled from the new `libr2.so` and from the 2050.0.0 worker (gfx1030): equal VGPR, SGPR, LDS,
private and spill counts, and equal instructions except PC-relative table offsets and one padding marker.

## What shows the new row ran

`rocprofv3 --kernel-trace` over the replay: each capture above 32 rows launches `lane_moe_rows_w4_outputlane` or
`_quaddpp` (on the expected side of the 309 gate/up and 922 down crossovers) followed by `r2_w4_zero_fill`; the 9-row
capture launches the GEMV.

Matching hashes alone did not show it. The first build's row required all ten schema operands while the helper passes
nine, so it handed every launch to the grouped kernel, and five of seven captures still matched A. The row now admits
nine operands (pinned in `r2_w4_rows_test.cpp`) and prints once when it hands a launch back.

## Replay output hashes

| rows | A | row | grouped `moe_gemm_w4a8` |
|---|---|---|---|
| 64 | a191127dcf568e65 | equal | equal |
| 256 | a258a419588d8408 | equal | a902a8503eaab6fe |
| 393 | 9d91f734be40a2ce | equal | equal |
| 1024 | 621e5cac7d29674f | equal | ee177d4b4cfe6c6d |
| 1728 | d2f7da0915c52d3d | equal | equal |
| 2048 | 58376c1a1a0d2226 | equal | equal |
| 9 | f3085641a3a968ad | ef65c823b2f9ed26 (GEMV, intended) | |

The grouped row's different bytes at 256 and 1024 rows are summation order, not wrong output: both rows pass the host
decode below within its tolerance, and they fold the weight and activation scales in different orders.

## Correctness against a host decode

No stock `rad-kbench` fixture holds `w4nl64a8h`, and the reference cannot lay out this container's table form, so the
check is upstream's `r4d_selftest --case moe_gemm_w4a8`. It looks rows up by name and passes stacked weight planes, so
this used a lab-only libr2 (the new row listed first as `moe_gemm_w4a8`, pointer tables built from the planes) and a lab
copy of the selftest (gfx1030, optional pins, two gate/up shapes with full tiles). Nothing of this is committed.

- The row took 66 launches: gate/up and down, mixed class widths and K, dropped tail slots, 24, 200 and 600 rows.
- 818 checks pass, 15 fail, none on values: 9 expect two dispatches from libr4d's column-tile form and 6 expect its
  down tile to be refused.
- Control, unmodified libr2: 842 pass, 0 fail.

Down launches above 922 rows (quad form) are not in the selftest; the 1728- and 2048-row replays cover them.

## Time

A B A B, 12 replays a capture a process, the first two dropped; GEMM kernel time of both projections, µs.

| rows | A1 | A2 | row 1 | row 2 | row vs A | A/A | zero-fill |
|---|---|---|---|---|---|---|---|
| 9 | 196.9 | 195.9 | 186.8 | 186.4 | -5.0% | 0.5% | none |
| 64 | 1077.0 | 1076.2 | 1090.6 | 1092.8 | +1.4% | 0.1% | 12 |
| 256 | 3057.9 | 3046.9 | 3090.7 | 3106.2 | +1.5% | 0.4% | 15 |
| 393 | 3130.7 | 3131.7 | 3133.8 | 3142.1 | +0.2% | 0.0% | 22 |
| 1024 | 7709.4 | 7564.1 | 7635.5 | 7588.0 | -0.3% | 1.9% | 48 |
| 1728 | 11929.8 | 11871.7 | 12024.8 | 11904.7 | +0.5% | 0.5% | 93 |
| 2048 | 19817.9 | 19891.2 | 19847.8 | 19917.2 | +0.1% | 0.4% | 78 |

The zero-fill is new work the op's semantics require (the private path left those elements unwritten). The kernels
themselves are within about 1% of A, with the sign changing between sessions. The row is 3 to 5 times faster than the
grouped row libr2 selected before (1073 against 4808 µs at 64 rows, 19903 against 65496 µs at 2048).

## 9 to 32 rows

These requests now take the decode GEMV (`gemv_large_rows` 32) instead of the private rows kernels; output bytes change.

| rows | GEMM time, GEMV vs private (two captures) | A/A |
|---|---|---|
| 9 | -5.3%, -7.8% | 0.1 to 2.0% across these rows |
| 16 | -6.0%, -13.7% | |
| 24 | -1.2%, -12.5% | |
| 32 | -4.1%, -1.9% | |

Against the helper's CPU reference on the same operands (`rel_l2`, rows kernels then GEMV, layers 10 and 32): 9 rows
9.65e-4 / 9.65e-4 and 2.77e-4 / 2.77e-4; 16 rows 8.23e-4 / 8.23e-4 and 2.87e-4 / 2.86e-4; 32 rows 1.29e-3 / 1.20e-3 and
1.34e-3 / 1.24e-3.

## Real engine starts and Flash-Next, old against new

`flashnext-parity.sh measure`, A B A B, one launch each, all four cards; A = installed bc-radiance-2050.0.0, B = this
change (its lane build, the release's configs, the same heat file). Four of four engine starts reached ready and served
the whole workload; the B manifests name the new build's runtime home, and no launch printed the row's hand-back line.

| metric | A1 | A2 | B1 | B2 | B vs A |
|---|---|---|---|---|---|
| cold TTFT s | 10.36 | 10.10 | 10.21 | 10.39 | +0.6% |
| 8-session TTFT s | 28.66 | 28.04 | 27.98 | 27.70 | -1.8% |
| document prefill tok/s | 3528 | 3648 | 3687 | 3682 | +2.7% |
| long-7 prefill tok/s | 2360 | 2355 | 2447 | 2399 | +2.8% |
| long-8 prefill tok/s | 2421 | 2377 | 2408 | 2434 | +0.9% |
| decode, 1 stream, ms/step | 24.53 | 24.52 | 24.51 | 24.51 | -0.1% |
| decode, 6 streams, ms/step | 47.72 | 48.77 | 45.94 | 46.36 | -4.3% |
| 8 sessions, ms/step | 26.74 | 26.21 | 26.02 | 26.12 | -1.6% |

`results compare` of B against a baseline of A's two launches passes every gated metric. No gain is claimed: the A
launches differ from each other by up to 3%. Draft acceptance moved between builds at 6 streams (A 0.661, 0.668; B 0.705,
0.718) and on long-8 (0.676 to 0.623), and was equal at 1 stream (0.759); it is reported, not gated.

Against the stored 2050.0.0 anchor, taken the same morning, the unchanged release (A) reads 1.3 to 4.2% worse on every
prefill and TTFT metric, so that anchor did not reproduce later in the day and the same-session A is the comparison.
