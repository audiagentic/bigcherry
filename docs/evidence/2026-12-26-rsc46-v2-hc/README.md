# V2: libr3d's E4M3 gated-residual rows served from libr3d-bc (GLM11 C1, RSC46)

`libr3d-bc` compiles `libr3d/r3dh_hc_read.hip` as it is (gfx1100) and registers `hc_read_e4m3_bc` and
`hc_write_read_e4m3_bc` with libr3d's constraints, hooks, shapes and chain answer. Our capped build of libr4d's unit and
the row `hc_read_e4m3_general_bc` are removed.

## Why the rows stay in libr3d-bc

The gfx1100 kernel lists name `libgeneric_gfx11` before `libr3d`. Without rows of this name in `libr3d-bc` the band would
not reach libr3d's rows.

## Device code

Build `cc11f543965a638790dd21c5fccaf318`, gfx1100 code objects of `libr3d.so` and `libr3d-bc.so`: of 69 gated-residual
kernel names in both, 68 have identical code and descriptor. The one that differs is a `hc_write` kernel, which these rows
do not launch.

## rad-kbench, one 7900 XTX

Same build and cases, order a b b a; a = `libr3d-bc` first, b = `libr3d`'s own rows. Device microseconds a launch (mean of
two). All 24 `hc_read` and 5 `hc_write_read` cases pass against `libref`, with the same error in a and b. Every time is
within 0.7 % of libr3d's.

| M, `hc_read` without injected gains | V2 | libr3d |
|---:|---:|---:|
| 1 | 15.02 | 15.02 |
| 2 | 15.82 | 15.82 |
| 4 | 18.63 | 18.62 |
| 8 | 22.06 | 22.09 |
| 16 | 23.63 | 23.59 |
| 32 | 34.22 | 34.37 |
| 64 | 49.95 | 50.05 |
| 128 | 86.88 | 86.73 |
| 256 | 108.00 | 107.84 |
| 512 | 146.31 | 146.75 |
| 1024 | 239.09 | 238.97 |
| 2048 | 480.46 | 480.88 |

## Row selection

Card-free, against the build of the branch point: only `hc_read_e4m3_general_bc` is removed. The Qwen4 graphs' `hc_read`
bands without injected gains move to `hc_read_e4m3_bc`; the others keep their row names. No other row's fields change.

## Served run

Production Qwen4 on two XTX, order W U U W (W = V2, U = `main` 5ff819390), by bigcherry-4. No faults. Known keys 5 of 5 in all eight requests of the check
start.

| start | 4 x 2048 tokens, median gap ms | tokens/s | cold 128 tokens, ms (median of 10) | cold 32K, ms (3) | 32K as eighth, s (3) |
|---|---:|---:|---:|---|---|
| W | 13.604 | 1056.6 | 54.35 | 8608, 8591, 8606 | 9.69, 9.97, 10.54 |
| U | 13.675 | 1050.2 | 54.80 | 9293, 9306, 9302 | 10.15, 10.28, 10.08 |
| U | 13.655 | 1041.6 | 54.85 | 9343, 9326, 9337 | 10.14, 10.30, 10.42 |
| W | 13.576 | 1056.3 | 54.45 | 8607, 8605, 8599 | 9.60, 9.94, 9.91 |

V2 against `main`: gap -0.6 %, cold 128 tokens -0.7 %, cold 32K 0.72 s sooner. Limits set before the run (gap at most +1 %, cold 128 at most +1 %, cold 32K not
later): passes.
