# IQ8R K-parallel GEMM above 32 rows on gfx1201: fewer waves and rolled group units

Date: 2026-12-22 (AEDT). Patch `rad0112_int8_kpar_launch`, libr4d's `gemm_iq8r_nt_m16` (upstream's
`gemm_i8_kpar_kernel` at the 256 scale group). On the three-card Glimmer profile this GEMM's step on the R9700 rank grew
about 2.4 times from four sessions to five (32 to 40 rows), and the XTX ranks waited for it in the all-reduce.

## Cause

The three- and four-token-tile instantiations (33 to 64 rows) spilled vector registers to scratch at the 8 and 7 waves a
SIMD upstream gives them (99 and 123 VGPR spills, unchained).

## Candidates (spills, KW4 SB256 NT3 / NT4, unchained)

| Form | NT3 | NT4 |
|---|---|---|
| stock | 99 | 123 |
| two 128-K units rolled (unroll 1) | 65 | 75 |
| 6 / 6 waves | 21 | 98 |
| 6 / 5 waves | 21 | 75 |
| unroll 1 + 6 / 6 waves | 0 | 35 |
| unroll 1 + 6 / 5 waves (taken) | 0 | 19 |

NT4 cannot reach zero: at 5 waves it already holds the 256 registers one wave can address.

## Time

R9700, microseconds a call, stock -> taken, weights cold (copies rotated over at least 256 MiB), median of 15 batches.

| N x K | M 32 | M 40 | M 48 | M 56 | M 64 |
|---|---|---|---|---|---|
| 128 x 6656 | 9 -> 10 | 28 -> 12 | 28 -> 12 | 40 -> 18 | 41 -> 18 |
| 1024 x 6656 | 16 -> 16 | 33 -> 17 | 33 -> 17 | 46 -> 24 | 46 -> 24 |
| 2048 x 6656 | 27 -> 27 | 50 -> 29 | 50 -> 28 | 72 -> 35 | 74 -> 35 |
| 6656 x 2048 | 28 -> 28 | 63 -> 29 | 63 -> 29 | 80 -> 33 | 81 -> 33 |
| 6656 x 5120 | 62 -> 64 | 153 -> 64 | 154 -> 65 | 210 -> 72 | 209 -> 72 |
| 6656 x 7424 | 89 -> 89 | 218 -> 92 | 219 -> 92 | 311 -> 103 | 312 -> 103 |
| 6656 x 9984 | 117 -> 118 | 294 -> 120 | 294 -> 120 | 417 -> 130 | 418 -> 131 |
| 10240 x 6656 | 118 -> 118 | 298 -> 121 | 299 -> 121 | 126 -> 124 | 133 -> 133 |
| 14848 x 6656 | 170 -> 169 | 424 -> 172 | 426 -> 173 | 174 -> 172 | 171 -> 172 |
| 19968 x 6656 | 225 -> 226 | 573 -> 229 | 580 -> 230 | 232 -> 235 | 231 -> 231 |

From 8192 rows of N, 49 to 64 rows already take the narrow tile, which is unchanged.

The timed "taken" form rolled the units for every NT >= 2. The patch rolls them for NT >= 3 only, so NT1 and NT2 are
upstream's code exactly (they do not spill) and NT3 and NT4 are the code timed here.

## Bytes

M 1 to 64 on the ten shapes (640 cases): every output identical to stock, and stock identical to the installed library.

## Alternative not taken

Handing 33 rows and up to the narrow tile: 6656 x 2048 and 6656 x 5120 would be up to about 15% faster than the taken
form at 56 and 64 rows (29-31 against 33, 62-64 against 72), but it is two to five times slower below 2048 rows of N and
changes output bytes (240 of 640 cases, same error). A possible follow-up for those shapes alone.

## Harness and limits

As in `docs/evidence/2026-12-22-iq8r-kpar-64-gfx11`: the row is called directly with operands drawn from seeds
(`<dev-root>/tmp/bigcherry/kernel-layout/iq8r/`: `gemm_bench.cpp`, `run.sh`, `out/r97-*.txt`, `var/*.log`). The candidates
were single-unit builds of the final 2.12 source with `rad0112`.

## Engine: Glimmer on two 7900 XTX and one R9700

`glimmer15-tp3-iq8r`, installed 2.12 build against the same build with `libr4d` rebuilt from the patched unit and
`libr3d-bc` with the K-parallel rule of `docs/evidence/2026-12-22-iq8r-kpar-64-gfx11`, four starts in the order stock,
new, new, stock (2026-12-23 00:15 AEDT). Each engine's memory map showed the library files of its own arm.
Milliseconds a decode step and total tokens a second, both starts of an arm:

| Sessions | stock ms/step | new ms/step | stock tok/s | new tok/s |
|---|---|---|---|---|
| 1 | 24.2, 24.2 | 24.2, 24.2 | 134, 136 | 136, 136 |
| 4 | 42.7, 42.7 | 42.7, 42.7 | 298, 298 | 298, 298 |
| 5 | 70.0, 70.0 | 45.7, 45.7 | 229, 229 | 344, 344 |
| 8 | 99.5, 99.5 | 62.3, 62.2 | 257, 257 | 410, 410 |

## Where the change lives now

The same two rules moved out of `rad0112` into `libr4d-bc` (row `gemm_iq8r_nt_m16_bc`, rules in
`components/libr4d-bc/native/r4d_gemm_i8a8.hip.rw`) when the override libraries were split by card.
