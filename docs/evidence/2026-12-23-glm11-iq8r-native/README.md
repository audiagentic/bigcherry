# GLM11: native gfx11 IQ8R gemm for 33-64 rows of A (not merged)

Question: can a self-contained gfx11 kernel (`libr3d-bc/gemm_iq8r.hip`, token-tile count as the parameter, no shim) replace the launch of the
`gemm_iq8r_nt_m16_bc` row for 33 to 64 rows with no regression?

Method: one 7900 XTX (gfx1100), the row called through the built plugin, against `libr3d-bc` built from the same tree without the change. 25 served shapes.
Bytes and error against the exact reference: every M from 33 to 64. Time: one process per shape, M = 33, 40, 48, 49, 56, 64, five rounds alternating the
order of the two builds (a first pass with all shapes in one process gave per-shape ratios that changed with the shape list, so it decides nothing).

## Result

- Bytes: identical at all 800 points (25 shapes, M 33..64); controls at M 8 and 32 identical. Error therefore unchanged.
- Resources: no spill, no private memory, LDS as today's; VGPRs 192 / 246 (3 / 4 tiles) against 194 / 248.
- Dispatch: both builds launch one kernel of four waves over K with a 256-wide scale group for the slow shapes (runtime log), so the gap is not a different
  K split or wave count.
- Time (`timing-committed.csv`): total per M is faster, M 33 -17.7 %, 40 -6.5 %, 48 -1.0 %, 49 -2.1 %, 56 -1.5 %, 64 -0.6 %. Slower in every round
  (native minimum above today's maximum): 256x5120 at M 48 by 53 %; large shapes at M 40 and 48 by 2 to 9 %; M 49..64 by up to 1.9 %.
- One change tried: the per-group row exchange through `ds_bpermute`, as today's kernel does (`timing-lds-exchange.csv`): not better (256x5120 M 48 +57 %,
  8192x5120 M 48 +11.5 %). Reverted.

The stop rule (no served shape slower) is not met, so the kernel is not merged and 17..32 rows are not written.

Open: the outlier. 256x5120 is 16 blocks, about one wave per SIMD, where the time follows one wave's latency; today's kernel issues its matrix
instructions interleaved with the waits for its loads, the native one waits for more of them first. This is a reading of the disassembly, not a measurement.

## Load-order variants (`timing-load-order.csv`)

A second reader of the disassembly found the native 3-tile kernel waits for more loads before its first matrix steps than today's. Three variants, one
process per shape, five rounds with the order of builds rotating, M = 33, 40, 48 at seven shapes; bytes identical to today's in all of them:

- A: a scheduling barrier after each tile's matrix steps.
- B: A, and the next tile's activation is requested only after this tile's matrix steps.
- D: each activation load directly before its two matrix steps, with the barrier.

B removes the narrow outlier (256x5120 and 512x5120 at M 48: from about +50 % to +3 and +5 %, inside today's spread) but is slower than today on large
shapes (up to 7 %). A and D keep the outlier (D: +67 %). 8192x5120 at M 48 is +15 % in every variant, so it has another cause. No variant meets the stop
rule; today's row stays.

## Weight exchange through the LDS permute unit (`timing-lds-weight-exchange.csv`)

The current form of the kernel: the weight halves are exchanged with `ds_bpermute` (as today's kernel does) instead of `permlanex16`. Full check, 25 shapes,
one process per shape, five alternating rounds: bytes identical at all 850 points; M 48 to 64 no point slower than today's in every round; M 33 two points
slower (up to 6 %), M 40 four (up to 14 %, large shapes); total per M 1.7 to 15 % faster. 8192x5120 at M 48 is no longer slower. The stop rule is still not
met at M 33 and 40.
