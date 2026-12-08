# RCS29 S12: the gated-residual rows from a plain-shim copy of libr4d's hc unit

Rows moved into libr3d-bc: `hc_enter_bf16`, `hc_write_bf16`, `mtp_enter_e4m3`, `hc_read_bf16`, `hc_write_read_e4m3`, and a general `hc_read_e4m3` (named `hc_read_e4m3_general_bc`;
`hc_read_e4m3_bc` is the narrower, register-capped Qwen4 row and keeps winning where both match, by declaration order at equal priority).

## Why a second copy of the unit

The existing `hc_read.hip` builds libr4d's `r4d_hc_bf16` with a register cap and a branch-free E4M3 conversion. Against libr3's build of the same unit that differs in 406 of its 512
kernels (hc_enter, hc_write and the bf16 mtp kernels are identical; the E4M3 and read kernels are not). The new `units/hc_pristine.hip` is the same unit through
`bc_gfx11_compat.h` alone, with its extern "C" entry points renamed `_p` so both copies link.

## Evidence

- `unit_asm_compare.py --symbol .` (per-symbol code plus kernel descriptor, cuid/loc/cfi normalised), libr3's build of `r4d_hc_bf16` against `hc_pristine`: 512 of 512 kernels identical
  (run on the built plugin's own hc_pristine object: 512 symbols, 512 identical, 0 differ). An earlier hand compile with the same flags gave the same result.
- Row table against libr4d's descriptors, field by field, with mutation checks per field class (`test_hc_rows_in_libr3d_bc.py`, fixture `libr4d_hc_rows.json`).
- Built-plugin tests of the whole release suite pass against the built plugin and libr3 (659 tests, 7 skipped for no card or tool).
- libr4d answers concurrent 0 for every hc_/mtp_enter row; chain 2 for hc_enter_bf16, mtp_enter_e4m3 and hc_read_e4m3, as here.

Because the assembly is identical, the rows replace libr3's with no measurement window.
