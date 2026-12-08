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

## Served selection check (Qwen4, TP2 on two 7900 XTX, ABBA control / candidate / candidate / control)

Control: the S09 + S10 + S11 stack; candidate: that plus S12 and the gdn_chunk_scan move. Selection diff of the two graphs (`selection-diff.txt`): 165 bands in both arms, one band whose row
differs, the non-inject `hc_read` instance (n 2048, inject 0), `hc_read_e4m3` (libr3) -> `hc_read_e4m3_general_bc` (libr3d-bc), same priority; the tuned `hc_read_e4m3_bc` is unchanged where
it matched. hc_enter_bf16, hc_write_bf16, hc_write_read_e4m3 and gdn_chunk_scan_k128_v128_c64_bf16 moved libr3 -> libr3d-bc.

Output: the text hash is the same in all four arms (11e61c128cb519be on the first prompt) and the image prompt answers "red circle green square" in all four. Per-prompt seconds, control
0.389 / 0.131 / 0.069 / 0.475 against candidate 0.385 / 0.129 / 0.068 / 0.476: no difference beyond run noise.

Flash-Next was not run: its shipped config (`kernels: libbciqr,libr3,libr3moe,libref`) does not list libr3d-bc, so its hc rows are still libr3's and this change does not reach it until
the S13 rehearsal adds the plugin.
